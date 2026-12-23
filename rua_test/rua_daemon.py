#!/usr/bin/env python3
"""RUA 50 Hz Background Control Daemon (`rua_daemon.py`).

Bridges low-frequency LLM/RUA reasoning commands (`rua_cli.py`) to high-frequency (50 Hz)
SONIC C++ whole-body control (`g1_deploy_onnx_ref --input-type zmq_manager`), MuJoCo IK,
3-camera + metric depth perception, Revo2 tactile grasping, and a live OpenCV HUD window.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, wait
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import sys
import threading
import time
from types import MappingProxyType
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import yaml

cv2.setNumThreads(2)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from g1_edu_u8.revo2_hand.primitives import resolve_primitive_name
from rua_test.skills.perception_3d import COLOR_HSV_RANGES, color_mask
from rua_test.skills.perception_worker import PerceptionWorker
from rua_test.core.camera_client import UnifiedCameraClient
from rua_test.core.hand_client import UnifiedHandClient, primitive_snapshot, run_hand_call
from rua_test.core.kinematics_ik import G1KinematicsIK, clamp_palm, trajectory_duration
from rua_test.skills import COMMANDS, ManipulationSkills
from rua_test.core.sonic_zmq_bridge import DEFAULT_UPPER17_MUJOCO, SonicZmqBridge, wrap_angle

WALK_CLEAR_UPPER17 = np.array([
    0.0, 0.0, 0.0,
    -0.05, +0.40, 0.0, -0.55, 0.0, 0.0, 0.0,
    -0.05, -0.40, 0.0, -0.55, 0.0, 0.0, 0.0,
], dtype=np.float64)


def _sync_info(state):
    return {key: state[key] for key in ("sync_ok", "pose_image_skew_ms") if key in state}


def _observe_snapshot(frames, rstate):
    """Keep only the head RGB-D, calibration and pose used for localization."""
    def readonly(value):
        if value is None:
            return None
        array = np.array(value, copy=True)
        array.flags.writeable = False
        return array

    intrinsics = frames.get("head_intrinsics")
    head = MappingProxyType({
        "timestamp": frames.get("timestamp"),
        "ego_view_bgr": readonly(frames["ego_view_bgr"]),
        "ego_depth_mm": readonly(frames["ego_depth_mm"]),
        "head_intrinsics": MappingProxyType(dict(intrinsics)) if intrinsics is not None else None,
    })
    pose = MappingProxyType(dict(_sync_info(rstate), body_q=readonly(rstate["body_q"]),
                                 base_quat=readonly(rstate["base_quat"])))
    return head, pose


class RuaControllerDaemon(ManipulationSkills):
    """Thread-safe 50 Hz whole-body trajectory & perception coordinator."""

    def __init__(self, cfg: Dict[str, Any], mode: str, enable_hud: bool = True):
        self.cfg = cfg
        self.mode = mode
        self.enable_hud = enable_hud
        self.runtime_dir = REPO_ROOT / "rua_test" / "runtime"
        self.runtime_dir.mkdir(parents=True, exist_ok=True)

        net = cfg["network"]
        self.safety = cfg["safety"]

        self.perception = PerceptionWorker(cfg, mode, self.runtime_dir)
        self._observe_lock = threading.Lock()
        self._observe_id = 0
        self._last_observe = None
        self.kin = G1KinematicsIK(head_camera=cfg["head_camera"], safety=self.safety)
        self.sonic = SonicZmqBridge(
            cmd_bind_host=net["sonic_cmd_bind_host"],
            cmd_port=int(net["sonic_cmd_port"]),
            debug_host=net["sonic_debug_host"],
            debug_port=int(net["sonic_debug_port"]),
        )
        self.cameras = UnifiedCameraClient(
            mode=mode,
            sim_host=net["sim_camera_host"],
            sim_port=int(net["sim_camera_port"]),
            real_host=net["real_onboard_host"],
            real_port=int(net["real_onboard_port"]),
        )
        self.hands = UnifiedHandClient(
            mode=mode,
            sim_tactile_primitives=cfg.get("sim_tactile_primitives"),
            sim_host=net["sim_hand_host"],
            sim_port=int(net["sim_hand_port"]),
            real_host=net["real_onboard_host"],
            real_port=int(net["real_onboard_port"]),
        )

        self._lock = threading.Lock()
        self._active_progress = None
        self._ensure_arm_state()
        self._cancel = threading.Event()
        self._hand_commands = ThreadPoolExecutor(1, thread_name_prefix="hand-rpc")
        self._segments = []
        self.engaged = False
        self._was_sonic_connected = False
        self.action_banner = "READY (waiting for engage)"
        self.last_mark_uv: Optional[tuple] = None

        # Locomotion planner state (50 Hz)
        self.loco_mode: int = 0          # 0=IDLE, 1=SLOW_WALK, 2=WALK, 4=SQUAT
        self.loco_EndTime: float = 0.0
        self.move_body_xy = np.array([0.0, 0.0], dtype=np.float64)
        self.loco_speed: float = -1.0
        self.squat_height: float = -1.0
        self.target_heading_rad: float = 0.0

        # Upper-body 17-DOF smooth cosine trajectory state (MuJoCo order q29[12:29])
        self.upper_active: bool = False
        self.ub_q_cur = DEFAULT_UPPER17_MUJOCO.copy()
        self.ub_v_cur = np.zeros(17, dtype=np.float64)
        self.ub_q_start = DEFAULT_UPPER17_MUJOCO.copy()
        self.ub_q_goal = DEFAULT_UPPER17_MUJOCO.copy()
        self.ub_t0: float = 0.0
        self.ub_dur: float = 0.0

        # Cached hand state (polled at ~25 Hz in background so 50 Hz loop never blocks)
        self._cached_hand_state: Dict[str, Any] = {
            "mode": mode,
            "touch_unit": "N" if mode == "sim" else "raw",
            "left_pos_1000": [400, 400, 50, 50, 50, 50],
            "right_pos_1000": [400, 400, 50, 50, 50, 50],
            "left_touch": [0, 0, 0, 0, 0],
            "right_touch": [0, 0, 0, 0, 0],
        }
        self._hand_lock = threading.Lock()
        self._hand_cache_epoch = 0
        self._hand_cache_ts = 0.0

        self._running = True
        self._ctrl_thread = threading.Thread(target=self._control_loop_50hz, daemon=True)
        self._hand_poll_thread = threading.Thread(target=self._hand_poll_loop, daemon=True)
        self._ctrl_thread.start()
        self._hand_poll_thread.start()

        if self.enable_hud:
            self._hud_thread = threading.Thread(target=self._opencv_hud_loop, daemon=True)
            self._hud_thread.start()

    def _hand_call(self, method, *args, **kwargs):
        """An unresponsive hand transport must not hold the HTTP motion lock."""
        cancel = self._cancel
        if not hasattr(self, "_hand_commands"):
            return run_hand_call(cancel, method, *args, **kwargs)
        job = self._hand_commands.submit(run_hand_call, cancel, method, *args, **kwargs)
        while not cancel.is_set():
            if wait([job], timeout=.01).done:
                return job.result()
        job.cancel()
        raise InterruptedError("Hand motion cancelled")

    def _hand_poll_loop(self) -> None:
        while self._running:
            try:
                epoch = self._hand_cache_epoch
                st = self.hands.get_state()
                with self._hand_lock:
                    # Discard a poll that was in flight when the cache was cleared.
                    if epoch == self._hand_cache_epoch:
                        self._cached_hand_state = st
                        self._hand_cache_ts = time.monotonic()
            except Exception:
                pass
            time.sleep(0.04)

    def get_cached_hand_state(self) -> Dict[str, Any]:
        with self._hand_lock:
            return dict(self._cached_hand_state)

    def get_cached_hand_age_s(self) -> float | None:
        with self._hand_lock:
            stamp = getattr(self, "_hand_cache_ts", 0.0)
            return time.monotonic() - stamp if stamp > 0 else None

    def _control_loop_50hz(self) -> None:
        dt = 0.02
        while self._running:
            t_now = time.time()
            rstate = self.sonic.get_robot_state()

            with self._lock:
                if rstate["connected"]:
                    self._was_sonic_connected = True
                elif self._was_sonic_connected:
                    # SONIC exited (e.g. operator pressed 'o' E-Stop); auto-reset to clean unengaged state!
                    self._cancel.set()
                    self._was_sonic_connected = False
                    self.engaged = False
                    self.upper_active = False
                    self.loco_mode = 0
                    self.move_body_xy[:] = 0.0
                    self.loco_speed = -1.0
                    self.loco_EndTime = 0.0
                    self.action_banner = "SONIC STOPPED (waiting for engage)"

                engaged = self.engaged
                # Auto-expire timed walk back to IDLE
                if self.loco_mode in (1, 2) and self.loco_EndTime > 0.0 and t_now >= self.loco_EndTime:
                    self.loco_mode = 0
                    self.move_body_xy[:] = 0.0
                    self.loco_speed = -1.0
                    self.loco_EndTime = 0.0
                    if self.action_banner.startswith("WALK"):
                        self.action_banner = "IDLE (walk finished)"

                # Smooth cosine interpolation for 17-DOF upper body
                ub_pos = None
                ub_vel = None
                if self.upper_active:
                    while self._segments and t_now >= self.ub_t0 + self.ub_dur:
                        self.ub_t0 += self.ub_dur
                        self.ub_q_start = self.ub_q_goal
                        self.ub_q_goal, self.ub_dur = self._segments.pop(0)
                    if self.ub_dur > 1e-3 and t_now < self.ub_t0 + self.ub_dur:
                        s = np.clip((t_now - self.ub_t0) / self.ub_dur, 0.0, 1.0)
                        alpha = 0.5 * (1.0 - math.cos(math.pi * s))
                        dalpha_dt = (0.5 * math.pi / self.ub_dur) * math.sin(math.pi * s)
                        self.ub_q_cur = self.ub_q_start + alpha * (self.ub_q_goal - self.ub_q_start)
                        self.ub_v_cur = dalpha_dt * (self.ub_q_goal - self.ub_q_start)
                    else:
                        self.ub_q_cur = self.ub_q_goal.copy()
                        self.ub_v_cur[:] = 0.0
                    ub_pos = self.ub_q_cur.copy()
                    ub_vel = self.ub_v_cur.copy()

                mode = self.loco_mode
                heading = self.target_heading_rad
                bx, by = float(self.move_body_xy[0]), float(self.move_body_xy[1])
                spd = self.loco_speed
                hgt = self.squat_height

            if engaged:
                ch, sh = math.cos(heading), math.sin(heading)
                facing_world = [ch, sh, 0.0]
                if math.hypot(bx, by) > 1e-4:
                    mx = ch * bx - sh * by
                    my = sh * bx + ch * by
                    movement_world = [mx, my, 0.0]
                else:
                    movement_world = [0.0, 0.0, 0.0]

                self.sonic.send_planner(
                    mode=mode,
                    movement_world=movement_world,
                    facing_world=facing_world,
                    speed=spd,
                    height=hgt,
                    upper_body_pos_mj17=ub_pos,
                    upper_body_vel_mj17=ub_vel,
                )

            elapsed = time.time() - t_now
            if elapsed < dt:
                time.sleep(dt - elapsed)

    def render_current_hud_bgr(self) -> np.ndarray:
        frames = self.cameras.get_latest()
        rstate = self.sonic.get_robot_state()
        fk = self.kin.get_fk_summary(rstate["body_q"], rstate["base_quat"])
        return self._render_panel(frames, rstate, fk, self.get_cached_hand_state())

    def _render_panel(self, frames: dict, rstate: dict, fk: dict, hstate: dict) -> np.ndarray:
        with self._lock:
            banner = self.action_banner
            mark_uv = self.last_mark_uv
        robot_info = {
            "mode": self.mode,
            "sonic_connected": rstate["connected"],
            "yaw_rel_init_rad": rstate["yaw_rel_init_rad"],
            "fk": fk,
        }
        return self.cameras.render_annotated_panel(
            frames=frames,
            robot_info=robot_info,
            hand_info=hstate,
            action_banner=banner,
            mark_uv=mark_uv,
        )

    def _opencv_hud_loop(self) -> None:
        if not os.environ.get("DISPLAY"):
            print("[RUA HUD] No DISPLAY detected; skipping local OpenCV window (use live_hud.py or observe snapshots).")
            return
        win_name = f"G1 EDU U8 - RUA Live Multi-Camera & Tactile HUD [{self.mode.upper()}]"
        try:
            cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(win_name, 1280, 1040)
        except Exception as exc:
            print(f"[RUA HUD] Failed to open OpenCV window: {exc}")
            return

        print(f"[RUA HUD] Live OpenCV window opened: '{win_name}'")
        while self._running:
            try:
                panel = self.render_current_hud_bgr()
                cv2.imshow(win_name, panel)
                key = cv2.waitKey(50) & 0xFF
                if key == 27:  # ESC closes HUD window only (daemon keeps running safely)
                    cv2.destroyWindow(win_name)
                    break
            except Exception:
                time.sleep(0.2)

    # ------------------------------------------------------------------
    # High-level RUA Atomic Skills
    # ------------------------------------------------------------------
    def get_full_status(self) -> Dict[str, Any]:
        rstate = self.sonic.get_robot_state()
        fk = self.kin.get_fk_summary(rstate["body_q"], rstate["base_quat"])
        hstate = self.get_cached_hand_state()
        frames = self.cameras.get_latest()
        with self._lock:
            engaged = self.engaged
            banner = self.action_banner
            ub_active = self.upper_active
            progress = getattr(self, "_active_progress", None)
            heading_deg = round(math.degrees(self.target_heading_rad), 2)
        return {
            "ok": True,
            "mode": self.mode,
            "engaged": engaged,
            "sonic_connected": rstate["connected"],
            "sonic_age_s": rstate["age_s"],
            "base_quat_wxyz": np.asarray(rstate["base_quat"]).tolist(),
            "camera_age_s": frames["age_s"],
            "has_depth": frames["ego_depth_mm"] is not None,
            "action_banner": banner,
            "active_progress": progress.copy() if progress is not None else None,
            "upper_body_override_active": ub_active,
            "yaw_rel_init_deg": round(math.degrees(rstate["yaw_rel_init_rad"]), 2),
            "target_heading_deg": heading_deg,
            "fk": fk,
            "hands": hstate,
            "arm_state": {s: self._get_arm_state(s) for s in ("left", "right")},
            "upper_body_q_rad": np.round(rstate["body_q"][12:29], 4).tolist(),
        }

    def engage(self) -> Dict[str, Any]:
        with self._lock:
            self._wait()
            self.upper_active = False
            self.loco_mode = 0
            self.move_body_xy[:] = 0.0
            self.loco_speed = -1.0
            self.loco_EndTime = 0.0
            self.engaged = True
            self.action_banner = "ENGAGING SONIC..."

        # Send start=True command to transition SONIC from WAIT_FOR_CONTROL -> CONTROL
        for _ in range(3):
            self._wait()
            self.sonic.send_command(start=True, stop=False, planner=True)
            self._wait(0.08)

        # Wait up to 0.6s for SONIC's g1_debug telemetry (5557) to come online after entering CONTROL
        rstate = self.sonic.get_robot_state()
        t_wait = time.time() + 0.6
        while not rstate["connected"] and time.time() < t_wait:
            self._wait(0.04)
            rstate = self.sonic.get_robot_state()

        with self._lock:
            self._wait()
            cur_ub = rstate["body_q"][12:29].copy() if rstate["connected"] else DEFAULT_UPPER17_MUJOCO.copy()
            self.ub_q_cur = cur_ub.copy()
            self.ub_q_start = cur_ub.copy()
            self.ub_q_goal = DEFAULT_UPPER17_MUJOCO.copy()
            self.ub_t0 = time.time()
            self._segments.clear()
            self.ub_dur = trajectory_duration(cur_ub, self.ub_q_goal, 1.2, self.safety)
            self.upper_active = True
            self.target_heading_rad = rstate["yaw_rel_init_rad"] if rstate["connected"] else 0.0
            self.action_banner = "ENGAGED (SONIC 50Hz Planner IDLE)"

        self._wait(self.ub_dur + .1)  # Let upright DEFAULT_UPPER17 posture settle
        if self.mode == "sim":
            try:
                self._hand_call(self.hands.set_sim_elastic_band, False)
            except Exception:
                pass
            self._wait(1.0)
        return self.get_full_status()

    def abort(self) -> dict:
        start = time.perf_counter()
        # Serialize cancellation with admitting a new motion. Only local
        # planner data and the latest cached SONIC packet are needed.
        with self._lock:
            self._cancel.set()
            rstate = self.sonic.get_robot_state()
            self.loco_mode = 0
            self.move_body_xy[:] = 0.
            self.loco_speed = self.squat_height = -1.
            self.loco_EndTime = 0.
            self._segments.clear()
            self.ub_dur = 0.
            if rstate["connected"]:
                self.ub_q_cur = np.array(rstate["body_q"][12:29], float)
                self.target_heading_rad = rstate["yaw_rel_init_rad"]
                self.upper_active = self.engaged
            self.ub_q_goal = self.ub_q_cur.copy()
            self.ub_q_start = self.ub_q_cur.copy()
            self.ub_v_cur[:] = 0.
            self.action_banner = "ABORTED (holding IDLE)"
            state = dict(mode=self.mode, engaged=self.engaged, sonic_connected=rstate["connected"],
                         loco_mode=self.loco_mode, upper_body_q_rad=self.ub_q_cur.tolist(),
                         upper_body_override_active=self.upper_active)
        return dict(ok=True, aborted=True, state=state,
                    abort_latency_ms=(time.perf_counter() - start) * 1000.)

    def soft_stop(self) -> Dict[str, Any]:
        self.abort()
        return self.get_full_status()

    def detect_color_blobs_3d(
        self,
        ego_bgr: np.ndarray,
        depth_mm: Optional[np.ndarray],
        rstate: Dict[str, Any],
        head_intrinsics: Optional[Dict[str, float]] = None,
    ) -> List[Dict[str, Any]]:
        """Detect color regions in ego_view and back-project their centroids using head depth."""
        hsv = cv2.cvtColor(ego_bgr, cv2.COLOR_BGR2HSV)
        detections: List[Dict[str, Any]] = []
        for cname in COLOR_HSV_RANGES:
            mask = color_mask(hsv, cname)
            cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:2]:
                area = cv2.contourArea(c)
                if area < 60:
                    continue
                x, y, w, h = cv2.boundingRect(c)
                M = cv2.moments(c)
                u = int(M["m10"] / M["m00"]) if M["m00"] > 0 else (x + w // 2)
                v = int(M["m01"] / M["m00"]) if M["m00"] > 0 else (y + h // 2)
                item: Dict[str, Any] = {
                    "color": cname,
                    "pixel_uv": [u, v],
                    "bbox_xywh": [int(x), int(y), int(w), int(h)],
                    "area_px": round(float(area), 1),
                }
                if depth_mm is not None and depth_mm.shape == ego_bgr.shape[:2]:
                    p3d = self.kin.pixel_to_3d(
                        u=u,
                        v=v,
                        depth_mm_img=depth_mm,
                        body_q29=rstate["body_q"],
                        base_quat_wxyz=rstate["base_quat"],
                        mode=self.mode,
                        real_intrinsics=head_intrinsics,
                    )
                    if p3d.get("ok"):
                        item["depth_m"] = p3d["depth_m"]
                        item["xyz_pelvis_m"] = p3d["xyz_pelvis_m"]
                        item["horizontal_dist_m"] = p3d["horizontal_dist_m"]
                if area < 120 and item.get("depth_m", 0.) <= .70:
                    continue
                detections.append(item)
        return detections

    def _pose_for_frame(self, frames):
        try:
            ts = float(frames.get("timestamp"))
        except (TypeError, ValueError, OverflowError):
            ts = 0.
        match = getattr(self.sonic, "get_state_at", None)
        if math.isfinite(ts) and ts > 0 and callable(match):
            state = match(ts)
            if isinstance(state, dict) and "sync_ok" in state:
                return state
        return self.sonic.get_robot_state()

    def observe(self, save_path: Optional[str] = None) -> Dict[str, Any]:
        with self._observe_lock:
            frames = self.cameras.get_latest()
            rstate = RuaControllerDaemon._pose_for_frame(self, frames)
            if rstate.get("sync_ok") is False:
                self._last_observe = None
                return dict(ok=False, error="Head frame and SONIC pose out of sync", **_sync_info(rstate))
            self._last_observe = _observe_snapshot(frames, rstate)
            self._observe_id += 1
            observe_id = self._observe_id
        # Refresh hand state synchronously on observe so tactile values are fresh
        try:
            hstate = self.hands.get_state()
            with self._hand_lock:
                self._cached_hand_state = hstate
                self._hand_cache_ts = time.monotonic()
        except Exception:
            hstate = self.get_cached_hand_state()

        fk = self.kin.get_fk_summary(rstate["body_q"], rstate["base_quat"])
        panel = self._render_panel(frames, rstate, fk, hstate)
        out_file = Path(save_path) if save_path else (self.runtime_dir / "latest_observe.jpg")
        out_file.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_file), panel, [int(cv2.IMWRITE_JPEG_QUALITY), 90])

        # Also save individual views for close inspection if needed
        if frames["ego_view_bgr"] is not None:
            cv2.imwrite(str(self.runtime_dir / "latest_head.jpg"), frames["ego_view_bgr"])
        if frames["right_wrist_bgr"] is not None:
            cv2.imwrite(str(self.runtime_dir / "latest_right_wrist.jpg"), frames["right_wrist_bgr"])
        if frames["left_wrist_bgr"] is not None:
            cv2.imwrite(str(self.runtime_dir / "latest_left_wrist.jpg"), frames["left_wrist_bgr"])

        detections = []
        if frames["ego_view_bgr"] is not None:
            detections = self.detect_color_blobs_3d(
                frames["ego_view_bgr"], frames["ego_depth_mm"], rstate, frames.get("head_intrinsics")
            )

        return {
            "ok": True,
            **_sync_info(rstate),
            "observe_id": observe_id,
            "composite_image_path": str(out_file),
            "mode": self.mode,
            "sonic_connected": rstate["connected"],
            "yaw_rel_init_deg": round(math.degrees(rstate["yaw_rel_init_rad"]), 2),
            "fk": fk,
            "hands": hstate,
            "visual_color_Candidates_3d": detections,
        }

    def locate_3d(self, use_last_observe: bool = False, observe_id: Optional[int] = None,
                  **request) -> Dict[str, Any]:
        if use_last_observe:
            with self._observe_lock:
                if self._last_observe is None:
                    return {"ok": False, "error": "No cached observation. Call /observe first."}
                if observe_id is not None and observe_id != self._observe_id:
                    return {"ok": False, "error": "Stale observe_id. Call /observe again."}
                frames, rstate = self._last_observe
        else:
            frames = self.cameras.get_latest()
            rstate = RuaControllerDaemon._pose_for_frame(self, frames)
        if rstate.get("sync_ok") is False:
            return dict(ok=False, error="Head frame and SONIC pose out of sync", **_sync_info(rstate))
        result = dict(self.perception.locate(frames, rstate, request), **_sync_info(rstate))
        # Console clicks have no text prompt. Sample the same RGB frame used for localization.
        point = request.get("point_uv")
        image = frames.get("ego_view_bgr")
        if result.get("ok") and request.get("return_jpeg") and point is not None and image is not None:
            u, v = map(round, point)
            patch = image[max(0, v-2):v+3, max(0, u-2):u+3]
            if patch.size:
                hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
                for color in ("blue", "yellow", "orange", "red", "green", "purple"):
                    if cv2.countNonZero(color_mask(hsv, color)) > hsv.shape[0] * hsv.shape[1] / 2:
                        result["target_color"] = color
                        break
        return result

    def pixel_to_3d(self, u: float, v: float) -> Dict[str, Any]:
        frames = self.cameras.get_latest()
        if frames["ego_depth_mm"] is None:
            return {"ok": False, "error": "Head depth image not available yet"}
        rstate = self.sonic.get_robot_state()
        with self._lock:
            self.last_mark_uv = (int(round(u)), int(round(v)))
        return self.kin.pixel_to_3d(
            u=u,
            v=v,
            depth_mm_img=frames["ego_depth_mm"],
            body_q29=rstate["body_q"],
            base_quat_wxyz=rstate["base_quat"],
            mode=self.mode,
            real_intrinsics=frames.get("head_intrinsics"),
        )

    def walk(self, vx: float, vy: float, duration_s: float) -> Dict[str, Any]:
        if not self.engaged:
            self.engage()
        max_spd = float(self.safety["max_walk_speed_mps"])
        max_dur = float(self.safety["max_walk_duration_s"])
        dur = float(np.clip(duration_s, 0.1, max_dur))
        mag = math.hypot(vx, vy)
        if mag < 1e-3:
            with self._lock:
                self._wait()
                self.loco_mode = 0
                self.move_body_xy[:] = 0.
                self.loco_speed = -1.
                self.loco_EndTime = 0.
            return self.get_full_status()

        spd = min(mag, max_spd)
        dir_xy = np.array([vx / mag, vy / mag], dtype=np.float64)

        with self._lock:
            self._wait()
            # Release upper-body lock during locomotion unless explicitly holding an object,
            # or keep active if upper_active is already True!
            self.loco_mode = 1  # slowWalk (most stable for tabletop approach!)
            self.move_body_xy = dir_xy
            self.loco_speed = spd
            self.loco_EndTime = time.time() + dur
            self.action_banner = f"WALK dir=({dir_xy[0]:+.2f},{dir_xy[1]:+.2f}) spd={spd:.2f}m/s dur={dur:.2f}s"

        self._wait(dur + 0.75)  # Wait for walk + automatic IDLE settle
        return self.get_full_status()

    def turn(self, delta_deg: float) -> Dict[str, Any]:
        if not self.engaged:
            self.engage()
        max_step = float(self.safety["max_turn_step_deg"])
        clamped_deg = float(np.clip(delta_deg, -max_step, max_step))
        delta_rad = math.radians(clamped_deg)
        steps = max(5, int(abs(clamped_deg) / 4.0))
        step_dt = 0.08

        with self._lock:
            self._wait()
            start_h = self.target_heading_rad
            self.loco_mode = 1  # slowWalk with zero movement enables smooth in-place turn
            self.move_body_xy[:] = 0.0
            self.loco_speed = -1.0
            self.loco_EndTime = 0.0
            self.action_banner = f"TURN {clamped_deg:+.1f} deg"

        for i in range(1, steps + 1):
            with self._lock:
                self._wait()
                self.target_heading_rad = wrap_angle(start_h + delta_rad * (i / steps))
            self._wait(step_dt)

        with self._lock:
            self._wait()
            self.loco_mode = 0
            self.action_banner = f"IDLE (turned {clamped_deg:+.1f} deg)"
        self._wait(0.5)
        return self.get_full_status()

    def squat(self, height_m: Optional[float] = None) -> Dict[str, Any]:
        if not self.engaged:
            self.engage()
        with self._lock:
            self._wait()
            if height_m is None or height_m < 0:
                self.loco_mode = 0
                self.squat_height = -1.0
                self.action_banner = "STAND (mode=IDLE)"
            else:
                h = float(np.clip(height_m, self.safety["min_squat_height_m"], self.safety["max_squat_height_m"]))
                self.loco_mode = 4
                self.squat_height = h
                self.action_banner = f"SQUAT height={h:.2f}m"
        self._wait(1.0)
        return self.get_full_status()

    def _schedule_upper_body(self, q_goal_mj17: np.ndarray, duration_s: float, banner: str) -> None:
        rstate = self.sonic.get_robot_state()
        goals = np.atleast_2d(q_goal_mj17)
        with self._lock:
            self._wait()
            if not rstate["connected"]:
                raise RuntimeError("Arm movement cancelled or disconnected")
            start = self.ub_q_cur.copy() if self.upper_active else rstate["body_q"][12:].copy()
            # Apply the minimum duration to the whole move. Independently
            # enforce the cosine peak velocity on each waypoint interval.
            segment_limits = dict(self.safety, min_arm_move_duration_s=0.)
            if not math.isfinite(duration_s) or duration_s < 0:
                raise ValueError("Invalid arm duration")
            interval = max(duration_s, self.safety["min_arm_move_duration_s"]) / len(goals)
            segments = []
            prev = start
            for goal in goals:
                segments.append((goal.copy(), trajectory_duration(prev, goal, interval, segment_limits)))
                prev = goal
            total = sum(t for _, t in segments)
            self.ub_q_start = start
            self.ub_q_goal, self.ub_dur = segments.pop(0)
            self._segments = segments
            self.ub_q_cur = start.copy()
            self.ub_t0 = time.time()
            self.upper_active = True
            self.action_banner = banner
        self._wait(total + .20)

    def look(self, waist_pitch_rad: float = 0.0, waist_yaw_rad: float = 0.0, duration_s: float = 1.2) -> Dict[str, Any]:
        if not self.engaged:
            self.engage()
        rstate = self.sonic.get_robot_state()
        with self._lock:
            self._wait()
            q_ub = self.ub_q_goal.copy() if self.upper_active else (
                rstate["body_q"][12:29].copy() if rstate["connected"] else DEFAULT_UPPER17_MUJOCO.copy()
            )
        q_ub[0] = float(np.clip(waist_yaw_rad, -0.55, 0.55))
        q_ub[1] = 0.0
        q_ub[2] = float(np.clip(waist_pitch_rad, -0.20, 0.42))
        self._schedule_upper_body(q_ub, duration_s, f"LOOK waist_pitch={q_ub[2]:+.2f} yaw={q_ub[0]:+.2f}")
        return self.get_full_status()

    def _arm_seed(self):
        if not self.engaged:
            self.engage()
        state = self._state()
        seed = state["body_q"].copy()
        with self._lock:
            self._wait()
            if self.upper_active:
                seed[12:] = self.ub_q_cur
        return seed, state["base_quat"]

    def move_arm(self, side, xyz=None, delta_xyz=None, grasp_style="side", rpy=None,
                 use_palm_center=True, allow_waist=False, duration_s=1.6, palm_mode=None,
                 target_rot=None, min_z_pelvis=None, linear=False):
        seed, quat = self._arm_seed()
        fk = self.kin.get_fk_summary(seed, quat)
        if side not in ("left", "right"):
            raise ValueError("Invalid side")
        start = np.array(fk[side + ("_palm_xyz" if use_palm_center else "_wrist_xyz")])
        if xyz is None and delta_xyz is None:
            raise ValueError("Provide xyz or delta_xyz")
        target = np.asarray(xyz if xyz is not None else start + delta_xyz, float).reshape(3)
        goal = clamp_palm(side, target, self.safety, min_z_pelvis)
        count = max(2, math.ceil(np.linalg.norm(goal - start) / .025)) if linear else 1
        escape_floor = None
        if (min_z_pelvis is not None and 0 < min_z_pelvis - start[2] <= .025
                and target[2] >= start[2]):
            escape_floor = min(min_z_pelvis, float(start[2]) - .001)
        path = []
        prev_z = float(start[2])
        for point in np.linspace(start, goal, count + 1)[1:]:
            self._wait()
            wp_floor = (escape_floor if (escape_floor is not None and min(prev_z, float(point[2])) < min_z_pelvis)
                        else min_z_pelvis)
            ik = self.kin.solve_arm_ik(
                side, point, seed, quat, grasp_style, rpy, use_palm_center, allow_waist,
                palm_mode=palm_mode, target_rot=target_rot, min_z_pelvis=wp_floor, cancel=self._cancel)
            joints = ik.pop("upper_body_mj17")
            error = ik["error"] or self.kin.check_path(seed, quat, joints, [side], wp_floor)
            if error:
                return dict(ik, ok=False, error=error, requested_xyz=target.tolist())
            path.append(joints)
            seed[12:] = joints
            prev_z = float(ik["achieved_xyz"][2])
        self._schedule_upper_body(np.array(path), duration_s, f"MOVE_ARM {side} -> {goal.round(3)}")
        return dict(ok=True, requested_xyz=target.tolist(), clamped_xyz=goal.tolist(),
                    ik_predicted_xyz=ik["achieved_xyz"], ik_pos_err_m=ik["pos_err_m"],
                    ik_rot_err_rad=ik["rot_err_rad"], waypoint_count=len(path),
                    measured_fk_after=self.get_full_status()["fk"])

    def move_bimanual(self, left_xyz, right_xyz, grasp_style="side", left_rpy=None,
                      right_rpy=None, use_palm_center=True, allow_waist=False, duration_s=1.6,
                      palm_mode=None, left_rot=None, right_rot=None, min_z_pelvis=None):
        seed, quat = self._arm_seed()
        ik = self.kin.solve_bimanual_ik(
            left_xyz, right_xyz, seed, quat, grasp_style, left_rpy, right_rpy,
            use_palm_center, allow_waist, palm_mode=palm_mode, left_rot=left_rot,
            right_rot=right_rot, min_z_pelvis=min_z_pelvis, cancel=self._cancel)
        joints = ik.pop("upper_body_mj17")
        error = ik["error"] or self.kin.check_path(seed, quat, joints, ("left", "right"), min_z_pelvis)
        if error:
            return dict(ik, ok=False, error=error)
        self._schedule_upper_body(joints, duration_s, "MOVE_BIMANUAL")
        return dict(ik, left_ik_xyz=ik["left_achieved_xyz"], right_ik_xyz=ik["right_achieved_xyz"],
                    measured_fk_after=self.get_full_status()["fk"])

    def tuck_arms_for_approach(self, duration_s: float = 0.8) -> Dict[str, Any]:
        if not self.engaged:
            self.engage()
        rstate = self.sonic.get_robot_state()
        with self._lock:
            self._wait()
            q_cur = self.ub_q_goal.copy() if self.upper_active else (
                rstate["body_q"][12:29].copy() if rstate["connected"] else DEFAULT_UPPER17_MUJOCO.copy()
            )
            already_active = self.upper_active
            left_st = self._arm_state["left"]
            right_st = self._arm_state["right"]
            left_holding = bool(
                left_st.get("grasp_phase", "IDLE") != "IDLE"
                or left_st.get("object_info")
                or left_st.get("holding_confidence", "NONE") not in (None, "NONE")
            )
            right_holding = bool(
                right_st.get("grasp_phase", "IDLE") != "IDLE"
                or right_st.get("object_info")
                or right_st.get("holding_confidence", "NONE") not in (None, "NONE")
            )
        q_goal = q_cur.copy()
        if not left_holding and not right_holding:
            q_goal[0:3] = WALK_CLEAR_UPPER17[0:3]
        if not left_holding:
            q_goal[3:10] = WALK_CLEAR_UPPER17[3:10]
        if not right_holding:
            q_goal[10:17] = WALK_CLEAR_UPPER17[10:17]
        if float(np.max(np.abs(q_goal - q_cur))) < 0.08 and already_active:
            return dict(ok=True, skipped=True)
        self._schedule_upper_body(q_goal, duration_s, "TUCK_ARMS (table-clear walk)")
        return dict(ok=True, skipped=False)

    def home_arms(self, release_override: bool = False, duration_s: float = 1.6) -> Dict[str, Any]:
        if not self.engaged:
            self.engage()
        self._schedule_upper_body(DEFAULT_UPPER17_MUJOCO.copy(), duration_s, "HOME_ARMS")
        if release_override:
            with self._lock:
                self._wait()
                self.upper_active = False
                self.action_banner = "IDLE (upper body released to planner)"
        return self.get_full_status()

    def reset_sim_objects(self) -> Dict[str, Any]:
        if self.mode != "sim":
            return {"ok": False, "error": "reset_sim_objects is only supported in sim mode"}
        res = self._hand_call(self.hands.reset_sim_objects)
        if not res.get("ok", True) or not res.get("reset_objects", True):
            return {"ok": False, "reset_objects": False, "error": res.get("error", "Object reset failed")}
        if hasattr(self, "_cached_hand_state"):
            with self._hand_lock:
                self._hand_cache_epoch = getattr(self, "_hand_cache_epoch", 0) + 1
                self._cached_hand_state = {}
                self._hand_cache_ts = time.monotonic()
        self._record_hand_change("both", released=True)
        with self._observe_lock:
            self._last_observe = None
        with self._lock:
            self.action_banner = "SIM OBJECTS RESET"
        return {"ok": True, "reset_objects": True}

    def hand_command(
        self,
        side: str,
        preset: Optional[str] = None,
        pos_1000: Optional[List[int]] = None,
        speed: int = 350,
        force_open: bool = False,
    ) -> Dict[str, Any]:
        opening = preset in ("open", "rest") or (
            pos_1000 is not None and len(pos_1000) == 6 and max(pos_1000[2:6]) < 200 and pos_1000[0] < 150)
        # Pinch first sends the wide-open pre_grasp pose.
        if opening or preset in ("pre_grasp", "pinch"):
            allowed, reason = self._check_release_allowed(side, allow_force=force_open)
            if not allowed:
                return {"ok": False, "error": reason}
        with self._lock:
            self._wait()
            self.action_banner = f"HAND {side} -> {preset if preset else pos_1000}"
        if preset:
            st = self._hand_call(self.hands.set_preset, side=side, preset=preset, speed_1000=speed)
        elif pos_1000 is not None:
            l_p = pos_1000 if side in ("left", "both") else None
            r_p = pos_1000 if side in ("right", "both") else None
            st = self._hand_call(self.hands.set_positions_1000, left_1000=l_p, right_1000=r_p, speed_1000=speed)
        else:
            return {"ok": False, "error": "Provide preset or pos_1000"}
        if not st.get("ok", True):
            return st
        self._record_hand_change(side, released=opening or preset == "pre_grasp")
        self._wait(0.35)
        st = self._hand_call(self.hands.get_state)
        with self._hand_lock:
            self._cached_hand_state = st
            self._hand_cache_ts = time.monotonic()
        return {"ok": True, "hands": st}

    def hand_primitive(self, body: dict) -> dict:
        force_open = bool(body.get("force_open", False))
        batch = "left" in body or "right" in body
        commands = ({s: body[s] for s in ("left", "right") if body.get(s) is not None}
                    if batch else {str(body.get("side", "both")): body})
        opening = {}
        for side, cmd in commands.items():
            if not isinstance(cmd, dict):
                raise ValueError("Expected a primitive command")
            name = resolve_primitive_name(cmd.get("primitive", "open"))
            progress = float(cmd.get("progress", 0.))
            if not math.isfinite(progress):
                raise ValueError("Expected finite progress")
            opening[side] = name == "open" or progress < .2
            if opening[side]:
                allowed, reason = self._check_release_allowed(side, allow_force=force_open)
                if not allowed:
                    return {"ok": False, "error": reason}
        wait = float(body.get("wait_s", 0))
        if not math.isfinite(wait) or wait < 0:
            raise ValueError("wait_s must be finite and non-negative")
        options = dict(
            use_force_hold=bool(body.get("use_force_hold", True)),
            idle_pose=str(body.get("idle_pose", "open")),
            force_scale=float(body.get("force_scale", 1.0)),
        )
        if batch:
            result = self._hand_call(self.hands.set_primitives_batch, body.get("left"), body.get("right"), **options)
        else:
            result = self._hand_call(self.hands.set_primitive,
                side=str(body.get("side", "both")),
                primitive=str(body.get("primitive", "open")),
                progress=float(body.get("progress", 0.0)),
                **options,
            )
        if result.get("ok"):
            for side, released in opening.items():
                self._record_hand_change(side, released=released)
        if wait:
            self._wait(min(wait, 5.0))
            state = self._hand_call(self.hands.get_state)
            with self._hand_lock:
                self._cached_hand_state = state
                self._hand_cache_ts = time.monotonic()
            result.update(primitive_snapshot(state))
        return result

    def grasp_tactile(self, side: str, style: str = "power", force_thresh: Optional[float] = None) -> Dict[str, Any]:
        # Revo2 disarms force hold and may relax the thumb for opposition.
        allowed, reason = self._check_release_allowed(side)
        if not allowed:
            return {"ok": False, "error": reason}
        tg = self.cfg["tactile_grasp"]
        thresh = (
            float(force_thresh)
            if force_thresh is not None
            else float(tg["sim_force_thresh_N"] if self.mode == "sim" else tg["real_force_thresh_raw"])
        )
        with self._lock:
            self._wait()
            self.action_banner = f"GRASP_TACTILE {side} ({style}, thresh={thresh})"
        extra_close = int(
            tg.get("sim_extra_close_1000", 260)
            if self.mode == "sim"
            else tg.get("real_extra_close_1000", 80)
        )
        res = self._hand_call(self.hands.grasp_tactile,
            side=side,
            style=style,
            force_thresh=thresh,
            max_close_1000=int(tg["max_close_1000"]),
            extra_squeeze_1000=extra_close,
        )
        if res.get("ok"):
            self._record_hand_change(side)
        with self._lock:
            self._wait()
            self.action_banner = f"GRASP_TACTILE {side}: {'GRASPED' if res['grasped'] else 'NO_OBJECT'}"
        return res

    def shutdown(self) -> None:
        self._running = False
        self._cancel.set()
        self._hand_commands.shutdown(cancel_futures=True)
        self.cameras.close()
        self.hands.close()
        self.sonic.close()
        self.perception.unload()


def make_http_handler(daemon: RuaControllerDaemon):
    motion_lock = threading.Lock()
    if not hasattr(daemon, "_cancel"):
        daemon._cancel = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass  # Keep daemon stdout clean

        _owns_motion = False
        _action_id = None
        _pick_side = None

        def _finish_motion(self):
            with daemon._lock:
                cancelled = daemon._cancel.is_set()
                self._owns_motion = False
                motion_lock.release()
                return cancelled

        def _send_json(self, obj: Dict[str, Any], code: int = 200) -> None:
            # Snapshot before releasing motion_lock so a later pick cannot
            # supply this response's phase or epoch, including on cancellation.
            if self.path == "/pick_object":
                st = daemon._get_arm_state(self._pick_side) if self._pick_side in ("left", "right") else {}
                metadata = dict(execution_granted=self._owns_motion, action_id=self._action_id,
                                epoch=st.get("epoch"), grasp_phase=st.get("grasp_phase"))
            if self._owns_motion and self._finish_motion():
                obj = dict(ok=False, aborted=True, error_code="ABORTED", error="Motion aborted")
                code = 200
            if self.path == "/pick_object":
                obj = dict(obj, **metadata)
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/observe":
                self._send_json(daemon.observe())
            elif self.path == "/status":
                self._send_json(daemon.get_full_status())
            elif self.path == "/hand/primitives":
                try:
                    self._send_json(daemon.hands.list_primitives())
                except Exception as exc:
                    self._send_json({"ok": False, "error": str(exc)}, 502)
            elif self.path.startswith("/hud_frame.jpg") or self.path in (
                    "/cam/head.jpg", "/cam/depth.jpg", "/cam/left_wrist.jpg", "/cam/right_wrist.jpg"):
                if self.path.startswith("/cam/"):
                    frame = daemon.cameras.get_view(self.path[5:-4])
                    if frame is None:
                        return self._send_json(dict(ok=False, error="Camera unavailable"), 503)
                else:
                    frame = daemon.render_current_hud_bgr()
                _, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                raw = buf.tobytes()
                self.send_response(200)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            else:
                self._send_json({"ok": False, "error": f"Unknown endpoint {self.path}"}, 404)

        def do_POST(self) -> None:
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length)) if length > 0 else {}
                if not isinstance(body, dict) or any(k.startswith("_") for k in body):
                    raise ValueError("Expected a JSON object with public arguments")
                if self.path == "/pick_object":
                    self._pick_side = body.get("side")
                for key in ("force_open", "allow_open"):
                    if key in body and not isinstance(body[key], bool):
                        raise ValueError(f"{key} must be a boolean")
                for key in ("action_id", "epoch"):
                    if body.get(key) is not None and (type(body[key]) is not int or body[key] < 0):
                        raise ValueError(f"{key} must be a non-negative integer")
            except ValueError as exc:
                return self._send_json(dict(ok=False, error=str(exc)), 400)
            if self.path == "/abort":
                return self._send_json(daemon.abort())
            if self.path in ("/stop", "/observe", "/locate_3d", "/segment_preview",
                             "/perception/unload", "/pixel_to_3d"):
                return self._dispatch(body)
            with daemon._lock:
                self._owns_motion = motion_lock.acquire(blocking=False)
                if self._owns_motion:
                    daemon._next_action_id = getattr(daemon, "_next_action_id", 0) + 1
                    self._action_id = daemon._next_action_id
                    if daemon._cancel.is_set():
                        # Old RPCs retain the cancelled token even after a resume.
                        daemon._cancel = threading.Event()
            if not self._owns_motion:
                return self._send_json(dict(ok=False, error="Another movement is in progress",
                                            execution_granted=False, action_id=None), 409)
            try:
                self._dispatch(body)
            finally:
                if self._owns_motion:
                    self._finish_motion()

        def _dispatch(self, body):
            try:
                if self.path == "/pick_object":
                    self._send_json(daemon.pick_object(**body, _action_id=self._action_id))
                elif self.path.removeprefix("/") in COMMANDS:
                    self._send_json(getattr(daemon, self.path[1:])(**body))
                elif self.path == "/engage":
                    self._send_json(daemon.engage())
                elif self.path == "/stop":
                    self._send_json(daemon.soft_stop())
                elif self.path == "/observe":
                    self._send_json(daemon.observe(save_path=body.get("save_path")))
                elif self.path in ("/locate_3d", "/segment_preview"):
                    if self.path == "/segment_preview":
                        body["save_preview"] = True
                    self._send_json(daemon.locate_3d(**body))
                elif self.path == "/perception/unload":
                    daemon.perception.unload()
                    self._send_json({"ok": True})
                elif self.path == "/pixel_to_3d":
                    self._send_json(daemon.pixel_to_3d(u=float(body["u"]), v=float(body["v"])))
                elif self.path == "/walk":
                    self._send_json(
                        daemon.walk(
                            vx=float(body.get("vx", 0.0)),
                            vy=float(body.get("vy", 0.0)),
                            duration_s=float(body.get("duration_s", 1.0)),
                        )
                    )
                elif self.path == "/turn":
                    self._send_json(daemon.turn(delta_deg=float(body["deg"])))
                elif self.path == "/squat":
                    self._send_json(daemon.squat(height_m=body.get("height_m")))
                elif self.path == "/look":
                    self._send_json(
                        daemon.look(
                            waist_pitch_rad=float(body.get("waist_pitch", 0.0)),
                            waist_yaw_rad=float(body.get("waist_yaw", 0.0)),
                            duration_s=float(body.get("duration_s", 1.2)),
                        )
                    )
                elif self.path == "/move_arm":
                    self._send_json(
                        daemon.move_arm(
                            side=str(body["side"]),
                            xyz=body.get("xyz"),
                            delta_xyz=body.get("delta_xyz"),
                            grasp_style=str(body.get("grasp_style", "side")),
                            rpy=body.get("rpy"),
                            target_rot=body.get("target_rot"),
                            palm_mode=body.get("palm_mode"),
                            min_z_pelvis=body.get("min_z_pelvis"),
                            use_palm_center=bool(body.get("use_palm_center", True)),
                            allow_waist=bool(body.get("allow_waist", False)),
                            duration_s=float(body.get("duration_s", 1.6)),
                        )
                    )
                elif self.path == "/move_bimanual":
                    self._send_json(
                        daemon.move_bimanual(
                            left_xyz=body["left_xyz"],
                            right_xyz=body["right_xyz"],
                            grasp_style=str(body.get("grasp_style", "side")),
                            left_rpy=body.get("left_rpy"),
                            right_rpy=body.get("right_rpy"),
                            left_rot=body.get("left_rot"),
                            right_rot=body.get("right_rot"),
                            palm_mode=body.get("palm_mode"),
                            min_z_pelvis=body.get("min_z_pelvis"),
                            use_palm_center=bool(body.get("use_palm_center", True)),
                            allow_waist=bool(body.get("allow_waist", False)),
                            duration_s=float(body.get("duration_s", 1.6)),
                        )
                    )
                elif self.path == "/home_arms":
                    self._send_json(
                        daemon.home_arms(
                            release_override=bool(body.get("release_override", False)),
                            duration_s=float(body.get("duration_s", 1.6)),
                        )
                    )
                elif self.path == "/reset_sim_objects":
                    self._send_json(daemon.reset_sim_objects())
                elif self.path == "/hand":
                    self._send_json(
                        daemon.hand_command(
                            side=str(body["side"]),
                            preset=body.get("preset"),
                            pos_1000=body.get("pos_1000"),
                            speed=int(body.get("speed", 350)),
                            force_open=body.get("force_open", False),
                        )
                    )
                elif self.path in ("/hand/primitive", "/hand/primitives_batch"):
                    self._send_json(daemon.hand_primitive(body))
                elif self.path == "/grasp_tactile":
                    self._send_json(
                        daemon.grasp_tactile(
                            side=str(body["side"]),
                            style=str(body.get("style", "power")),
                            force_thresh=body.get("force_thresh"),
                        )
                    )
                else:
                    self._send_json({"ok": False, "error": f"Unknown POST {self.path}"}, 404)
            except (ValueError, TypeError) as exc:
                self._send_json({"ok": False, "error": str(exc)}, 400)
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, 500)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="RUA 50Hz Control & Multi-View HUD Daemon")
    parser.add_argument("--config", type=str, default=str(REPO_ROOT / "rua_test" / "config.yaml"))
    parser.add_argument("--mode", type=str, choices=["sim", "real"], default=None)
    parser.add_argument("--no-hud", action="store_true", help="Disable auto-popup OpenCV HUD window")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    mode = args.mode or cfg.get("mode", "sim")
    daemon = RuaControllerDaemon(cfg=cfg, mode=mode, enable_hud=not args.no_hud)

    host = cfg["network"]["daemon_host"]
    port = int(cfg["network"]["daemon_port"])
    server = ThreadingHTTPServer((host, port), make_http_handler(daemon))
    print(f"[RUA Daemon] Running in --mode {mode} | HTTP control API on http://{host}:{port}", flush=True)
    print(f"[RUA Daemon] SONIC ZMQ PUB bound on tcp://*:{cfg['network']['sonic_cmd_port']} | SUB g1_debug on {cfg['network']['sonic_debug_port']}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[RUA Daemon] Shutting down...")
    finally:
        server.server_close()
        daemon.shutdown()


if __name__ == "__main__":
    main()

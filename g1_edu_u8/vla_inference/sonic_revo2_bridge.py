"""Real-time 50 Hz SONIC (ZMQ Protocol v1) + 30 Hz BrainCo Revo2 closed-loop VLA bridge.

Key verified contracts:
  - Observation packing: reuses `g1_edu_u8.vla_data_collector.layout_46d` (`0°` 224x224 PIL Bilinear + 46D state).
  - SONIC C++ (`g1_deploy_onnx_ref --input-type zmq_manager`) expects:
      * `command` topic (v1): `{start: u8, stop: u8, planner: u8}`
      * `planner` topic (v1): 50 Hz idle locomotion commands in `PLANNER_STAND`
      * `pose` topic (v1 -> Encoder Mode 0 = G1 29-DoF joint reference):
          - `joint_pos (N, 29)` & `joint_vel (N, 29)` in **IsaacLab 29-DoF order** (`MUJOCO_TO_ISAACLAB_IDX`)
          - `body_quat_w (N, 4)` in **`wxyz`** order (`[qw, qx, qy, qz]`)
          - `frame_index (N,)` `int64` monotonic 50 Hz ticks
  - Time resampling: linearly interpolates 30 Hz `(50, 46)` VLA chunks onto the 50 Hz C++ clock with
    latency compensation `(now - t_obs) * 30.0`, 1.5s cosine entry ramp, 0.16s inter-chunk cross-fade,
    and per-joint velocity clamping.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import http.client
import json
import math
import socket
import threading
import time
from typing import Any, Deque, Dict, Optional, Tuple

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as R
import zmq

from gear_sonic.utils.teleop.zmq.zmq_planner_sender import (
    build_command_message,
    build_planner_message,
    pack_pose_message,
)
from g1_edu_u8.vla_data_collector.layout_46d import (
    LEFT_ARM_SLICE,
    LEFT_HAND_SLICE,
    LEFT_LEG_SLICE,
    RIGHT_ARM_SLICE,
    RIGHT_HAND_SLICE,
    RIGHT_LEG_SLICE,
    ROOT_SLICE,
    SONIC_DEFAULT_ANGLES_29,
    TOTAL_DIM,
    WAIST_SLICE,
    assemble_frame_46_from_mujoco29,
    grasp_open_ratio,
    quat_wxyz_to_euler_xyz,
    resize_with_pad_rgb224,
)
from g1_edu_u8.vla_data_collector.streams import (
    CAMERA_SLOTS,
    OrinCameraHub,
    Revo2TelemetryPoller,
    SonicDebugSubscriber,
)

from . import (
    DEFAULT_CHUNK_BLEND_S,
    DEFAULT_DENOISE_STEPS,
    DEFAULT_ENTRY_RAMP_S,
    DEFAULT_HAND_SPEED_1000,
    DEFAULT_IMAGE_TRANSPORT,
    DEFAULT_JPEG_QUALITY,
    DEFAULT_MAX_JOINT_VEL_RAD_S,
    DEFAULT_MAX_YAW_VEL_RAD_S,
    DEFAULT_ORIN_HOST,
    DEFAULT_ORIN_PORT,
    DEFAULT_REPLAN_INTERVAL_S,
    DEFAULT_RTC_ENABLED,
    DEFAULT_RTC_EXECUTION_HORIZON,
    DEFAULT_RTC_INFERENCE_DELAY,
    DEFAULT_RTC_MAX_GUIDANCE_WEIGHT,
    DEFAULT_RTC_POST_BLEND_S,
    DEFAULT_SONIC_CMD_PORT,
    DEFAULT_SONIC_DEBUG_HOST,
    DEFAULT_SONIC_DEBUG_PORT,
    DEFAULT_TASK_PROMPT,
    HAND_CONTROL_HZ,
    SONIC_CONTROL_HZ,
    VLA_ACTION_HORIZON,
    VLA_CHUNK_FPS,
)
from .openpi_client import OpenPIPolicyConnectionManager, VLAServerEndpointConfig

# Exact permutation tables from `gear_sonic_deploy/.../include/policy_parameters.hpp` (lines 100-104)
# and `OpenHLM/.../examples/unitree_g1/sonic_g1_env.py` (`_REAL_TO_ISAAC_IDX`).
ISAACLAB_TO_MUJOCO_IDX = np.array(
    [
        0, 3, 6, 9, 13, 17, 1, 4, 7, 10, 14, 18, 2, 5, 8,
        11, 15, 19, 21, 23, 25, 27, 12, 16, 20, 22, 24, 26, 28,
    ],
    dtype=np.int64,
)
MUJOCO_TO_ISAACLAB_IDX = np.array(
    [
        0, 6, 12, 1, 7, 13, 2, 8, 14, 3, 9, 15, 22, 4, 10,
        16, 23, 5, 11, 17, 24, 18, 25, 19, 26, 20, 27, 21, 28,
    ],
    dtype=np.int64,
)


def euler_xyz_to_quat_wxyz(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Convert intrinsic XYZ `(roll, pitch, yaw)` in radians to `(qw, qx, qy, qz)` `float32`."""
    x, y, z, w = R.from_euler("xyz", [float(roll), float(pitch), float(yaw)], degrees=False).as_quat()
    return np.array([w, x, y, z], dtype=np.float32)


def unpack_action46_to_mujoco(action_46: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unpack a single 46-D OpenHLM action vector into:
      - `q29_mujoco` `(29,)`: `[left_leg(6), right_leg(6), waist(3), left_arm(7), right_arm(7)]`
      - `root_3` `(3,)`: `[roll, pitch, yaw_vel]`
      - `hand_12` `(12,)`: `[left_hand(6), right_hand(6)]` in `[0..1]`
    (Indices `7` and `15` grasp openness proxies are intentionally discarded at execution time.)
    """
    a = np.asarray(action_46, dtype=np.float32)
    if a.shape != (TOTAL_DIM,):
        raise ValueError(f"Expected (46,) action vector, got {a.shape}")
    q29 = np.concatenate(
        [
            a[LEFT_LEG_SLICE],
            a[RIGHT_LEG_SLICE],
            a[WAIST_SLICE],
            a[LEFT_ARM_SLICE],
            a[RIGHT_ARM_SLICE],
        ],
        axis=0,
    ).astype(np.float32)
    root_3 = a[ROOT_SLICE].astype(np.float32).copy()
    hand_12 = np.clip(np.concatenate([a[LEFT_HAND_SLICE], a[RIGHT_HAND_SLICE]], axis=0), 0.0, 1.0).astype(np.float32)
    return q29, root_3, hand_12


def sanitize_revo2_6dof_1000(hand_norm_6: np.ndarray) -> list[int]:
    """Convert `[0..1]` 6-DoF Stark normalized target to hardware-safe integers (`thumb_flex <= 500`)."""
    vals = np.rint(np.clip(np.asarray(hand_norm_6, dtype=np.float32), 0.0, 1.0) * 1000.0).astype(np.int32)
    vals[0] = min(int(vals[0]), 500)
    # Snap tiny residual noise (< 20) to clean open 0
    vals = np.where(vals < 20, 0, vals)
    return [int(x) for x in vals]


def interpolate_chunk_30hz(chunk_50x46: np.ndarray, elapsed_s: float, chunk_fps: float = VLA_CHUNK_FPS) -> np.ndarray:
    """Linearly interpolate a 30 Hz `(H, 46)` action chunk at continuous elapsed seconds `elapsed_s`."""
    n_h = chunk_50x46.shape[0]
    u = float(np.clip(elapsed_s * chunk_fps, 0.0, max(0, n_h - 1)))
    i0 = int(np.floor(u))
    i1 = min(i0 + 1, n_h - 1)
    frac = float(u - i0)
    if i0 == i1 or frac <= 1e-6:
        return chunk_50x46[i0].astype(np.float32).copy()
    return ((1.0 - frac) * chunk_50x46[i0] + frac * chunk_50x46[i1]).astype(np.float32)


def extract_rtc_prefix_30hz(
    chunk_50x46: np.ndarray, elapsed_s: float, chunk_fps: float = VLA_CHUNK_FPS
) -> Optional[np.ndarray]:
    """Slice remaining future 30 Hz trajectory starting at `elapsed_s` into the previous chunk.

    Returns `(L_valid, 46)` float32 aligned to `t_obs` (using continuous linear interpolation for sub-frame
    start offset), or `None` if fewer than 2 valid future frames remain.
    """
    n_h = int(chunk_50x46.shape[0])
    u0 = float(elapsed_s) * float(chunk_fps)
    if u0 < 0.0:
        u0 = 0.0
    if u0 >= float(n_h - 2):
        return None
    n_rem = int(math.floor(float(n_h - 1) - u0)) + 1
    if n_rem < 2:
        return None
    sample_u = u0 + np.arange(n_rem, dtype=np.float32)
    sample_u = np.clip(sample_u, 0.0, float(n_h - 1))
    i0 = np.floor(sample_u).astype(np.int64)
    i1 = np.minimum(i0 + 1, n_h - 1)
    frac = (sample_u - i0.astype(np.float32))[:, None]
    out = (1.0 - frac) * chunk_50x46[i0] + frac * chunk_50x46[i1]
    return out.astype(np.float32, copy=False)


def encode_rgb224_jpeg(rgb_224: np.ndarray, quality: int = DEFAULT_JPEG_QUALITY) -> bytes:
    """Encode a 224x224 RGB uint8 frame to high-quality JPEG bytes (~10-15 KB) for low-latency SSH transport."""
    bgr = np.ascontiguousarray(rgb_224[:, :, ::-1])
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(np.clip(quality, 70, 98))])
    if not ok:
        raise RuntimeError("cv2.imencode('.jpg') failed on 224x224 frame")
    return buf.tobytes()


@dataclass
class ActiveVLAChunk:
    actions_46: np.ndarray     # (50, 46) float32
    obs_mono_ts: float         # monotonic timestamp when observation was sampled
    recv_mono_ts: float        # monotonic timestamp when inference returned
    infer_ms: float
    chunk_id: int
    prompt: str
    rtc_used: bool = False


class RealRobotVLAClosedLoopBridge:
    """4-mode real-robot safety controller (`DISARMED` | `DRY_RUN` | `PLANNER_STAND` | `VLA_ACTIVE`)."""

    VALID_MODES = ("DISARMED", "DRY_RUN", "PLANNER_STAND", "VLA_ACTIVE")

    def __init__(
        self,
        *,
        orin_host: str = DEFAULT_ORIN_HOST,
        orin_port: int = DEFAULT_ORIN_PORT,
        sonic_cmd_port: int = DEFAULT_SONIC_CMD_PORT,
        sonic_debug_host: str = DEFAULT_SONIC_DEBUG_HOST,
        sonic_debug_port: int = DEFAULT_SONIC_DEBUG_PORT,
        vla_cfg: Optional[VLAServerEndpointConfig] = None,
        task_prompt: str = DEFAULT_TASK_PROMPT,
        bind_sonic_zmq: bool = True,
    ) -> None:
        self._lock = threading.Lock()
        self.orin_host = str(orin_host)
        self.orin_port = int(orin_port)
        self.sonic_cmd_port = int(sonic_cmd_port)
        self.sonic_debug_host = str(sonic_debug_host)
        self.sonic_debug_port = int(sonic_debug_port)
        self.bind_sonic_zmq = bool(bind_sonic_zmq)

        self.task_prompt = str(task_prompt)
        self.replan_interval_s = float(DEFAULT_REPLAN_INTERVAL_S)
        self.entry_ramp_s = float(DEFAULT_ENTRY_RAMP_S)
        self.chunk_blend_s = float(DEFAULT_CHUNK_BLEND_S)
        self.rtc_post_blend_s = float(DEFAULT_RTC_POST_BLEND_S)
        self.max_joint_vel_rad_s = float(DEFAULT_MAX_JOINT_VEL_RAD_S)
        self.max_yaw_vel_rad_s = float(DEFAULT_MAX_YAW_VEL_RAD_S)
        self.hand_driver_mode = "direct_6dof"  # "direct_6dof" | "primitive_p1"
        self.hand_speed_1000 = int(DEFAULT_HAND_SPEED_1000)

        # Inference engine & Real-Time Chunking (RTC) runtime parameters
        self.num_steps = int(DEFAULT_DENOISE_STEPS)
        self.image_transport = str(DEFAULT_IMAGE_TRANSPORT)  # "jpeg" | "raw"
        self.jpeg_quality = int(DEFAULT_JPEG_QUALITY)
        self.rtc_enabled = bool(DEFAULT_RTC_ENABLED)
        self.rtc_inference_delay = int(DEFAULT_RTC_INFERENCE_DELAY)        # 0 = auto from live latency EMA
        self.rtc_execution_horizon = int(DEFAULT_RTC_EXECUTION_HORIZON)    # 0 = auto from replan_interval_s
        self.rtc_max_guidance_weight = float(DEFAULT_RTC_MAX_GUIDANCE_WEIGHT)
        self._last_rtc_info: Dict[str, Any] = {
            "rtc_used": False,
            "delay_d": 0,
            "exec_s": 0,
            "prefix_len": 0,
            "seam_arm_jump_rad": None,
            "seam_hand_jump": None,
        }

        # Subsystems
        self.cam_hub = OrinCameraHub(orin_host=self.orin_host, orin_port=self.orin_port, target_fps=30)
        self.sonic_sub = SonicDebugSubscriber(host=sonic_debug_host, port=sonic_debug_port)
        self.hand_poller = Revo2TelemetryPoller(orin_host=self.orin_host, orin_port=self.orin_port)
        self.vla_client = OpenPIPolicyConnectionManager(initial_cfg=vla_cfg)

        # Mode & trajectory state
        self._mode: str = "DISARMED"
        self._active_chunk: Optional[ActiveVLAChunk] = None
        self._chunk_counter: int = 0

        # Yaw finite-diff tracking for observation state[33]
        self._prev_obs_yaw: Optional[float] = None
        self._prev_obs_mono: Optional[float] = None

        # 50 Hz SONIC streaming state
        self._zmq_ctx: Optional[zmq.Context] = None
        self._zmq_pub: Optional[zmq.Socket] = None
        self._pose_window_N = 5
        self._pose_buf_q: Deque[np.ndarray] = deque(maxlen=self._pose_window_N)
        self._pose_buf_dq: Deque[np.ndarray] = deque(maxlen=self._pose_window_N)
        self._pose_buf_quat: Deque[np.ndarray] = deque(maxlen=self._pose_window_N)
        self._pose_buf_fidx: Deque[int] = deque(maxlen=self._pose_window_N)
        self._global_frame_idx: int = 0

        self._entry_start_mono: float = 0.0
        self._entry_q29: np.ndarray = SONIC_DEFAULT_ANGLES_29.copy()
        self._entry_roll: float = 0.0
        self._entry_pitch: float = 0.0
        self._last_cmd_q29: np.ndarray = SONIC_DEFAULT_ANGLES_29.copy()
        self._last_cmd_action46: np.ndarray = np.zeros(TOTAL_DIM, dtype=np.float32)
        self._chunk_swap_mono: float = 0.0
        self._chunk_swap_from46: np.ndarray = np.zeros(TOTAL_DIM, dtype=np.float32)
        self._accumulated_yaw: float = 0.0
        self._pending_hand_12: np.ndarray = np.zeros(12, dtype=np.float32)
        self._hand_open_request: bool = False
        self._watchdog_stalled: bool = False
        self._sonic_ever_online_in_active_mode: bool = False
        self._stand_wake_deadline_mono: float = 0.0

        # Live HUD telemetry snapshot
        self._last_dry_summary: Optional[Dict[str, Any]] = None
        self._sonic_send_hz: float = 0.0
        self._last_bridge_error: str = ""

        self._running = False
        self._sonic_thread: Optional[threading.Thread] = None
        self._vla_thread: Optional[threading.Thread] = None
        self._hand_thread: Optional[threading.Thread] = None

    def start(self) -> None:
        if self._running:
            return
        if self.bind_sonic_zmq:
            self._zmq_ctx = zmq.Context()
            self._zmq_pub = self._zmq_ctx.socket(zmq.PUB)
            self._zmq_pub.setsockopt(zmq.SNDHWM, 10)
            self._zmq_pub.setsockopt(zmq.LINGER, 0)
            self._zmq_pub.bind(f"tcp://*:{self.sonic_cmd_port}")

        self._running = True
        self.cam_hub.start()
        self.sonic_sub.start()
        self.hand_poller.start()

        self._sonic_thread = threading.Thread(target=self._sonic_50hz_loop, name="vla-sonic-50hz", daemon=True)
        self._vla_thread = threading.Thread(target=self._vla_replan_loop, name="vla-replan-worker", daemon=True)
        self._hand_thread = threading.Thread(target=self._hand_30hz_loop, name="vla-hand-30hz", daemon=True)
        self._sonic_thread.start()
        self._vla_thread.start()
        self._hand_thread.start()

    def stop(self) -> None:
        self._running = False
        self.vla_client.disconnect()
        self.hand_poller.stop()
        self.sonic_sub.stop()
        self.cam_hub.stop()
        if self._zmq_pub is not None:
            try:
                self._zmq_pub.close()
            except Exception:
                pass
            self._zmq_pub = None
        if self._zmq_ctx is not None:
            try:
                self._zmq_ctx.term()
            except Exception:
                pass
            self._zmq_ctx = None

    # -----------------------------------------------------------------------
    # Observation Assembly (100% aligned with 62-episode real training data)
    # -----------------------------------------------------------------------
    def build_live_observation(self, require_sonic: bool = False) -> Tuple[Dict[str, Any], float, Dict[str, Any]]:
        now_m = time.monotonic()
        head_bgr, h_ts, _ = self.cam_hub.get_latest_bgr("head")
        lw_bgr, l_ts, _ = self.cam_hub.get_latest_bgr("left_wrist")
        rw_bgr, r_ts, _ = self.cam_hub.get_latest_bgr("right_wrist")

        for cname, frame, ts in (("head", head_bgr, h_ts), ("left_wrist", lw_bgr, l_ts), ("right_wrist", rw_bgr, r_ts)):
            if frame is None or (now_m - ts) > 2.0:
                raise RuntimeError(f"Orin {cname} 相机无新鲜帧（请检查 192.168.123.164:8765）")

        # Strictly 0-degree raw orientation (fingers at top pointing down on wrist cams)!
        head_224 = resize_with_pad_rgb224(head_bgr, is_bgr=True, target_size=224)
        lw_224 = resize_with_pad_rgb224(lw_bgr, is_bgr=True, target_size=224)
        rw_224 = resize_with_pad_rgb224(rw_bgr, is_bgr=True, target_size=224)

        sonic_msg, sonic_ts = self.sonic_sub.get_latest()
        sonic_fresh = sonic_msg is not None and (now_m - sonic_ts) < 0.8
        if require_sonic and not sonic_fresh:
            raise RuntimeError("未检测到本机 SONIC (:5557 g1_debug) 实时状态！请先在独立终端启动 start_pc_sonic_control.sh")

        if sonic_fresh and sonic_msg is not None:
            bq = sonic_msg["body_q"].copy()
            bquat = sonic_msg["base_quat"].copy()
            eul = quat_wxyz_to_euler_xyz(bquat)
            roll, pitch, yaw = float(eul[0]), float(eul[1]), float(eul[2])
            if self._prev_obs_yaw is not None and self._prev_obs_mono is not None:
                dt = max(now_m - self._prev_obs_mono, 1.0 / 60.0)
                if dt < 1.0:
                    dyaw = (yaw - self._prev_obs_yaw + np.pi) % (2.0 * np.pi) - np.pi
                    yaw_vel = float(np.clip(dyaw / dt, -3.0, 3.0))
                else:
                    yaw_vel = 0.0
            else:
                yaw_vel = 0.0
            self._prev_obs_yaw = yaw
            self._prev_obs_mono = now_m
            root_3 = np.array([roll, pitch, yaw_vel], dtype=np.float32)
        else:
            bq = SONIC_DEFAULT_ANGLES_29.copy()
            root_3 = np.zeros(3, dtype=np.float32)

        hand_msg, hand_ts = self.hand_poller.get_latest_sample()
        if hand_msg is not None and (now_m - hand_ts) < 1.5:
            hs12 = hand_msg["hand_state_12"].copy()
        else:
            hs12 = np.zeros(12, dtype=np.float32)

        state_46 = assemble_frame_46_from_mujoco29(bq, root_3, hs12)
        with self._lock:
            prompt = self.task_prompt
            num_steps = int(self.num_steps)
            img_transport = self.image_transport
            jpg_q = int(self.jpeg_quality)
            rtc_on = bool(self.rtc_enabled)
            rtc_d_cfg = int(self.rtc_inference_delay)
            rtc_s_cfg = int(self.rtc_execution_horizon)
            rtc_beta = float(self.rtc_max_guidance_weight)
            replan_s = float(self.replan_interval_s)
            prev_chunk = self._active_chunk

        if img_transport == "jpeg":
            head_payload: Any = encode_rgb224_jpeg(head_224, quality=jpg_q)
            lw_payload: Any = encode_rgb224_jpeg(lw_224, quality=jpg_q)
            rw_payload: Any = encode_rgb224_jpeg(rw_224, quality=jpg_q)
        else:
            head_payload = head_224
            lw_payload = lw_224
            rw_payload = rw_224

        req: Dict[str, Any] = {
            "observation/head_image_left": head_payload,
            "observation/left_wrist_image": lw_payload,
            "observation/right_wrist_image": rw_payload,
            "observation/state": state_46,
            "prompt": prompt,
            "inference/num_steps": num_steps,
        }

        rtc_meta = {
            "rtc_requested": False,
            "delay_d": 0,
            "exec_s": 0,
            "prefix_len": 0,
            "prev_chunk": prev_chunk,
        }
        if rtc_on and prev_chunk is not None:
            elapsed_prev = max(0.0, now_m - prev_chunk.obs_mono_ts)
            prefix_rem = extract_rtc_prefix_30hz(prev_chunk.actions_46, elapsed_prev, chunk_fps=VLA_CHUNK_FPS)
            if prefix_rem is not None and prefix_rem.shape[0] >= 3:
                vlen = int(prefix_rem.shape[0])
                if rtc_d_cfg > 0:
                    d_eff = min(rtc_d_cfg, max(1, vlen - 1), VLA_ACTION_HORIZON - 5)
                else:
                    ema_ms = float(self.vla_client.infer_ms_ema or self.vla_client.last_infer_ms or 0.0)
                    est_d = int(math.ceil((ema_ms / 1000.0) * VLA_CHUNK_FPS)) + 1 if ema_ms > 0.0 else 5
                    d_eff = int(np.clip(est_d, 1, min(25, max(1, vlen - 1))))

                if rtc_s_cfg > 0:
                    s_eff = min(rtc_s_cfg, max(1, VLA_ACTION_HORIZON - d_eff - 2))
                else:
                    auto_s = int(round(replan_s * VLA_CHUNK_FPS))
                    s_eff = int(np.clip(auto_s, 1, max(1, VLA_ACTION_HORIZON - d_eff - 4)))

                req["rtc/action_prefix"] = prefix_rem
                req["rtc/inference_delay"] = d_eff
                req["rtc/execution_horizon"] = s_eff
                req["rtc/max_guidance_weight"] = rtc_beta
                rtc_meta.update(
                    {
                        "rtc_requested": True,
                        "delay_d": d_eff,
                        "exec_s": s_eff,
                        "prefix_len": vlen,
                    }
                )

        meta = {
            "body_q_29": bq,
            "root_3": root_3,
            "hand_state_12": hs12,
            "sonic_fresh": sonic_fresh,
            "num_steps": num_steps,
            "image_transport": img_transport,
            "rtc_meta": rtc_meta,
        }
        return req, now_m, meta

    def run_single_inference_step(self, require_sonic: bool = False) -> ActiveVLAChunk:
        req, t_obs, meta = self.build_live_observation(require_sonic=require_sonic)
        actions_46, infer_ms, resp = self.vla_client.infer(req)
        if actions_46.ndim != 2 or actions_46.shape[1] < TOTAL_DIM:
            raise RuntimeError(f"VLA 返回动作维度异常: {actions_46.shape}")
        actions_46 = actions_46[:, :TOTAL_DIM].astype(np.float32)
        if not np.isfinite(actions_46).all():
            raise RuntimeError("VLA 返回动作包含 NaN/Inf，已拒绝执行！")

        t_recv = time.monotonic()
        rtc_meta = meta["rtc_meta"]
        prev_chunk: Optional[ActiveVLAChunk] = rtc_meta["prev_chunk"]
        seam_arm_jump: Optional[float] = None
        seam_hand_jump: Optional[float] = None
        if prev_chunk is not None and (t_recv - prev_chunk.obs_mono_ts) < 1.65:
            old_at_recv = interpolate_chunk_30hz(prev_chunk.actions_46, t_recv - prev_chunk.obs_mono_ts)
            new_at_recv = interpolate_chunk_30hz(actions_46, t_recv - t_obs)
            q_old, _, h_old = unpack_action46_to_mujoco(old_at_recv)
            q_new, _, h_new = unpack_action46_to_mujoco(new_at_recv)
            seam_arm_jump = round(float(np.max(np.abs(q_new[15:29] - q_old[15:29]))), 4)
            seam_hand_jump = round(float(np.max(np.abs(h_new - h_old))), 4)

        srv_t = resp.get("server_timing", {}) if isinstance(resp, dict) else {}
        rtc_used = bool(srv_t.get("rtc_active", rtc_meta["rtc_requested"]))

        with self._lock:
            self._chunk_counter += 1
            cid = self._chunk_counter
            chunk = ActiveVLAChunk(
                actions_46=actions_46,
                obs_mono_ts=t_obs,
                recv_mono_ts=t_recv,
                infer_ms=round(infer_ms, 1),
                chunk_id=cid,
                prompt=str(req["prompt"]),
                rtc_used=rtc_used,
            )
            self._chunk_swap_mono = t_recv
            self._chunk_swap_from46 = self._last_cmd_action46.copy()
            self._active_chunk = chunk
            self._last_rtc_info = {
                "rtc_used": rtc_used,
                "delay_d": int(rtc_meta["delay_d"]) if rtc_used else 0,
                "exec_s": int(rtc_meta["exec_s"]) if rtc_used else 0,
                "prefix_len": int(rtc_meta["prefix_len"]) if rtc_used else 0,
                "seam_arm_jump_rad": seam_arm_jump,
                "seam_hand_jump": seam_hand_jump,
            }

            q0, r0, h0 = unpack_action46_to_mujoco(actions_46[0])
            q_end, r_end, h_end = unpack_action46_to_mujoco(actions_46[-1])
            bq_cur = meta["body_q_29"]
            self._last_dry_summary = {
                "chunk_id": cid,
                "infer_ms": round(infer_ms, 1),
                "gpu_ms": round(float(srv_t.get("gpu_ms", 0.0) or 0.0), 1),
                "num_steps": int(meta["num_steps"]),
                "rtc_used": rtc_used,
                "seam_arm_jump_rad": seam_arm_jump,
                "seam_hand_jump": seam_hand_jump,
                "horizon": int(actions_46.shape[0]),
                "left_arm_delta_rad": round(float(np.max(np.abs(q_end[15:22] - bq_cur[15:22]))), 3),
                "right_arm_delta_rad": round(float(np.max(np.abs(q_end[22:29] - bq_cur[22:29]))), 3),
                "leg_delta_rad": round(float(np.max(np.abs(q_end[0:12] - bq_cur[0:12]))), 3),
                "pred_yaw_vel_max": round(float(np.max(np.abs(actions_46[:, 33]))), 3),
                "left_hand_pred_end": [round(float(x), 3) for x in h_end[0:6]],
                "right_hand_pred_end": [round(float(x), 3) for x in h_end[6:12]],
                "left_hand_pred_max": round(float(np.max(actions_46[:, 34:40])), 3),
                "right_hand_pred_max": round(float(np.max(actions_46[:, 40:46])), 3),
                "sonic_fresh": bool(meta["sonic_fresh"]),
                "updated_at": time.strftime("%H:%M:%S"),
            }
        return chunk

    # -----------------------------------------------------------------------
    # Safe Mode Transitions
    # -----------------------------------------------------------------------
    def set_disarmed(self) -> Dict[str, Any]:
        with self._lock:
            self._mode = "DISARMED"
            self._active_chunk = None
            self._watchdog_stalled = False
            self._sonic_ever_online_in_active_mode = False
            self._stand_wake_deadline_mono = 0.0
            self._last_bridge_error = ""
        return self.status_dict()

    def set_dry_run(self, enabled: bool = True) -> Dict[str, Any]:
        if not enabled:
            return self.set_disarmed()
        with self._lock:
            if self._mode in ("PLANNER_STAND", "VLA_ACTIVE"):
                raise RuntimeError("当前处于真机运控激活态，不能直接切 Dry-Run；请先停机或暂停")
            self._active_chunk = None
        # Run 1 immediate dry-run query so user gets instant feedback
        self.run_single_inference_step(require_sonic=False)
        with self._lock:
            self._mode = "DRY_RUN"
            self._last_bridge_error = ""
        return self.status_dict()

    def _is_sonic_port_listening(self) -> bool:
        """Check whether local `g1_deploy_onnx_ref` is listening on its :5557 output port
        (in WAIT_FOR_CONTROL standby, SONIC binds :5557 and publishes only `robot_config`,
        not `g1_debug`, until it receives `command(start=True)`).
        """
        try:
            with socket.create_connection((self.sonic_debug_host, self.sonic_debug_port), timeout=0.25):
                return True
        except OSError:
            return False

    def enter_planner_stand(self, open_hands: bool = True, allow_wake: bool = True) -> Dict[str, Any]:
        sonic_st = self.sonic_sub.status_dict()
        sonic_online = bool(sonic_st["online"])
        if not sonic_online:
            if not allow_wake:
                # Pausing when SONIC has already exited: drop cleanly to DISARMED, never arm a wake window!
                return self.set_disarmed()
            if not self._is_sonic_port_listening():
                raise RuntimeError("未检测到本机 SONIC (:5557) 运行！请先在独立终端启动 ./g1_edu_u8/scripts/start_pc_sonic_control.sh")
        now_m = time.monotonic()
        with self._lock:
            self._mode = "PLANNER_STAND"
            self._active_chunk = None
            self._watchdog_stalled = False
            self._last_bridge_error = ""
            self._sonic_ever_online_in_active_mode = sonic_online
            # Only open a strict 2.5s one-shot wake window when user explicitly clicks Stand while SONIC is in WAIT_FOR_CONTROL
            self._stand_wake_deadline_mono = 0.0 if sonic_online else (now_m + 2.5)
            if open_hands:
                self._hand_open_request = True
        if self._zmq_pub is not None:
            # Send initial idle planner frame before switching command(start=True, planner=True)
            self._zmq_pub.send(build_planner_message(0, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], -1.0, -1.0))
            self._zmq_pub.send(build_command_message(start=True, stop=False, planner=True))
        return self.status_dict()

    def start_vla_active(self) -> Dict[str, Any]:
        # 1. Verify SONIC is alive and grab fresh measured standing pose
        sonic_msg, sonic_ts = self.sonic_sub.get_latest()
        now_m = time.monotonic()
        if sonic_msg is None or (now_m - sonic_ts) > 0.8:
            raise RuntimeError("SONIC (:5557) 未在线，禁止切入 VLA 闭环！请先点击「① 站立就绪」确认 G1 站稳")

        # 2. Clear any stale chunk from prior trial & fetch 1 fresh unconditioned chunk BEFORE switching SONIC mode!
        with self._lock:
            self._active_chunk = None
        chunk = self.run_single_inference_step(require_sonic=True)

        meas_q29 = sonic_msg["body_q"].copy()
        meas_eul = quat_wxyz_to_euler_xyz(sonic_msg["base_quat"])
        hand_msg, _ = self.hand_poller.get_latest_sample()
        meas_h12 = hand_msg["hand_state_12"].copy() if hand_msg is not None else np.zeros(12, dtype=np.float32)
        meas_act46 = assemble_frame_46_from_mujoco29(
            meas_q29, np.array([meas_eul[0], meas_eul[1], 0.0], dtype=np.float32), meas_h12
        )

        with self._lock:
            now_sw = time.monotonic()
            self._entry_start_mono = now_sw
            self._entry_q29 = meas_q29.copy()
            self._entry_roll = float(meas_eul[0])
            self._entry_pitch = float(meas_eul[1])
            self._last_cmd_q29 = meas_q29.copy()
            self._last_cmd_action46 = meas_act46.copy()
            self._chunk_swap_mono = now_sw
            self._chunk_swap_from46 = meas_act46.copy()
            self._accumulated_yaw = 0.0
            self._pending_hand_12 = meas_h12.copy()
            self._watchdog_stalled = False
            self._sonic_ever_online_in_active_mode = True
            self._stand_wake_deadline_mono = 0.0
            self._last_bridge_error = ""

            # Pre-prime 5-frame Protocol v1 pose window at current measured posture
            self._pose_buf_q.clear()
            self._pose_buf_dq.clear()
            self._pose_buf_quat.clear()
            self._pose_buf_fidx.clear()
            q_isaac = meas_q29[MUJOCO_TO_ISAACLAB_IDX].astype(np.float32)
            dq_zero = np.zeros(29, dtype=np.float32)
            quat0 = euler_xyz_to_quat_wxyz(self._entry_roll, self._entry_pitch, 0.0)
            for _ in range(self._pose_window_N):
                self._pose_buf_q.append(q_isaac)
                self._pose_buf_dq.append(dq_zero)
                self._pose_buf_quat.append(quat0)
                self._pose_buf_fidx.append(self._global_frame_idx)
                self._global_frame_idx += 1

            primed_packet = pack_pose_message(
                {
                    "joint_pos": np.stack(self._pose_buf_q, axis=0),
                    "joint_vel": np.stack(self._pose_buf_dq, axis=0),
                    "body_quat_w": np.stack(self._pose_buf_quat, axis=0),
                    "frame_index": np.asarray(self._pose_buf_fidx, dtype=np.int64),
                },
                topic="pose",
                version=1,
            )
            self._mode = "VLA_ACTIVE"

        if self._zmq_pub is not None:
            # Send pre-primed pose window FIRST, then command(planner=False) to enter STREAMED_MOTION smoothly
            self._zmq_pub.send(primed_packet)
            self._zmq_pub.send(build_command_message(start=True, stop=False, planner=False))
        return self.status_dict()

    def pause_to_stand(self) -> Dict[str, Any]:
        """Immediately return SONIC to safe zero-velocity `PLANNER_STAND` without dropping held objects."""
        return self.enter_planner_stand(open_hands=False, allow_wake=False)

    def command_open_hands(self) -> Dict[str, Any]:
        with self._lock:
            self._hand_open_request = True
            self._pending_hand_12 = np.zeros(12, dtype=np.float32)
        return self.status_dict()

    def update_runtime_params(self, patch: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            if "task_prompt" in patch and patch["task_prompt"] is not None:
                self.task_prompt = str(patch["task_prompt"]).strip()
            if "replan_interval_s" in patch and patch["replan_interval_s"] is not None:
                self.replan_interval_s = float(np.clip(float(patch["replan_interval_s"]), 0.20, 1.40))
            if "entry_ramp_s" in patch and patch["entry_ramp_s"] is not None:
                self.entry_ramp_s = float(np.clip(float(patch["entry_ramp_s"]), 0.50, 3.50))
            if "max_joint_vel_rad_s" in patch and patch["max_joint_vel_rad_s"] is not None:
                self.max_joint_vel_rad_s = float(np.clip(float(patch["max_joint_vel_rad_s"]), 0.40, 5.00))
            if "hand_driver_mode" in patch and patch["hand_driver_mode"] in ("direct_6dof", "primitive_p1"):
                self.hand_driver_mode = str(patch["hand_driver_mode"])
            if "hand_speed_1000" in patch and patch["hand_speed_1000"] is not None:
                self.hand_speed_1000 = int(np.clip(int(patch["hand_speed_1000"]), 80, 900))
            if "num_steps" in patch and patch["num_steps"] is not None:
                self.num_steps = int(np.clip(int(patch["num_steps"]), 1, 20))
            if "image_transport" in patch and patch["image_transport"] in ("jpeg", "raw"):
                self.image_transport = str(patch["image_transport"])
            if "jpeg_quality" in patch and patch["jpeg_quality"] is not None:
                self.jpeg_quality = int(np.clip(int(patch["jpeg_quality"]), 75, 98))
            if "rtc_enabled" in patch and patch["rtc_enabled"] is not None:
                val = patch["rtc_enabled"]
                self.rtc_enabled = val if isinstance(val, bool) else str(val).strip().lower() in ("1", "true", "yes", "on")
            if "rtc_inference_delay" in patch and patch["rtc_inference_delay"] is not None:
                self.rtc_inference_delay = int(np.clip(int(patch["rtc_inference_delay"]), 0, 25))
            if "rtc_execution_horizon" in patch and patch["rtc_execution_horizon"] is not None:
                self.rtc_execution_horizon = int(np.clip(int(patch["rtc_execution_horizon"]), 0, 40))
            if "rtc_max_guidance_weight" in patch and patch["rtc_max_guidance_weight"] is not None:
                self.rtc_max_guidance_weight = float(np.clip(float(patch["rtc_max_guidance_weight"]), 0.5, 10.0))
        self.vla_client.update_config(patch)
        return self.status_dict()

    # -----------------------------------------------------------------------
    # Background Real-Time Worker Loops
    # -----------------------------------------------------------------------
    def _vla_replan_loop(self) -> None:
        while self._running:
            with self._lock:
                mode = self._mode
                replan_dt = self.replan_interval_s
                chunk = self._active_chunk

            if mode not in ("DRY_RUN", "VLA_ACTIVE"):
                time.sleep(0.08)
                continue

            now_m = time.monotonic()
            if chunk is not None and (now_m - chunk.obs_mono_ts) < replan_dt:
                time.sleep(min(0.03, replan_dt - (now_m - chunk.obs_mono_ts)))
                continue

            try:
                self.run_single_inference_step(require_sonic=(mode == "VLA_ACTIVE"))
                with self._lock:
                    self._last_bridge_error = ""
            except Exception as exc:
                with self._lock:
                    self._last_bridge_error = str(exc)
                time.sleep(0.20)

    def _sonic_50hz_loop(self) -> None:
        dt = 1.0 / SONIC_CONTROL_HZ
        next_tick = time.monotonic()
        prev_send_m = 0.0
        last_stand_start_cmd_m = 0.0

        while self._running:
            now_m = time.monotonic()
            if now_m < next_tick:
                time.sleep(min(0.005, next_tick - now_m))
                continue
            next_tick += dt
            if now_m - next_tick > dt * 3.0:
                next_tick = now_m + dt

            with self._lock:
                mode = self._mode
                ever_online = self._sonic_ever_online_in_active_mode
                wake_deadline = self._stand_wake_deadline_mono

            if mode in ("DISARMED", "DRY_RUN"):
                continue

            # Safety Lock 1 & 2: Auto-disarm if SONIC exits/disconnects or fails to wake within 2.5s.
            # Prevents a stale PLANNER_STAND state from EVER auto-waking a newly launched SONIC process!
            sonic_online = bool(self.sonic_sub.status_dict()["online"])
            if sonic_online:
                if not ever_online or wake_deadline > 0.0:
                    with self._lock:
                        self._sonic_ever_online_in_active_mode = True
                        self._stand_wake_deadline_mono = 0.0
                    ever_online = True
                    wake_deadline = 0.0
            else:
                if ever_online or mode == "VLA_ACTIVE":
                    with self._lock:
                        self._mode = "DISARMED"
                        self._watchdog_stalled = False
                        self._sonic_ever_online_in_active_mode = False
                        self._stand_wake_deadline_mono = 0.0
                        self._last_bridge_error = (
                            "检测到 SONIC (:5557) 已离线/退出，已自动退回 DISARMED 零输出安全态"
                            "（重新上机请先将机器人安全落地，再手动点击「① 站立就绪」）"
                        )
                    continue
                if wake_deadline <= 0.0 or now_m > wake_deadline:
                    with self._lock:
                        self._mode = "DISARMED"
                        self._watchdog_stalled = False
                        self._sonic_ever_online_in_active_mode = False
                        self._stand_wake_deadline_mono = 0.0
                        self._last_bridge_error = (
                            "点击「① 站立就绪」后 2.5s 内未收到 SONIC (:5557) 上线反馈，已自动退回 DISARMED"
                        )
                    continue

            if mode == "PLANNER_STAND":
                if self._zmq_pub is not None:
                    self._zmq_pub.send(build_planner_message(0, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], -1.0, -1.0))
                    # Only within the explicit 2.5s one-shot wake window after clicking Stand:
                    if not sonic_online and wake_deadline > 0.0 and now_m <= wake_deadline:
                        if (now_m - last_stand_start_cmd_m) >= 0.25:
                            self._zmq_pub.send(build_command_message(start=True, stop=False, planner=True))
                            last_stand_start_cmd_m = now_m
                if prev_send_m > 0.0:
                    inst = 1.0 / max(now_m - prev_send_m, 1e-4)
                    self._sonic_send_hz = inst if self._sonic_send_hz <= 0.0 else (0.9 * self._sonic_send_hz + 0.1 * inst)
                prev_send_m = now_m
                continue

            if mode == "VLA_ACTIVE":
                pose_pkt = self._step_vla_50hz_tick(now_m, dt)
                if pose_pkt is not None and self._zmq_pub is not None:
                    self._zmq_pub.send(pose_pkt)
                if prev_send_m > 0.0:
                    inst = 1.0 / max(now_m - prev_send_m, 1e-4)
                    self._sonic_send_hz = inst if self._sonic_send_hz <= 0.0 else (0.9 * self._sonic_send_hz + 0.1 * inst)
                prev_send_m = now_m

    def _step_vla_50hz_tick(self, now_m: float, dt: float) -> Optional[bytes]:
        with self._lock:
            chunk = self._active_chunk
            if chunk is None:
                return None

            chunk_age = now_m - chunk.obs_mono_ts
            stalled = chunk_age > 1.75
            self._watchdog_stalled = stalled

            raw_46 = interpolate_chunk_30hz(chunk.actions_46, chunk_age, chunk_fps=VLA_CHUNK_FPS)

            # 1. Inter-chunk raised-cosine blend (0.04s tiny anti-jitter when RTC guided, 0.16s when RTC OFF)
            eff_blend_s = self.rtc_post_blend_s if chunk.rtc_used else self.chunk_blend_s
            if eff_blend_s > 1e-3 and (now_m - self._chunk_swap_mono) < eff_blend_s:
                u_b = np.clip((now_m - self._chunk_swap_mono) / eff_blend_s, 0.0, 1.0)
                w_b = 0.5 * (1.0 - float(np.cos(np.pi * u_b)))
                act_46 = ((1.0 - w_b) * self._chunk_swap_from46 + w_b * raw_46).astype(np.float32)
            else:
                act_46 = raw_46

            q29_tgt, root_tgt, hand12_tgt = unpack_action46_to_mujoco(act_46)

            # 2. Entry raised-cosine ramp (1.5s from measured standing pose)
            if self.entry_ramp_s > 1e-3 and (now_m - self._entry_start_mono) < self.entry_ramp_s:
                u_e = np.clip((now_m - self._entry_start_mono) / self.entry_ramp_s, 0.0, 1.0)
                w_e = 0.5 * (1.0 - float(np.cos(np.pi * u_e)))
            else:
                w_e = 1.0

            blended_q29 = (1.0 - w_e) * self._entry_q29 + w_e * q29_tgt
            roll_eff = (1.0 - w_e) * self._entry_roll + w_e * float(np.clip(root_tgt[0], -0.45, 0.45))
            pitch_eff = (1.0 - w_e) * self._entry_pitch + w_e * float(np.clip(root_tgt[1], -0.55, 0.65))
            yaw_vel_eff = 0.0 if stalled else (w_e * float(np.clip(root_tgt[2], -self.max_yaw_vel_rad_s, self.max_yaw_vel_rad_s)))

            # 3. Per-joint velocity hard safety clamp (or freeze if watchdog stalled)
            if stalled:
                safe_q29 = self._last_cmd_q29.copy()
                dq29 = np.zeros(29, dtype=np.float32)
            else:
                max_step = self.max_joint_vel_rad_s * dt
                delta_q = np.clip(blended_q29 - self._last_cmd_q29, -max_step, max_step).astype(np.float32)
                safe_q29 = (self._last_cmd_q29 + delta_q).astype(np.float32)
                dq29 = (delta_q / dt).astype(np.float32)

            self._last_cmd_q29 = safe_q29
            self._accumulated_yaw += yaw_vel_eff * dt
            quat_wxyz = euler_xyz_to_quat_wxyz(roll_eff, pitch_eff, self._accumulated_yaw)

            self._last_cmd_action46 = assemble_frame_46_from_mujoco29(
                safe_q29,
                np.array([roll_eff, pitch_eff, yaw_vel_eff], dtype=np.float32),
                hand12_tgt,
            )
            self._pending_hand_12 = hand12_tgt.copy()

            # 4. Permute MuJoCo 29D -> IsaacLab 29D for ZMQEndpointInterface Protocol v1!
            self._pose_buf_q.append(safe_q29[MUJOCO_TO_ISAACLAB_IDX])
            self._pose_buf_dq.append(dq29[MUJOCO_TO_ISAACLAB_IDX])
            self._pose_buf_quat.append(quat_wxyz)
            self._pose_buf_fidx.append(self._global_frame_idx)
            self._global_frame_idx += 1

            if len(self._pose_buf_fidx) < self._pose_window_N:
                return None

            return pack_pose_message(
                {
                    "joint_pos": np.stack(self._pose_buf_q, axis=0),
                    "joint_vel": np.stack(self._pose_buf_dq, axis=0),
                    "body_quat_w": np.stack(self._pose_buf_quat, axis=0),
                    "frame_index": np.asarray(self._pose_buf_fidx, dtype=np.int64),
                },
                topic="pose",
                version=1,
            )

    def _hand_30hz_loop(self) -> None:
        period = 1.0 / HAND_CONTROL_HZ
        conn: Optional[http.client.HTTPConnection] = None
        last_sent_l: Optional[list[int]] = None
        last_sent_r: Optional[list[int]] = None
        last_prim_l: Optional[float] = None
        last_prim_r: Optional[float] = None

        while self._running:
            t0 = time.monotonic()
            with self._lock:
                mode = self._mode
                open_req = self._hand_open_request
                if open_req:
                    self._hand_open_request = False
                h12 = self._pending_hand_12.copy()
                drv_mode = self.hand_driver_mode
                spd = self.hand_speed_1000

            try:
                if open_req:
                    if conn is None:
                        conn = http.client.HTTPConnection(self.orin_host, self.orin_port, timeout=0.8)
                    body = json.dumps({"left_1000": [0] * 6, "right_1000": [0] * 6, "speed": 450}).encode("utf-8")
                    conn.request("POST", "/hand/command", body=body, headers={"Content-Type": "application/json"})
                    conn.getresponse().read()
                    last_sent_l = [0] * 6
                    last_sent_r = [0] * 6
                    last_prim_l = 0.0
                    last_prim_r = 0.0
                elif mode == "VLA_ACTIVE":
                    if drv_mode == "direct_6dof":
                        cmd_l = sanitize_revo2_6dof_1000(h12[0:6])
                        cmd_r = sanitize_revo2_6dof_1000(h12[6:12])
                        need_l = (
                            last_sent_l is None
                            or max(abs(cmd_l[i] - last_sent_l[i]) for i in range(6)) >= 10
                            or (cmd_l == [0] * 6 and last_sent_l != [0] * 6)
                        )
                        need_r = (
                            last_sent_r is None
                            or max(abs(cmd_r[i] - last_sent_r[i]) for i in range(6)) >= 10
                            or (cmd_r == [0] * 6 and last_sent_r != [0] * 6)
                        )
                        if need_l or need_r:
                            if conn is None:
                                conn = http.client.HTTPConnection(self.orin_host, self.orin_port, timeout=0.8)
                            payload = {
                                "left_1000": cmd_l if need_l else None,
                                "right_1000": cmd_r if need_r else None,
                                "speed": spd,
                            }
                            conn.request(
                                "POST",
                                "/hand/command",
                                body=json.dumps(payload).encode("utf-8"),
                                headers={"Content-Type": "application/json"},
                            )
                            conn.getresponse().read()
                            if need_l:
                                last_sent_l = cmd_l
                            if need_r:
                                last_sent_r = cmd_r
                    else:
                        # Tactile primitive P1 assist mode (`cylinder_power` + hybrid force hold)
                        prog_l = round(float(1.0 - grasp_open_ratio(h12[0:6])), 3)
                        prog_r = round(float(1.0 - grasp_open_ratio(h12[6:12])), 3)
                        if (
                            last_prim_l is None
                            or last_prim_r is None
                            or abs(prog_l - last_prim_l) >= 0.025
                            or abs(prog_r - last_prim_r) >= 0.025
                        ):
                            if conn is None:
                                conn = http.client.HTTPConnection(self.orin_host, self.orin_port, timeout=0.8)
                            payload = {
                                "left": {
                                    "primitive": "cylinder_power" if prog_l > 0.05 else "open",
                                    "progress": prog_l,
                                    "use_force_hold": True,
                                },
                                "right": {
                                    "primitive": "cylinder_power" if prog_r > 0.05 else "open",
                                    "progress": prog_r,
                                    "use_force_hold": True,
                                },
                            }
                            conn.request(
                                "POST",
                                "/hand/primitive",
                                body=json.dumps(payload).encode("utf-8"),
                                headers={"Content-Type": "application/json"},
                            )
                            conn.getresponse().read()
                            last_prim_l = prog_l
                            last_prim_r = prog_r
            except Exception:
                if conn is not None:
                    try:
                        conn.close()
                    except Exception:
                        pass
                    conn = None

            elapsed = time.monotonic() - t0
            if elapsed < period:
                time.sleep(period - elapsed)

    def status_dict(self) -> Dict[str, Any]:
        now_m = time.monotonic()
        with self._lock:
            mode = self._mode
            prompt = self.task_prompt
            chunk = self._active_chunk
            dry = dict(self._last_dry_summary) if self._last_dry_summary else None
            cmd_h12 = [round(float(x), 3) for x in self._pending_hand_12]
            acc_yaw_deg = round(float(np.degrees(self._accumulated_yaw)), 1)
            stalled = self._watchdog_stalled
            err = self._last_bridge_error
            replan_s = self.replan_interval_s
            entry_s = self.entry_ramp_s
            max_jv = self.max_joint_vel_rad_s
            drv = self.hand_driver_mode
            hspd = self.hand_speed_1000
            num_steps = self.num_steps
            img_transport = self.image_transport
            jpg_q = self.jpeg_quality
            rtc_on = self.rtc_enabled
            rtc_d = self.rtc_inference_delay
            rtc_s = self.rtc_execution_horizon
            rtc_beta = self.rtc_max_guidance_weight
            rtc_info = dict(self._last_rtc_info)
            shz = round(self._sonic_send_hz, 1) if mode in ("PLANNER_STAND", "VLA_ACTIVE") else 0.0

        chunk_progress = None
        if chunk is not None:
            age = now_m - chunk.obs_mono_ts
            step_30 = min(50.0, max(0.0, age * VLA_CHUNK_FPS))
            chunk_progress = {
                "chunk_id": chunk.chunk_id,
                "age_s": round(age, 2),
                "step_of_50": round(step_30, 1),
                "infer_ms": chunk.infer_ms,
            }

        return {
            "ok": True,
            "server_time": time.strftime("%H:%M:%S"),
            "mode": mode,
            "watchdog_stalled": stalled,
            "sonic_send_hz": shz,
            "accumulated_yaw_deg": acc_yaw_deg,
            "bridge_error": err,
            "params": {
                "task_prompt": prompt,
                "replan_interval_s": replan_s,
                "entry_ramp_s": entry_s,
                "max_joint_vel_rad_s": max_jv,
                "hand_driver_mode": drv,
                "hand_speed_1000": hspd,
                "num_steps": num_steps,
                "image_transport": img_transport,
                "jpeg_quality": jpg_q,
                "rtc_enabled": rtc_on,
                "rtc_inference_delay": rtc_d,
                "rtc_execution_horizon": rtc_s,
                "rtc_max_guidance_weight": rtc_beta,
            },
            "rtc": rtc_info,
            "vla": self.vla_client.status_dict(),
            "chunk": chunk_progress,
            "last_prediction": dry,
            "cmd_hand_norm_12": cmd_h12,
            "cameras": self.cam_hub.status_dict(),
            "sonic": self.sonic_sub.status_dict(),
            "hand": self.hand_poller.status_dict(),
        }

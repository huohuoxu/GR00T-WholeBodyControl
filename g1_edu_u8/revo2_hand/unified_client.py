"""Unified BrainCo Revo2 Tactile Hand client supporting both Sim (MuJoCo ZMQ 5560)
and Real (G1 Orin HTTP/JSON bridge 192.168.123.164:8765), including tactile-guarded grasping!

Channel order (6-DOF normalized 0..1000, aligned with real Stark SDK):
  [0] thumb_flex, [1] thumb_aux (opposition/abduction), [2] index, [3] middle, [4] ring, [5] pinky
"""

from __future__ import annotations

from functools import wraps
import json
import logging
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .constants import FINGER_NAMES as FINGER_NAMES_5, rad_to_stark1000
from .primitives import SimHandPrimitiveController, list_primitives_payload, resolve_primitive_name
from .sim_backend import SimRevo2Backend

# Safe collision-free hand presets in Stark [0..1000] units
HAND_PRESETS_1000: Dict[str, List[int]] = {
    "rest":      [400, 400,  50,  50,  50,  50],
    "open":      [150, 200,   0,   0,   0,   0],
    "pre_grasp": [  0, 840,   0,   0,   0,   0],  # Max-aperture C-clamp: thumb opposed, all fingers wide open!
    "pinch":     [460, 650, 620,  40,  40,  40],
    "fist_4f":   [180, 220, 850, 850, 850, 850],
    "fist":      [500, 640, 850, 850, 850, 850],
}


def primitive_snapshot(state: dict) -> dict:
    """Fields shared by single and batch Orin command responses."""
    keys = ("primitive_status", "left_touch_net", "right_touch_net", "left_pos_1000",
            "right_pos_1000", "left_currents", "right_currents")
    return {k: state[k] for k in keys}


def _serialized_command(method):
    """Prevent rearming during multi-step manual gestures. Polling remains independent."""
    @wraps(method)
    def run(self, *args, **kwargs):
        with self._command_lock:
            return method(self, *args, **kwargs)
    return run


class UnifiedHandClient:
    """Unified Revo2 hand & 10-finger tactile interface for Sim and Real."""

    def __init__(
        self,
        mode: str = "sim",
        sim_host: str = "127.0.0.1",
        sim_port: int = 5560,
        real_host: str = "192.168.123.164",
        real_port: int = 8765,
        sim_tactile_primitives: Optional[Dict[str, Any]] = None,
    ):
        if mode not in ("sim", "real"):
            raise ValueError("Expected sim or real hand mode")
        self._command_lock = threading.RLock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.mode = mode
        self._sim_host = sim_host
        self._sim_port = sim_port
        self._io_lock = threading.Lock()
        self.real_base_url = f"http://{real_host}:{real_port}"
        # Bypass any local HTTP_PROXY (e.g. 127.0.0.1:7897) for direct 192.168.123.x Ethernet
        self._direct_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self._sim: Optional[SimRevo2Backend] = None
        if self.mode == "sim":
            self._last_episode = None
            self._last_time = None
            self._last_sample = 0
            self._controllers = {
                side: SimHandPrimitiveController(side, **(sim_tactile_primitives or {}))
                for side in ("left", "right")
            }
            self._sim = SimRevo2Backend(host=sim_host, port=sim_port, timeout_ms=1200)

    def _reconnect_sim(self) -> None:
        if self._sim is not None:
            try:
                self._sim.close()
            except Exception:
                pass
        self._sim = SimRevo2Backend(host=self._sim_host, port=self._sim_port, timeout_ms=1200)

    def _http_json(self, path: str, payload: Optional[Dict[str, Any]] = None, timeout: float = 4.0) -> Dict[str, Any]:
        url = f"{self.real_base_url}{path}"
        if payload is None:
            req = urllib.request.Request(url, method="GET")
        else:
            body = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
        try:
            with self._direct_opener.open(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code == 400:
                raise ValueError(json.load(exc)["error"]) from exc
            raise

    def _sim_request(self, **payload) -> Dict[str, Any]:
        """Caller holds _io_lock across each complete read/compute/write cycle."""
        if self._sim is None:
            raise RuntimeError("Hand client closed")
        try:
            response = self._sim._request(payload)
            if payload.get("cmd") == "reset_objects" and not response.get("ok", True):
                return response
            return response["state"]
        except Exception:
            self._reconnect_sim()
            raise

    @staticmethod
    def _forces(raw, side, external=False):
        forces = raw["touch_forces_N"]
        if external:
            forces = raw.get("external_touch_forces_N", forces)
        return [float(forces.get(f"{side}_{name}_touch", 0)) for name in FINGER_NAMES_5]

    def _check_sim_episode(self, raw) -> bool:
        """Check under _io_lock, including just before arming a new command."""
        episode = raw.get("episode_id")
        changed = ((self._last_episode is not None and episode != self._last_episode)
                   or (self._last_time is not None and raw["sim_time"] < self._last_time))
        self._last_episode = episode
        if changed:
            for controller in self._controllers.values():
                controller.disarm()
            self._last_time = None
            self._last_sample = 0
        return changed

    def _sim_primitive_loop(self) -> None:
        period = 1 / self._controllers["left"].loop_hz
        while not self._stop.is_set():
            start = time.monotonic()
            try:
                with self._io_lock:
                    if self._stop.is_set():
                        return
                    active = {s: c for s, c in self._controllers.items() if c.sm.armed}
                    if active:
                        raw = self._sim_request(cmd="get_state")
                        # A paused simulator must not accumulate slew steps
                        # or classify stiffness from copies of a single frame.
                        now = raw["sim_time"]
                        seq = raw.get("sample_seq", 0)
                        if (not self._check_sim_episode(raw) and now != self._last_time
                                and (seq <= 0 or seq > self._last_sample)):
                            targets = {
                                s: c.step(
                                    now,
                                    raw[f"{s}_q_active"],
                                    self._forces(raw, s, external=True),
                                    dq_active=raw.get(f"{s}_dq_active"),
                                    applied_target_1000=(
                                        rad_to_stark1000(raw[f"{s}_q_applied"]).tolist()
                                        if f"{s}_q_applied" in raw else None
                                    ),
                                )
                                for s, c in active.items()
                            }
                            self._last_time = now
                            if seq > 0:
                                self._last_sample = seq
                            if not self._stop.is_set():
                                self._sim_request(cmd="set_targets", unit="1000", **targets)
            except RuntimeError as exc:
                logging.warning("Sim primitive loop: %s", exc)
                self._stop.wait(0.2)
            self._stop.wait(max(0, period - (time.monotonic() - start)))

    def _sim_state(self, raw) -> Dict[str, Any]:
        st = {"mode": "sim", "touch_unit": "N", "primitive_status": {}}
        for key in ("sim_time", "episode_id", "sample_seq", "command_seq", "applied_command_seq",
                    "left_q_applied", "right_q_applied", "left_q_requested", "right_q_requested",
                    "left_dq_active", "right_dq_active"):
            if key in raw:
                st[key] = raw[key]
        for side, controller in self._controllers.items():
            forces = self._forces(raw, side)
            st[f"{side}_pos_1000"] = rad_to_stark1000(raw[f"{side}_q_active"]).tolist()
            st[f"{side}_touch"] = [round(x, 3) for x in forces]
            st[f"{side}_touch_net"] = [
                round(x * controller.sim_force_to_norm, 1) for x in self._forces(raw, side, external=True)
            ]
            st[f"{side}_states"] = list(controller.states)
            if f"{side}_q_applied" in raw:
                st[f"{side}_applied_target_1000"] = rad_to_stark1000(raw[f"{side}_q_applied"]).tolist()
            # No measured motor current in MuJoCo. Report the virtual current request.
            st[f"{side}_currents"] = list(controller.sm.last_cmd_currents)
            st["primitive_status"][side] = controller.sm.status_dict()
        return st

    def get_state(self) -> Dict[str, Any]:
        if self.mode == "real":
            return self._http_json("/hand/state")
        with self._io_lock:
            raw = self._sim_request(cmd="get_state")
            self._check_sim_episode(raw)
            return self._sim_state(raw)

    def command(self, left_1000=None, right_1000=None, speed=350) -> Dict[str, Any]:
        return self.set_positions_1000(left_1000, right_1000, speed)

    @_serialized_command
    def set_positions_1000(
        self,
        left_1000: Optional[Sequence[int]] = None,
        right_1000: Optional[Sequence[int]] = None,
        speed_1000: int = 350,
    ) -> Dict[str, Any]:
        targets = {}
        for side, values in (("left", left_1000), ("right", right_1000)):
            if values is not None:
                if len(values) != 6:
                    raise ValueError("Expected six hand positions")
                targets[side] = [int(np.clip(x, 0, 1000)) for x in values]
        if not targets:
            return self.get_state()
        if self.mode == "real":
            return self._http_json("/hand/command", {
                "left_1000": targets.get("left"), "right_1000": targets.get("right"), "speed": int(speed_1000),
            })
        with self._io_lock:
            for side in targets:
                self._controllers[side].disarm()
            return self._sim_state(self._sim_request(cmd="set_targets", unit="1000", **targets))

    @_serialized_command
    def set_preset(self, side: str, preset: str, speed_1000: int = 350) -> Dict[str, Any]:
        """Execute a named preset safely (including two-stage collision-free fist)."""
        if preset not in HAND_PRESETS_1000:
            raise ValueError(f"Unknown hand preset '{preset}', choose from {list(HAND_PRESETS_1000.keys())}")

        def _apply(p: List[int]) -> Dict[str, Any]:
            l_val = p if side in ("left", "both") else None
            r_val = p if side in ("right", "both") else None
            return self.set_positions_1000(left_1000=l_val, right_1000=r_val, speed_1000=speed_1000)

        if preset == "fist":
            _apply(HAND_PRESETS_1000["fist_4f"])
            time.sleep(0.55)
            return _apply(HAND_PRESETS_1000["fist"])
        elif preset == "pinch":
            _apply(HAND_PRESETS_1000["pre_grasp"])
            time.sleep(0.35)
            return _apply(HAND_PRESETS_1000["pinch"])
        else:
            return _apply(HAND_PRESETS_1000[preset])

    @_serialized_command
    def grasp_tactile(
        self,
        side: str,
        style: str = "power",
        force_thresh: float = 0.15,
        max_close_1000: int = 880,
        extra_squeeze_1000: int = 55,
        step_1000: int = 55,
    ) -> Dict[str, Any]:
        """Tactile-closed-loop grasp:
        1. Rotate thumb into opposition (`pre_grasp`) if not already positioned.
        2. Incrementally close active fingers while polling fingertip tactile forces.
        3. Lock each finger (+ gentle `extra_squeeze_1000` firm hold) once tactile force >= `force_thresh`.
        4. Report which fingers contacted the object and whether a stable grasp was achieved.
        """
        if side not in ("left", "right"):
            raise ValueError("grasp_tactile requires side='left' or 'right'")
        if self.mode == "sim":
            with self._io_lock:
                self._controllers[side].disarm()
        st0 = self.get_state()
        if self.mode == "real":
            # Orin disarms on /hand/command. Hold the measured pose before
            # polling contact, even if the grasp needs no further closure.
            st0 = self.command(**{f"{side}_1000": st0[f"{side}_pos_1000"]})
        cur = list(st0["left_pos_1000"] if side == "left" else st0["right_pos_1000"])

        # Step 1: Ensure thumb opposition (`thumb_aux` >= 750) before closing fingers around object
        if cur[1] < 700:
            prep = [120, 820, max(cur[2], 40), max(cur[3], 40), max(cur[4], 40), max(cur[5], 40)]
            if side == "left":
                self.set_positions_1000(left_1000=prep)
            else:
                self.set_positions_1000(right_1000=prep)
            time.sleep(0.40)
            cur = prep

        # Map 5 tactile sensors -> 6 motor channels:
        # touch[0]=thumb -> channel 0 (thumb_flex), touch[1..4]=index..pinky -> channels 2..5
        active_fingers = [0, 1] if style == "pinch" else [0, 1, 2, 3, 4]
        touch_to_motor = {0: 0, 1: 2, 2: 3, 3: 4, 4: 5}
        locked = {f_idx: False for f_idx in active_fingers}
        contacted = {FINGER_NAMES_5[f_idx]: False for f_idx in active_fingers}

        max_steps = max(4, int((max_close_1000 - 40) / max(step_1000, 15)) + 3)
        thumb_cap = 500 if self.mode == "real" else 800
        for _ in range(max_steps):
            st = self.get_state()
            forces = st["left_touch"] if side == "left" else st["right_touch"]

            for f_idx in active_fingers:
                if not locked[f_idx] and forces[f_idx] >= force_thresh:
                    locked[f_idx] = True
                    contacted[FINGER_NAMES_5[f_idx]] = True
                    m_ch = touch_to_motor[f_idx]
                    cap = thumb_cap if m_ch == 0 else max_close_1000
                    cur[m_ch] = min(cap, cur[m_ch] + extra_squeeze_1000)

            if all(locked.values()):
                if side == "left":
                    self.set_positions_1000(left_1000=cur, speed_1000=340)
                else:
                    self.set_positions_1000(right_1000=cur, speed_1000=340)
                time.sleep(0.20)
                break

            any_advanced = False
            for f_idx in active_fingers:
                if locked[f_idx]:
                    continue
                m_ch = touch_to_motor[f_idx]
                # Real Revo2 Thumb has 2 linked joints (official max 500); sim caps at 800
                cap = thumb_cap if m_ch == 0 else max_close_1000
                inc = int(step_1000 * 0.80) if m_ch == 0 else step_1000
                if cur[m_ch] < cap:
                    cur[m_ch] = min(cap, cur[m_ch] + inc)
                    any_advanced = True

            if side == "left":
                self.set_positions_1000(left_1000=cur, speed_1000=320)
            else:
                self.set_positions_1000(right_1000=cur, speed_1000=320)
            time.sleep(0.14)

            if not any_advanced:
                break

        time.sleep(0.25)
        final_st = self.get_state()
        final_forces = final_st["left_touch"] if side == "left" else final_st["right_touch"]
        for f_idx in active_fingers:
            if final_forces[f_idx] >= force_thresh:
                contacted[FINGER_NAMES_5[f_idx]] = True

        num_contacts = sum(1 for v in contacted.values() if v)
        grasped = num_contacts >= 2 or (num_contacts >= 1 and sum(final_forces) >= force_thresh * 1.8)
        return {
            "ok": True,
            "grasped": grasped,
            "num_fingers_in_contact": num_contacts,
            "finger_contacts": contacted,
            "final_touch_forces": final_forces,
            "final_pos_1000": final_st["left_pos_1000"] if side == "left" else final_st["right_pos_1000"],
            "touch_unit": final_st["touch_unit"],
        }

    def list_primitives(self) -> Dict[str, Any]:
        if self.mode == "real":
            return self._http_json("/hand/primitives")
        return list_primitives_payload()

    def _sim_commands(self, commands: Dict[str, dict], batch: bool) -> Dict[str, Any]:
        # Validate both entries before arming either hand.
        for side, cmd in commands.items():
            if side not in ("left", "right", "both"):
                raise ValueError(f"Invalid side '{side}', expected left|right|both")
            cmd["primitive"] = resolve_primitive_name(cmd["primitive"])
            cmd["progress"] = float(cmd["progress"])
            cmd["force_scale"] = float(cmd["force_scale"])

        with self._io_lock:
            raw = self._sim_request(cmd="get_state")
            self._check_sim_episode(raw)
            for side, cmd in commands.items():
                for s in (("left", "right") if side == "both" else (side,)):
                    self._controllers[s].sm.set_command(**cmd)
            state = self._sim_state(raw)
            if self._thread is None:
                self._thread = threading.Thread(
                    target=self._sim_primitive_loop, daemon=True, name="Revo2Primitives"
                )
                self._thread.start()

        snapshot = primitive_snapshot(state)
        result = {}
        for side in commands:
            status = state["primitive_status"]["left" if side == "both" else side]
            result[side] = {
                "ok": True, "side": side, "primitive": status["primitive"],
                "progress": status["progress"], "use_force_hold": status["use_force_hold"], **snapshot,
            }
        if batch:
            return {"ok": True, "left": result.get("left"), "right": result.get("right"), **snapshot}
        return next(iter(result.values()))

    @_serialized_command
    def set_primitive(
        self, side: str = "both", primitive: str = "open", progress: float = 0.0,
        use_force_hold: bool = True, idle_pose: str = "open", force_scale: float = 1.0,
    ) -> Dict[str, Any]:
        cmd = dict(primitive=primitive, progress=float(progress), use_force_hold=bool(use_force_hold),
                   idle_pose=idle_pose, force_scale=float(force_scale))
        if self.mode == "real":
            return self._http_json("/hand/primitive", {"side": side, **cmd})
        return self._sim_commands({side: cmd}, batch=False)

    @_serialized_command
    def set_primitives_batch(
        self, left: Optional[dict] = None, right: Optional[dict] = None,
        use_force_hold: bool = True, idle_pose: str = "open", force_scale: float = 1.0,
    ) -> Dict[str, Any]:
        options = dict(use_force_hold=bool(use_force_hold), idle_pose=idle_pose, force_scale=float(force_scale))
        hands = {s: cmd for s, cmd in (("left", left), ("right", right)) if cmd is not None}
        if not hands or not all(isinstance(cmd, dict) for cmd in hands.values()):
            raise ValueError("Expected a left or right primitive command")
        if self.mode == "real":
            return self._http_json("/hand/primitive", {**options, **hands})
        defaults = dict(primitive="open", progress=0.0, **options)
        commands = {s: {k: cmd.get(k, v) for k, v in defaults.items()} for s, cmd in hands.items()}
        return self._sim_commands(commands, batch=True)

    def calibrate_touch(self, side: str = "both", open_first: bool = True) -> Dict[str, Any]:
        """Run hardware tactile zero-drift reset+calibrate on G1 Orin (real mode only; keep fingers unloaded)."""
        if self.mode != "real":
            raise RuntimeError("calibrate_touch() is only supported in real mode")
        return self._http_json(
            "/hand/calibrate_touch",
            {"side": side, "open_first": bool(open_first)},
            timeout=10.0,
        )

    def set_sim_elastic_band(self, enable: bool) -> None:
        if self.mode == "sim":
            with self._io_lock:
                self._sim_request(cmd="set_elastic_band", enable=bool(enable))

    def reset_sim_objects(self, wait: bool = True, timeout_s: float = 2.0) -> Dict[str, Any]:
        if self.mode != "sim":
            raise RuntimeError("reset_sim_objects() is only supported in sim mode")
        with self._command_lock, self._io_lock:
            for controller in self._controllers.values():
                controller.disarm()
            prev_ep = self._sim_request(cmd="get_state").get("episode_id", 0)
            resp = self._sim_request(cmd="reset_objects")
            cur_ep = resp.get("episode_id", prev_ep)
            ok = bool(resp.get("ok", True))
            if not wait:
                return {"ok": ok, "mode": "sim", "reset_objects": ok, "episode_id": cur_ep}

            deadline = time.monotonic() + timeout_s
            while ok and cur_ep <= prev_ep and time.monotonic() < deadline:
                raw = self._sim_request(cmd="get_state")
                cur_ep = raw.get("episode_id", prev_ep)
                if cur_ep <= prev_ep:
                    time.sleep(min(0.005, max(0, deadline - time.monotonic())))
            acked = ok and cur_ep > prev_ep
            result = {"ok": acked, "mode": "sim", "reset_objects": acked,
                      "episode_id": cur_ep, "prev_episode_id": prev_ep}
            if not acked:
                result["error"] = ("Timed out waiting for simulator episode reset" if ok
                                   else resp.get("error", "Object reset failed"))
            return result

    def close(self) -> None:
        self._stop.set()
        with self._io_lock:
            if self._sim is not None:
                self._sim.close()
                self._sim = None
        if self._thread is not None:
            self._thread.join(timeout=1.5)

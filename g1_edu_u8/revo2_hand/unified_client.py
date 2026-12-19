"""Unified BrainCo Revo2 Tactile Hand client supporting both Sim (MuJoCo ZMQ 5560)
and Real (G1 Orin HTTP/JSON bridge 192.168.123.164:8765), including tactile-guarded grasping!

Channel order (6-DOF normalized 0..1000, aligned with real Stark SDK):
  [0] thumb_flex, [1] thumb_aux (opposition/abduction), [2] index, [3] middle, [4] ring, [5] pinky
"""

from __future__ import annotations

import json
import threading
import time
import urllib.request
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from g1_edu_u8.revo2_hand.constants import stark1000_to_rad
from g1_edu_u8.revo2_hand.sim_backend import SimRevo2Backend

FINGER_NAMES_5 = ["thumb", "index", "middle", "ring", "pinky"]

# Safe collision-free hand presets in Stark [0..1000] units
HAND_PRESETS_1000: Dict[str, List[int]] = {
    "rest":      [400, 400,  50,  50,  50,  50],
    "open":      [150, 200,   0,   0,   0,   0],
    "pre_grasp": [  0, 840,   0,   0,   0,   0],  # Max-aperture C-clamp: thumb opposed, all fingers wide open!
    "pinch":     [460, 650, 620,  40,  40,  40],
    "fist_4f":   [180, 220, 850, 850, 850, 850],
    "fist":      [500, 640, 850, 850, 850, 850],
}


class UnifiedHandClient:
    """Unified Revo2 hand & 10-finger tactile interface for Sim and Real."""

    def __init__(
        self,
        mode: str = "sim",
        sim_host: str = "127.0.0.1",
        sim_port: int = 5560,
        real_host: str = "192.168.123.164",
        real_port: int = 8765,
    ):
        self.mode = mode
        self._sim_host = sim_host
        self._sim_port = sim_port
        self._io_lock = threading.Lock()
        self.real_base_url = f"http://{real_host}:{real_port}"
        # Bypass any local HTTP_PROXY (e.g. 127.0.0.1:7897) for direct 192.168.123.x Ethernet
        self._direct_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self._sim: Optional[SimRevo2Backend] = None
        if self.mode == "sim":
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
        with self._direct_opener.open(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def get_state(self) -> Dict[str, Any]:
        """Return normalized hand state with left/right 6-DOF [0..1000] and 5-finger tactile arrays."""
        if self.mode == "sim":
            with self._io_lock:
                assert self._sim is not None
                try:
                    st = self._sim.get_state()
                except Exception:
                    self._reconnect_sim()
                    raise
            tf = st.get("touch_forces", {})
            left_touch = [float(tf.get(f"left_{f}_touch", 0.0)) for f in FINGER_NAMES_5]
            right_touch = [float(tf.get(f"right_{f}_touch", 0.0)) for f in FINGER_NAMES_5]
            return {
                "mode": "sim",
                "touch_unit": "N",
                "left_pos_1000": [int(x) for x in st["left_pos_1000"]],
                "right_pos_1000": [int(x) for x in st["right_pos_1000"]],
                "left_touch": [round(x, 3) for x in left_touch],
                "right_touch": [round(x, 3) for x in right_touch],
            }
        else:
            return self._http_json("/hand/state")

    def set_positions_1000(
        self,
        left_1000: Optional[Sequence[int]] = None,
        right_1000: Optional[Sequence[int]] = None,
        speed_1000: int = 350,
    ) -> Dict[str, Any]:
        l_arr = [int(np.clip(x, 0, 1000)) for x in left_1000] if left_1000 is not None else None
        r_arr = [int(np.clip(x, 0, 1000)) for x in right_1000] if right_1000 is not None else None
        if self.mode == "sim":
            l_rad = stark1000_to_rad(np.asarray(l_arr)) if l_arr is not None else None
            r_rad = stark1000_to_rad(np.asarray(r_arr)) if r_arr is not None else None
            with self._io_lock:
                assert self._sim is not None
                try:
                    self._sim.set_targets_rad(left_rad=l_rad, right_rad=r_rad)
                except Exception:
                    self._reconnect_sim()
                    raise
            return self.get_state()
        else:
            return self._http_json(
                "/hand/command",
                {"left_1000": l_arr, "right_1000": r_arr, "speed": int(speed_1000)},
            )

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
        assert side in ("left", "right"), "grasp_tactile requires side='left' or 'right'"
        st0 = self.get_state()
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
        """List available Orin 50 Hz tactile grasp primitives (real mode only)."""
        if self.mode != "real":
            raise RuntimeError("list_primitives() is only supported in real mode")
        return self._http_json("/hand/primitives")

    def set_primitive(
        self,
        side: str = "both",
        primitive: str = "open",
        progress: float = 0.0,
        use_force_hold: bool = True,
        idle_pose: str = "open",
        force_scale: float = 1.0,
    ) -> Dict[str, Any]:
        """Trigger/update an Orin 50 Hz staged tactile grasp primitive (real mode only)."""
        if self.mode != "real":
            raise RuntimeError("set_primitive() is only supported in real mode")
        return self._http_json(
            "/hand/primitive",
            {
                "side": side,
                "primitive": primitive,
                "progress": float(progress),
                "use_force_hold": bool(use_force_hold),
                "idle_pose": idle_pose,
                "force_scale": float(force_scale),
            },
        )

    def set_primitives_batch(
        self,
        left: Optional[Dict[str, Any]] = None,
        right: Optional[Dict[str, Any]] = None,
        use_force_hold: bool = True,
        idle_pose: str = "open",
        force_scale: float = 1.0,
    ) -> Dict[str, Any]:
        """Update left & right Orin tactile grasp primitives in a single HTTP request (real mode only)."""
        if self.mode != "real":
            raise RuntimeError("set_primitives_batch() is only supported in real mode")
        payload: Dict[str, Any] = {
            "use_force_hold": bool(use_force_hold),
            "idle_pose": idle_pose,
            "force_scale": float(force_scale),
        }
        if left is not None:
            payload["left"] = left
        if right is not None:
            payload["right"] = right
        return self._http_json("/hand/primitive", payload)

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
                assert self._sim is not None
                try:
                    self._sim._request({"cmd": "set_elastic_band", "enable": bool(enable)})
                except Exception:
                    self._reconnect_sim()
                    raise

    def close(self) -> None:
        with self._io_lock:
            if self._sim is not None:
                self._sim.close()

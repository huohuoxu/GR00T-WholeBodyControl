"""Unified Sim-to-Real Revo2HandController facade."""

import time
from typing import Any, Dict, Literal, Optional
import numpy as np

from g1_edu_u8.revo2_hand.constants import (
    FINGER_NAMES,
    PRESET_POSES_RAD,
    UPPER_LIMITS_RAD,
    rad_to_stark1000,
    stark1000_to_rad,
)

# Pre-stage pose before closing thumb into fist to prevent thumb-index collision
_FIST_4F_RAD = np.array([0.19, 0.34, 1.20, 1.20, 1.20, 1.20], dtype=np.float64)


class _OrinHttpBackendAdapter:
    """Adapts UnifiedHandClient(mode='real') to Revo2HandController's backend interface."""

    def __init__(self, real_host: str = "192.168.123.164", real_port: int = 8765, default_speed: int = 450):
        from g1_edu_u8.revo2_hand.unified_client import UnifiedHandClient

        self._client = UnifiedHandClient(mode="real", real_host=real_host, real_port=real_port)
        self._default_speed = default_speed

    def _normalize_state(self, raw: Dict[str, Any]) -> Dict[str, Any]:
        l1000 = np.asarray(raw.get("left_pos_1000", [0] * 6), dtype=np.int32)
        r1000 = np.asarray(raw.get("right_pos_1000", [0] * 6), dtype=np.int32)
        lq = stark1000_to_rad(l1000)
        rq = stark1000_to_rad(r1000)
        lt_arr = raw.get("left_touch", [0.0] * 5)
        rt_arr = raw.get("right_touch", [0.0] * 5)
        touch_forces: Dict[str, float] = {}
        for idx, fname in enumerate(FINGER_NAMES):
            touch_forces[f"left_{fname}_touch"] = float(lt_arr[idx]) if idx < len(lt_arr) else 0.0
            touch_forces[f"right_{fname}_touch"] = float(rt_arr[idx]) if idx < len(rt_arr) else 0.0
        return {
            "backend": "orin",
            "timestamp": float(raw.get("timestamp", time.time())),
            "left_q_rad": lq,
            "right_q_rad": rq,
            "left_target_rad": lq,
            "right_target_rad": rq,
            "left_pos_1000": l1000,
            "right_pos_1000": r1000,
            "left_q_all": {},
            "right_q_all": {},
            "touch_forces": touch_forces,
            "touch_unit": str(raw.get("touch_unit", "mN")),
        }

    def get_state(self) -> Dict[str, Any]:
        return self._normalize_state(self._client.get_state())

    def set_targets_rad(
        self,
        left_rad: Optional[np.ndarray] = None,
        right_rad: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        l1000 = rad_to_stark1000(left_rad).tolist() if left_rad is not None else None
        r1000 = rad_to_stark1000(right_rad).tolist() if right_rad is not None else None
        if l1000 is not None:
            l1000[0] = min(l1000[0], 500)
        if r1000 is not None:
            r1000[0] = min(r1000[0], 500)
        resp = self._client.set_positions_1000(
            left_1000=l1000,
            right_1000=r1000,
            speed_1000=self._default_speed,
        )
        if "left_pos_1000" in resp:
            return self._normalize_state(resp)
        return self.get_state()

    def close(self):
        self._client.close()


class Revo2HandController:
    """Unified controller for BrainCo Revo2 Tactile 5-finger hands in MuJoCo (`sim`), Orin HTTP (`orin`), or ROS2 (`real`)."""

    def __init__(self, backend: Literal["sim", "orin", "real"] = "sim", **kwargs):
        self.backend_name = backend
        if backend == "sim":
            from g1_edu_u8.revo2_hand.sim_backend import SimRevo2Backend

            self._backend = SimRevo2Backend(
                host=kwargs.get("host", "127.0.0.1"),
                port=int(kwargs.get("port", 5560)),
                timeout_ms=int(kwargs.get("timeout_ms", 1500)),
            )
        elif backend == "orin":
            self._backend = _OrinHttpBackendAdapter(
                real_host=kwargs.get("orin_host", "192.168.123.164"),
                real_port=int(kwargs.get("orin_port", 8765)),
                default_speed=int(kwargs.get("default_speed", 450)),
            )
        elif backend == "real":
            from g1_edu_u8.revo2_hand.real_backend import RealRevo2Backend

            self._backend = RealRevo2Backend(
                left_ns=kwargs.get("left_ns", "/left_hand"),
                right_ns=kwargs.get("right_ns", "/right_hand"),
                default_speed=int(kwargs.get("default_speed", 990)),
            )
        else:
            raise ValueError(f"Unsupported backend '{backend}'. Choose 'sim', 'orin', or 'real'.")

    def get_state(self) -> Dict[str, Any]:
        return self._backend.get_state()

    def set_targets_rad(
        self,
        left_rad: Optional[np.ndarray] = None,
        right_rad: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        return self._backend.set_targets_rad(left_rad=left_rad, right_rad=right_rad)

    def set_targets_1000(
        self,
        left_1000: Optional[np.ndarray] = None,
        right_1000: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        l_rad = stark1000_to_rad(left_1000) if left_1000 is not None else None
        r_rad = stark1000_to_rad(right_1000) if right_1000 is not None else None
        return self._backend.set_targets_rad(left_rad=l_rad, right_rad=r_rad)

    def smooth_move_rad(
        self,
        left_goal: Optional[np.ndarray],
        right_goal: Optional[np.ndarray],
        duration: float = 0.7,
        rate_hz: float = 50.0,
    ) -> Dict[str, Any]:
        state = self.get_state()
        l_start = np.asarray(state["left_q_rad"], dtype=np.float64)
        r_start = np.asarray(state["right_q_rad"], dtype=np.float64)
        l_end = l_start if left_goal is None else np.clip(left_goal, 0.0, UPPER_LIMITS_RAD)
        r_end = r_start if right_goal is None else np.clip(right_goal, 0.0, UPPER_LIMITS_RAD)

        steps = max(int(duration * rate_hz), 1)
        dt = duration / steps
        for k in range(1, steps + 1):
            alpha = 0.5 * (1.0 - np.cos(np.pi * k / steps))
            l_cmd = l_start + alpha * (l_end - l_start) if left_goal is not None else None
            r_cmd = r_start + alpha * (r_end - r_start) if right_goal is not None else None
            state = self.set_targets_rad(l_cmd, r_cmd)
            time.sleep(dt)
        return state

    def set_pose(
        self,
        pose_name: str,
        side: Literal["both", "left", "right"] = "both",
        duration: float = 0.7,
    ) -> Dict[str, Any]:
        if pose_name not in PRESET_POSES_RAD:
            raise ValueError(f"Unknown pose '{pose_name}'. Available: {list(PRESET_POSES_RAD)}")
        if pose_name == "fist":
            l_stage1 = _FIST_4F_RAD if side in ("both", "left") else None
            r_stage1 = _FIST_4F_RAD if side in ("both", "right") else None
            self.smooth_move_rad(l_stage1, r_stage1, duration=duration * 0.55)
            duration = duration * 0.45
        target = PRESET_POSES_RAD[pose_name]
        l_goal = target if side in ("both", "left") else None
        r_goal = target if side in ("both", "right") else None
        return self.smooth_move_rad(l_goal, r_goal, duration=duration)

    def close(self):
        self._backend.close()

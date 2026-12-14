"""Unified Sim-to-Real Revo2HandController facade."""

import time
from typing import Any, Dict, Literal, Optional
import numpy as np

from g1_edu_u8.revo2_hand.constants import (
    PRESET_POSES_RAD,
    UPPER_LIMITS_RAD,
    stark1000_to_rad,
)


class Revo2HandController:
    """Unified controller for BrainCo Revo2 Tactile 5-finger hands in MuJoCo (`sim`) or ROS2 (`real`)."""

    def __init__(self, backend: Literal["sim", "real"] = "sim", **kwargs):
        self.backend_name = backend
        if backend == "sim":
            from g1_edu_u8.revo2_hand.sim_backend import SimRevo2Backend

            self._backend = SimRevo2Backend(
                host=kwargs.get("host", "127.0.0.1"),
                port=int(kwargs.get("port", 5560)),
                timeout_ms=int(kwargs.get("timeout_ms", 1500)),
            )
        elif backend == "real":
            from g1_edu_u8.revo2_hand.real_backend import RealRevo2Backend

            self._backend = RealRevo2Backend(
                left_ns=kwargs.get("left_ns", "/left_hand"),
                right_ns=kwargs.get("right_ns", "/right_hand"),
                default_speed=int(kwargs.get("default_speed", 990)),
            )
        else:
            raise ValueError(f"Unsupported backend '{backend}'. Choose 'sim' or 'real'.")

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
        target = PRESET_POSES_RAD[pose_name]
        l_goal = target if side in ("both", "left") else None
        r_goal = target if side in ("both", "right") else None
        return self.smooth_move_rad(l_goal, r_goal, duration=duration)

    def close(self):
        self._backend.close()

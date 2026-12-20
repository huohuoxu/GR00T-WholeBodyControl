"""RUA hand API backed by the shared Revo2 sim/Orin client."""

from g1_edu_u8.revo2_hand.unified_client import (
    FINGER_NAMES_5,
    HAND_PRESETS_1000,
    UnifiedHandClient as Revo2Client,
    primitive_snapshot,
)

__all__ = ["FINGER_NAMES_5", "HAND_PRESETS_1000", "UnifiedHandClient", "primitive_snapshot"]


class UnifiedHandClient(Revo2Client):
    """Expose the RUA argument order while preserving the SDK's positional API."""

    def set_primitive(
        self, side: str, primitive: str, progress: float = 1.0, use_force_hold: bool = True,
        force_scale: float = 1.0, idle_pose: str = "open",
    ) -> dict:
        return super().set_primitive(
            side, primitive, progress, use_force_hold, idle_pose=idle_pose, force_scale=force_scale,
        )

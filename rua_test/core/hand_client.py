"""RUA hand API backed by the shared Revo2 sim/Orin client."""

from contextvars import ContextVar

from g1_edu_u8.revo2_hand.unified_client import (
    FINGER_NAMES_5,
    HAND_PRESETS_1000,
    UnifiedHandClient as Revo2Client,
    primitive_snapshot,
)

__all__ = ["FINGER_NAMES_5", "HAND_PRESETS_1000", "UnifiedHandClient", "primitive_snapshot"]


# Only foreground RPCs carry a cancellation token. Polling and the existing
# force-hold controller must keep running while the arm is frozen.
_motion_cancel = ContextVar("hand_motion_cancel", default=None)


def run_hand_call(cancel, method, *args, **kwargs):
    token = _motion_cancel.set(cancel)
    try:
        _check_motion()
        return method(*args, **kwargs)
    finally:
        _motion_cancel.reset(token)


def _check_motion():
    event = _motion_cancel.get()
    if event is not None and event.is_set():
        raise InterruptedError("Hand motion cancelled")


class UnifiedHandClient(Revo2Client):
    """Expose the RUA argument order while preserving the SDK's positional API."""

    def _sim_request(self, **payload):
        _check_motion()
        result = super()._sim_request(**payload)
        # In particular, do not arm a primitive after a blocked state read.
        _check_motion()
        return result

    def _http_json(self, *args, **kwargs):
        _check_motion()
        result = super()._http_json(*args, **kwargs)
        _check_motion()
        return result

    def _sim_state(self, raw):
        state = super()._sim_state(raw)
        if "external_touch_forces_N" in raw:
            state["external_touch_forces_N"] = raw["external_touch_forces_N"]
        return state

    def set_primitive(
        self, side: str, primitive: str, progress: float = 1.0, use_force_hold: bool = True,
        force_scale: float = 1.0, idle_pose: str = "open",
    ) -> dict:
        return super().set_primitive(
            side, primitive, progress, use_force_hold, idle_pose=idle_pose, force_scale=force_scale,
        )

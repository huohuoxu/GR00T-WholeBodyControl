"""Revo2 contact verification and explicit, staged release and retreat."""
import math
import time

import numpy as np

from g1_edu_u8.revo2_hand.primitives import PRIMITIVE_SPECS, resolve_primitive_name
from rua_test.core.hand_client import FINGER_NAMES_5
from rua_test.core.kinematics_ik import clamp_palm, palm_bounds


def _opposed(name, contacts):
    if name == "hook_carry":
        return sum(contacts[1:]) >= 2
    if name == "lateral_key":
        return contacts[0] and contacts[1]
    return contacts[0] and any(contacts[1:])


def _grasped(sample):
    return (sample["holding"] and sample["not_empty_air"]
            and _opposed(sample["primitive"], sample["contacts"]))


def _verdict(side, first, sample, sustained, lost, any_touch, count, lift=None, stable=True):
    opposed = _opposed(first["primitive"], sustained)
    not_empty = sample["not_empty_air"] and (
        sample["below_endstop"] or any(sustained))
    if lost or (_grasped(first) and not opposed):
        verdict, hint = "SLIPPED", "SWITCH_PRIMITIVE"
    elif not any_touch or not not_empty:
        verdict, hint = "EMPTY_GRASP", "RETRY_NUDGE_CLOSER"
    elif not (stable and _grasped(first) and opposed and sample["holding"]):
        verdict, hint = "PARTIAL_CONTACT", "RETRY_WRIST_ALIGN"
    else:
        verdict, hint = "GRASPED", "NONE"
    nudge = None
    if verdict == "PARTIAL_CONTACT":
        nudge = [.01, -.01 if side == "left" else .01, -.005 if sample["contacts"][0] else .005]
    return dict(sample, ok=verdict == "GRASPED", verdict=verdict, recovery_hint=hint,
                suggested_nudge_m=nudge, opposed_contact=opposed, not_empty_air=not_empty,
                not_slipped=_grasped(first) and not lost and opposed, samples=count, test_lift=lift,
                error=None if verdict == "GRASPED" else verdict)


class TactileVerify:
    def _contact_sample(self, side, primitive):
        self._state()
        state = self._hand_call(self.hands.get_state)
        status = state["primitive_status"][side]
        active = resolve_primitive_name(status["primitive"])
        name = resolve_primitive_name(primitive) if primitive else active
        threshold = PRIMITIVE_SPECS[name]["contact_thresh"]
        touch = state.get(side + "_touch_net", status.get("net_normal", []))
        pos = state.get(side + "_pos_1000", [])
        external = state.get("external_touch_forces_N")
        if isinstance(external, dict):
            external = external.get(side, [external.get(f"{side}_{f}_touch", 0.) for f in FINGER_NAMES_5])
        if external is not None:
            scale = self.cfg["sim_tactile_primitives"]["sim_force_to_norm"]
            forces = [x * scale for x in external]
        else:
            # The sim client already normalizes external-only forces into touch_net.
            forces = touch
        if len(forces) != 5 or not np.isfinite(forces).all() or (len(pos) and len(pos) != 6):
            raise ValueError("Invalid Revo2 telemetry")
        contacts = [bool(x >= threshold) for x in forces]
        below = len(pos) == 6 and bool(max(pos[2:6]) < self.cfg["grasp_verify"]["empty_air_limit"])
        # Older primitive snapshots supply net_normal only.
        not_empty = below or (any(contacts) and (external is not None or len(pos) == 0))
        holding = active == name and name != "open" and status["stage"] == "FORCE_HOLD"
        return dict(status=status, primitive=name, stage=status["stage"], touch_net=list(touch),
                    pos_1000=list(pos), external_touch_forces_N=external,
                    slip_events=status.get("slip_events", 0),
                    stiffness_class=status.get("stiffness_class", "unknown"),
                    contacts=contacts, holding=holding, not_empty_air=not_empty, below_endstop=below)

    def verify_grasp(self, side, primitive=None, test_lift_m=.05, hold_check_s=.35, *, _baseline=None):
        palm_bounds(side, self.safety)
        if (not math.isfinite(test_lift_m) or test_lift_m < 0
                or not math.isfinite(hold_check_s) or hold_check_s < 0):
            raise ValueError("Invalid lift distance or hold time")
        cfg = self.cfg["grasp_verify"]
        first = _baseline or self._contact_sample(side, primitive)
        name = first["primitive"]
        sustained = first["contacts"].copy()
        started = _grasped(first)
        lift = None
        if test_lift_m > 0 and started:
            lift = self._along(side, [0, 0, 1], test_lift_m, 1.2)
            if not lift["ok"] or lift["distance_m"] <= 0:
                return dict(ok=False, error=lift.get("error") or "No test lift clearance", lift=lift)
        sample = first
        lost = False
        any_touch = any(sustained)
        if lift or _baseline:
            sample = self._contact_sample(side, name)
        deadline = time.monotonic() + hold_check_s
        count = 0
        while True:
            count += 1
            contacts = sample["contacts"]
            any_touch |= any(contacts)
            sustained = [a and b for a, b in zip(sustained, contacts)]
            if started and (not _grasped(sample)
                            or sample["slip_events"] > first["slip_events"]):
                lost = True
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            self._wait(min(cfg["sample_s"], remaining))
            sample = self._contact_sample(side, name)
        return _verdict(side, first, sample, sustained, lost, any_touch, count, lift)

    def safe_recover(self, side, retract_z_m=.10, retract_x_m=-.06, go_home=False):
        if (not np.isfinite([retract_z_m, retract_x_m]).all()
                or retract_z_m < 0 or retract_x_m > 0):
            raise ValueError("Recovery must retract upward and backward")
        start, _ = self._palm(side)
        commanded, rot = self._commanded_palm(side)
        # The planner starts from the previous setpoint, which can differ
        # from the measured palm. Preserve XY until clear of the table.
        up = clamp_palm(side, commanded + [0, 0, retract_z_m], self.safety)
        back = clamp_palm(side, up + [retract_x_m, 0, 0], self.safety)
        if not np.array_equal(start, clamp_palm(side, start, self.safety)):
            raise ValueError("Recovery starts outside workspace")

        def move(goal):
            return self.move_arm(side, xyz=goal, palm_mode="custom_rot", target_rot=rot,
                                 linear=True, allow_waist=True, min_z_pelvis=float(commanded[2]) - .0001)

        stages = [("open", lambda: self._open_hand(side))]
        if up[2] > commanded[2]:
            stages.append(("raise", lambda: move(up)))
        if back[0] < up[0]:
            stages.append(("retract", lambda: move(back)))
        if go_home:
            stages.append(("home", self.home_arms))
        return self._sequence(stages)

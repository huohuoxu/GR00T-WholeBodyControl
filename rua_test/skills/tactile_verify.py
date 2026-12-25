"""Revo2 contact verification and explicit, staged release and retreat."""
from contextlib import nullcontext
import math
import time

import numpy as np

from g1_edu_u8.revo2_hand.primitives import PRIMITIVE_SPECS, resolve_primitive_name
from rua_test.core.hand_client import FINGER_NAMES_5
from rua_test.core.kinematics_ik import clamp_palm, palm_bounds

_IDLE = dict(grasp_phase="IDLE", holding_confidence="NONE", support_confirmed=True, object_info=None)
_LIFTED = ("TRIAL_LIFT", "LIFTED_HOLDING", "LIFTED_UNCERTAIN")
_STALE = "Stale recovery action_id/epoch"


def _sides(side):
    if side not in ("left", "right", "both"):
        raise ValueError("Expected left, right or both")
    return ("left", "right") if side == "both" else (side,)


def _fresh(previous, sample):
    """Require every available source clock to advance, never a poll counter."""
    if previous is None:
        return True
    for key in ("sample_seq", "sim_time"):
        before, current = previous.get(key), sample.get(key)
        if before is not None and (current is None or not current > before):
            return False
    return True


def _episode_changed(previous, sample):
    return previous is not None and previous.get("episode_id") != sample.get("episode_id")


def _evidence(sample):
    # Keep raw contacts intact. Only the thumb may substitute a blocked
    # proximal link, including when the load shifts between thumb links.
    contacts = sample["contacts"].copy()
    if sample["primitive"] not in ("lateral_key", "hook_carry"):
        contacts[0] |= 0 in sample.get("blocked_channels", ())
    return contacts


def _opposed(name, contacts, blocked=None):
    if name == "hook_carry":
        return sum(contacts[1:]) >= 2
    if name == "lateral_key":
        return contacts[0] and contacts[1]
    thumb = contacts[0] or (blocked is not None and 0 in blocked)
    return thumb and any(contacts[1:3] if name == "precision_tripod" else contacts[1:])


def _grasped(sample):
    return (sample["holding"] and sample["not_empty_air"]
            and _opposed(sample["primitive"], sample["contacts"], sample.get("blocked_channels")))


def _seating_ok(sample, obj_diameter_m=None):
    """Check the depth of a large side grasp when finger positions are available."""
    pos = sample.get("pos_1000")
    if obj_diameter_m is None or obj_diameter_m < .045 or pos is None or len(pos) != 6:
        return True
    name = resolve_primitive_name(sample["primitive"])
    if name not in ("cylinder_power", "soft_adaptive"):
        return True
    contacts = sample["contacts"]
    # Touch has one thumb channel, position has two. Only a contacted
    # index, middle or ring finger can establish seating depth.
    return (_opposed(name, contacts, sample.get("blocked_channels"))
            and any(contacts[i] and pos[i + 1] <= 560 for i in (1, 2, 3)))


def _verdict(side, first, sample, sustained, lost, any_touch, count, lift=None, stable=True,
             obj_diameter_m=None):
    opposed = _opposed(first["primitive"], sustained)
    not_empty = sample["not_empty_air"] and (
        sample["below_endstop"] or any(sustained))
    if lost or (_grasped(first) and not opposed):
        verdict, hint = "SLIPPED", "SWITCH_PRIMITIVE"
    elif any_touch and not _seating_ok(dict(sample, contacts=sustained), obj_diameter_m):
        verdict, hint = "PARTIAL_CONTACT", "RETRY_NUDGE_CLOSER"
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
    def _arm_lock(self):
        return getattr(self, "_lock", None) or nullcontext()

    def _ensure_arm_state(self):
        # Some skill-only callers construct the daemon without its I/O threads.
        if hasattr(self, "_arm_state") and hasattr(self, "_next_action_id"):
            return
        with self._arm_lock():
            if not hasattr(self, "_arm_state"):
                self._arm_state = {s: dict(action_id=0, epoch=0, **_IDLE) for s in ("left", "right")}
            if not hasattr(self, "_next_action_id"):
                self._next_action_id = 0

    def _get_arm_state(self, side):
        self._ensure_arm_state()
        with self._arm_lock():
            if side not in ("left", "right"):
                raise ValueError("Expected left or right")
            return self._arm_state[side].copy()

    def _set_arm_state(self, side, **updates):
        self._ensure_arm_state()
        with self._arm_lock():
            self._arm_state[side].update(updates)
            return self._arm_state[side].copy()

    def _record_hand_change(self, side, *, released=False):
        # A subsequent hand command invalidates a pending recovery, even on support.
        self._ensure_arm_state()
        with self._arm_lock():
            for s in _sides(side):
                st = self._arm_state[s]
                st["epoch"] += 1
                if released:
                    st.update(_IDLE)

    def _check_release_allowed(self, side, allow_force=False, expected_action_id=None, expected_epoch=None):
        for s in _sides(side):
            st = self._get_arm_state(s)
            if ((expected_action_id is not None and st["action_id"] != expected_action_id)
                    or (expected_epoch is not None and st["epoch"] != expected_epoch)):
                return False, _STALE
            if not allow_force and st["grasp_phase"] in _LIFTED and not st["support_confirmed"]:
                return False, "Release blocked: object lifted or holding uncertain; lower to support or pass force_open=True"
        return True, None

    def _begin_lift(self, side):
        self._set_arm_state(side, grasp_phase="TRIAL_LIFT", holding_confidence="UNCERTAIN",
                            support_confirmed=False)

    def _finish_lift(self, side, confirmed):
        self._set_arm_state(side, grasp_phase="LIFTED_HOLDING" if confirmed else "LIFTED_UNCERTAIN",
                            holding_confidence="CONFIRMED" if confirmed else "UNCERTAIN",
                            support_confirmed=False)

    def _contact_sample(self, side, primitive):
        self._state()
        epoch = getattr(self, "_hand_cache_epoch", 0)
        call = getattr(self, "_hand_call", None)
        state = call(self.hands.get_state) if call else self.hands.get_state()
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
        limit = self.cfg["grasp_verify"]["empty_air_limit"]
        states = state.get(side + "_states", [])
        blocked = [ch for ch in (0, 2, 3, 4, 5)
                   if len(pos) == 6 and ch < len(states) and states[ch] == "Stall"
                   and pos[ch] < (470 if ch == 0 else limit)]
        below = len(pos) == 6 and bool(max(pos[2:6]) < limit)
        # Older primitive snapshots supply net_normal only.
        not_empty = below or (any(contacts) and (external is not None or len(pos) == 0))
        holding = active == name and name != "open" and status["stage"] == "FORCE_HOLD"
        # Only publish valid telemetry from the same cache epoch as the request.
        with getattr(self, "_hand_lock", None) or nullcontext():
            if epoch == getattr(self, "_hand_cache_epoch", 0):
                self._cached_hand_state = state
                self._hand_cache_ts = time.monotonic()
        return dict(mode=state.get("mode"), sample_seq=state.get("sample_seq"),
                    sim_time=state.get("sim_time"), episode_id=state.get("episode_id"),
                    blocked_channels=blocked, status=status, primitive=name, stage=status["stage"], touch_net=list(touch),
                    pos_1000=list(pos), external_touch_forces_N=external,
                    slip_events=status.get("slip_events", 0),
                    stiffness_class=status.get("stiffness_class", "unknown"),
                    contacts=contacts, holding=holding, not_empty_air=not_empty, below_endstop=below)

    def verify_grasp(self, side, primitive=None, test_lift_m=.05, hold_check_s=.35, *,
                     obj_diameter_m=None, _baseline=None):
        palm_bounds(side, self.safety)
        if (not math.isfinite(test_lift_m) or test_lift_m < 0
                or not math.isfinite(hold_check_s) or hold_check_s < 0):
            raise ValueError("Invalid lift distance or hold time")
        first = _baseline or self._contact_sample(side, primitive)
        # A standalone verification can itself lift the object. Protect it even
        # if the motion or a subsequent telemetry read raises.
        if test_lift_m > 0 and _grasped(first):
            if not _seating_ok(first, obj_diameter_m):
                return _verdict(side, first, first, _evidence(first), False, True, 1,
                                obj_diameter_m=obj_diameter_m)
            self._record_hand_change(side)
            self._begin_lift(side)
            confirmed = False
            try:
                lift = self._along(side, [0, 0, 1], test_lift_m, 1.2)
                if not lift["ok"] or lift["distance_m"] <= 0:
                    return dict(ok=False, error=lift.get("error") or "No test lift clearance", lift=lift)
                result = self._verify_contacts(side, first, hold_check_s, True, lift, obj_diameter_m)
                confirmed = result["ok"]
                return result
            finally:
                self._finish_lift(side, confirmed)
        return self._verify_contacts(side, first, hold_check_s, _baseline is not None,
                                     obj_diameter_m=obj_diameter_m)

    def _verify_contacts(self, side, first, hold_check_s, resample, lift=None, obj_diameter_m=None):
        cfg = self.cfg["grasp_verify"]
        name = first["primitive"]
        # When verifying after a lift/rotation, evaluate sustained contacts across the
        # post-lift hold window rather than ANDing with the pre-lift finger pattern.
        sustained = None if resample else _evidence(first)
        started = _grasped(first)
        last = first
        lost = False
        any_touch = any(first["contacts"])
        deadline = time.monotonic() + hold_check_s
        count = 0 if resample else 1
        slip_ref = first["slip_events"]
        # A pre-lift baseline is not a post-lift observation.
        while True:
            remaining = deadline - time.monotonic()
            if resample:
                resample = False
            elif remaining <= 0:
                break
            else:
                interval = min(cfg["sample_s"], remaining)
                if last.get("mode") == "real":
                    interval = max(.05, interval)
                self._wait(interval)
            sample = self._contact_sample(side, name)
            if _episode_changed(last, sample):
                return dict(ok=False, error="Episode reset during grasp verification", samples=count)
            if not _fresh(last, sample):
                continue
            last = sample
            count += 1
            any_touch |= any(sample["contacts"])
            ev = _evidence(sample)
            if sustained is None:
                sustained = ev
                # On soft_adaptive, the onboard slip reflex may boost hold current during
                # lift/rotation and arrest micro-slip before the static hold check begins.
                if (name == "soft_adaptive" and started and _grasped(sample)
                        and sample["slip_events"] <= first["slip_events"] + 2):
                    slip_ref = sample["slip_events"]
            else:
                sustained = [a and b for a, b in zip(sustained, ev)]
            if started and (not _grasped(sample)
                            or sample["slip_events"] > slip_ref):
                lost = True
        if sustained is None:
            sustained = _evidence(first)
        clocked = last.get("sample_seq") is not None or last.get("sim_time") is not None
        return _verdict(side, first, last, sustained, lost, any_touch, count, lift,
                        stable=count >= (3 if clocked else 1), obj_diameter_m=obj_diameter_m)

    def safe_recover(self, side, retract_z_m=.10, retract_x_m=-.06, go_home=False,
                     action_id=None, epoch=None, allow_open=None, force_open=False):
        explicit_open = bool(force_open) or allow_open is True
        allowed, reason = self._check_release_allowed(side, explicit_open, action_id, epoch)
        if not allowed:
            phase = self._get_arm_state(side)["grasp_phase"]
            if reason == _STALE:
                return dict(ok=False, error=reason, grasp_phase=phase)
            return dict(ok=False, release_blocked=True, grasp_phase=phase,
                        error="Holding uncertain while lifted; manual lower or force_open required")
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

        stages = [("open", lambda: self._release_hand(side, allow_force=explicit_open))]
        if up[2] > commanded[2]:
            stages.append(("raise", lambda: move(up)))
        if back[0] < up[0]:
            stages.append(("retract", lambda: move(back)))
        if go_home:
            stages.append(("home", self.home_arms))
        return self._sequence(stages)

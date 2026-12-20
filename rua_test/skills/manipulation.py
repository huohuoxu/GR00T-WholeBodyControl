"""Revo2 manipulation in the gravity-leveled pelvis frame. Distances are meters."""
from __future__ import annotations

import math
import time
from contextlib import nullcontext

import numpy as np
import yaml

from g1_edu_u8.revo2_hand.primitives import PRIMITIVE_SPECS, resolve_primitive_name
from rua_test.core.kinematics_ik import REPO_ROOT, approach_rotation, clamp_palm, palm_bounds, rpy_to_rotmat
from rua_test.core.sonic_zmq_bridge import wrap_angle

from .perception_3d import _recommend
from .visual_servo import VisualServo
from .tactile_verify import TactileVerify, _episode_changed, _evidence, _fresh, _grasped, _opposed, _verdict

COMMANDS = ("walk_to_reach", "nudge_hand", "pick_object", "place_on", "pull_along", "push_along",
            "wrist_align", "verify_grasp", "safe_recover")


def _xyz(value):
    p = np.asarray(value, float).reshape(3)
    if not np.isfinite(p).all():
        raise ValueError("Expected three finite coordinates")
    return p


def compute_pregrasp_pose(side, obj_3d, primitive="auto", cfg=None, *, lift_m=.14, table_z=None):
    """Object3D is the object_3d mapping returned by locate_3d, or a raw center."""
    cfg = cfg or yaml.safe_load((REPO_ROOT / "rua_test/config.yaml").read_text())
    obj = obj_3d if isinstance(obj_3d, dict) else {}
    if obj.get("frame", "pelvis_level") != "pelvis_level":
        raise ValueError("Expected pelvis_level coordinates")
    center = _xyz(obj.get("center_xyz_m", obj_3d))
    extent = obj.get("extent_xyz_m")
    if extent is not None:
        extent = _xyz(extent)
        if np.any(extent <= 0):
            raise ValueError("Expected positive object dimensions")
    if primitive == "auto":
        primitive = obj.get("recommended_primitive") or (_recommend(extent)[0] if extent is not None else "p6")
    name = resolve_primitive_name(primitive)
    if name == "open" or not math.isfinite(lift_m) or lift_m <= 0:
        raise ValueError("Expected a grasp primitive and positive lift_m")
    sign = 1 if side == "left" else -1
    grasp = center.copy()
    # Offsets are measured from the object to the palm pocket. The pre-offset
    # starts at that pocket. Keep the same opposition as the shared controller.
    rot = None
    shape = "box"
    close = PRIMITIVE_SPECS[name]["enclose_pos"]
    if name in ("spherical_apple", "precision_tripod"):
        apple = name == "spherical_apple"
        mode, offset, clearance = "top_angled", [-.015, 0, .10], .059
        rot = rpy_to_rotmat(*np.deg2rad([sign * 90, 30, -sign * 20 if apple else 0]))
        if apple:
            shape = "sphere"
            grasp += [-.006, sign * .009, .027]
            close = [200, 880, 350, 340, 250, 140]
        else:
            grasp += [-.009, sign * .012, .042]
            close = [300, 840, 380, 380, 180, 180]
    elif name == "hook_carry":
        mode, offset, clearance = "front_hook", [-.09, 0, .045], .055
        grasp += [-.052, 0, .032]
    else:
        mode, offset, clearance = "side_envelope", [-.065, sign * .07, 0], .05
        if name == "lateral_key":
            grasp += [-.008, sign * .008, 0]
        else:
            shape = "cylinder"
            # Interpolate the two measured side pockets (28 and 31 mm radius).
            radius = max(extent[:2]) / 2 if extent is not None else (.031 if name == "soft_adaptive" else .028)
            u = float(np.clip((radius - .028) / .003, 0, 1))
            grasp += [-.016 - .004 * u, sign * (.026 + .001 * u), .003 * u]
            close = [320, 860, 480, 480, 480, 480]
    geom = None
    if extent is not None:
        half = extent / 2
        size = {"box": half.tolist(), "sphere": [float(max(half))],
                "cylinder": [float(max(half[:2])), float(half[2])]}[shape]
        geom = dict(type=shape, center_xyz_m=center.tolist(), size=size)
    if table_z is None:
        table_z = obj.get("table_z_m")
    floor = None if table_z is None else float(table_z) + clearance
    safety = cfg["safety"]
    grasp = clamp_palm(side, grasp, safety, floor)
    pre = clamp_palm(side, grasp + offset, safety, floor)
    lift = clamp_palm(side, grasp + [0, 0, lift_m], safety, floor)
    rot = approach_rotation(side, mode, rot=rot)
    # MJCF wrist -> base_link mounting quaternions (0.5, -sign*0.5, 0.5, -sign*0.5).
    mount = np.array([[0, 0, 1], [-sign, 0, 0], [0, -sign, 0]])
    relative = (rot @ mount).T @ (center - grasp)
    preshape = list(PRIMITIVE_SPECS[name]["preshape_pos"])
    idle = "open" if name in ("hook_carry", "lateral_key") else "pregrasp"
    return dict(pre_grasp_xyz=pre.tolist(), grasp_xyz=grasp.tolist(), lift_xyz=lift.tolist(),
                palm_mode=mode, resolved_primitive=name, min_z_pelvis=floor, target_rot=rot.tolist(),
                pre_offset_m=(pre - grasp).tolist(), desired_obj_in_palm_m=relative.tolist(),
                preshape_primitive=name, preshape_progress=.22, preshape_idle_pose=idle,
                preshape_pos_1000=preshape, expected_aux_1000=preshape[1],
                close_pos_1000=list(close), obj_geom=geom)


class ManipulationSkills(VisualServo, TactileVerify):
    """Atomic skills using the daemon's bounded arm planner, SONIC and hand clients."""

    def _wait(self, seconds=0.):
        if self._cancel.wait(seconds):
            raise InterruptedError("Motion cancelled")

    def _state(self):
        st = self.sonic.get_robot_state()
        if self._cancel.is_set() or not self.engaged or not st["connected"]:
            raise RuntimeError("Movement stopped or SONIC disconnected. Engage before manipulation.")
        return st

    def _palm(self, side):
        palm_bounds(side, self.safety)
        st = self._state()
        fk = self.kin.get_fk_summary(st["body_q"], st["base_quat"])
        return np.array(fk[side + "_palm_xyz"]), fk[side + "_wrist_rot"]

    def walk_to_reach(self, target_xyz_pelvis, preferred_arm="auto", max_steps=3):
        target = _xyz(target_xyz_pelvis).copy()
        side = ("left" if target[1] >= 0 else "right") if preferred_arm == "auto" else preferred_arm
        low, high = palm_bounds(side, self.safety)
        x_max = self.safety.get("comfortable_x_max_m", .46)
        inset = self.safety.get("comfortable_y_inset_m", .04)
        if not (math.isfinite(x_max) and x_max > low[0] and 0 <= inset < (high[1] - low[1]) / 2):
            raise ValueError("Invalid comfortable reach bounds")
        high[0] = min(high[0], x_max)
        low[1] += inset
        high[1] -= inset
        # Aim slightly off center so the chosen shoulder faces the object.
        aim = np.clip([.38, .16 if side == "left" else -.16], low[:2], high[:2])
        if not isinstance(max_steps, int) or max_steps < 0:
            raise ValueError("max_steps must be a non-negative integer")
        steps = []
        for _ in range(max_steps + 1):
            state = self._state()
            initial_yaw = state["yaw_rel_init_rad"]
            height_ok = bool(low[2] <= target[2] <= high[2])
            inside = bool((target >= low).all() and (target <= high).all())
            reachable = inside and any(
                self.kin.solve_arm_ik(side, target, state["body_q"], state["base_quat"],
                                      allow_waist=True, palm_mode=mode, cancel=self._cancel)["ok"]
                for mode in ("side_envelope", "top_angled")
            )
            if reachable or not height_ok or len(steps) == max_steps:
                break
            bearing = math.atan2(target[1], target[0])
            turn = wrap_angle(bearing - math.atan2(aim[1], aim[0]))
            if abs(turn) > math.radians(35):
                limit = min(self.safety["max_turn_step_deg"], 60.)
                deg = float(np.clip(math.degrees(turn), -limit, limit))
                result = self.turn(delta_deg=deg)
                steps.append(dict(turn_deg=deg))
            else:
                delta = target[:2] - aim
                dist = float(np.linalg.norm(delta))
                if dist < .01:
                    break
                speed = min(.35, self.safety["max_walk_speed_mps"], dist / .6)
                dur = min(3., self.safety["max_walk_duration_s"], dist / speed)
                velocity = delta * (speed / dist)
                cmd = dict(vx=float(velocity[0]), vy=float(velocity[1]), duration_s=dur)
                result = self.walk(**cmd)
                steps.append(cmd)
                # g1_debug has IMU heading but no absolute translation.
                target[:2] -= velocity * dur
            if not result.get("ok"):
                return dict(ok=False, error=result.get("error", "Locomotion failed"),
                            steps_taken=len(steps), steps=steps, already_reachable=False,
                            final_reachability=dict(reachable=False))
            yaw = self._state()["yaw_rel_init_rad"] - initial_yaw
            c, s = math.cos(yaw), math.sin(yaw)
            target[:2] = [[c, s], [-s, c]] @ target[:2]
        return dict(ok=reachable, already_reachable=reachable and not steps, steps_taken=len(steps),
                    steps=steps, final_reachability=dict(reachable=reachable, preferred_arm=side,
                    height_in_workspace=height_ok, target_xyz_pelvis=target.tolist(), estimated=bool(steps)),
                    error=None if reachable else "Target outside IK reach after bounded approach")

    def _commanded_palm(self, side):
        seed, quat = self._arm_seed()
        fk = self.kin.get_fk_summary(seed, quat)
        return np.array(fk[side + "_palm_xyz"]), fk[side + "_wrist_rot"]

    def nudge_hand(self, side, dx=0., dy=0., dz=0., duration_s=.8, *,
                   min_z_pelvis=None, relative_to_command=False):
        start, rot = self._commanded_palm(side) if relative_to_command else self._palm(side)
        delta = np.clip(_xyz([dx, dy, dz]), -.08, .08)
        goal = clamp_palm(side, start + delta, self.safety, min_z_pelvis)
        if np.max(np.abs(goal - start)) > .0800001:
            raise ValueError("Palm too far outside workspace for one nudge")
        if relative_to_command and np.any(abs(goal - start) > abs(delta) + 1e-7):
            raise ValueError("Command outside correction bounds")
        result = self.move_arm(side, xyz=goal, palm_mode="custom_rot", target_rot=rot,
                               duration_s=duration_s, linear=True, allow_waist=True,
                               min_z_pelvis=min_z_pelvis)
        return dict(result, command_delta_m=(goal - start).tolist())

    def _fk_trim(self, side, grasp, floor):
        measured, _ = self._palm(side)
        error = grasp - measured
        info = dict(error_m=error.tolist(), measured_xyz=measured.tolist())
        if np.linalg.norm(error) <= .012:
            return dict(info, ok=True, applied=False)
        # Integrate the residual into the setpoint. A measured-relative
        # nudge here would simply resend the original grasp command.
        start, rot = self._commanded_palm(side)
        low, high = palm_bounds(side, self.safety, floor)
        if (start < low).any() or (start > high).any() or (high - low <= .002).any():
            return dict(info, ok=True, applied=False, reason="No workspace for FK trim")
        goal = np.clip(start + np.clip(error, -.035, .035), low + .001, high - .001)
        delta = goal - start
        if np.dot(delta, error) <= 0:
            return dict(info, ok=True, applied=False, reason="FK trim blocked by workspace")
        # move_arm checks IK and clearance for the entire path before scheduling it.
        # Halve the feasible displacement after clipping, so the retry is distinct.
        for scale in (1., .5):
            move = self.move_arm(side, xyz=start + scale * delta, palm_mode="custom_rot",
                                 target_rot=rot, duration_s=.8, linear=True, allow_waist=True,
                                 min_z_pelvis=floor)
            if move["ok"] or move.get("error") != "Unreachable position or orientation":
                return dict(move, **info, applied=move["ok"], command_delta_m=(scale * delta).tolist())
        return dict(info, ok=True, applied=False, reason=move["error"])

    def _along(self, side, axis_xyz, distance_m, duration_s):
        start, rot = self._palm(side)
        axis = _xyz(axis_xyz)
        norm = float(np.linalg.norm(axis))
        if not math.isfinite(norm) or norm < 1e-8 or not math.isfinite(distance_m) or distance_m < 0:
            raise ValueError("Provide a nonzero direction and nonnegative distance")
        direction = axis / norm
        low, high = palm_bounds(side, self.safety)
        if (start < low).any() or (start > high).any():
            raise ValueError("Palm starts outside workspace")
        # Clip the ray length, preserving its direction even on a diagonal.
        distance = min(distance_m, .30)
        for i, d in enumerate(direction):
            if d:
                distance = min(distance, ((high if d > 0 else low)[i] - start[i]) / d)
        goal = start + distance * direction
        result = self.move_arm(side, xyz=goal, palm_mode="custom_rot", target_rot=rot,
                               duration_s=duration_s, linear=True, allow_waist=True)
        return dict(result, distance_m=float(distance))

    def pull_along(self, side, axis_xyz, distance_m, duration_s=1.5):
        return self._along(side, axis_xyz, distance_m, duration_s)

    def push_along(self, side, axis_xyz, distance_m, duration_s=1.5):
        return self._along(side, axis_xyz, distance_m, duration_s)

    def _tactile(self, side, primitive, timeout):
        deadline = time.monotonic() + timeout
        window = []
        while True:
            sample = self._contact_sample(side, primitive)
            previous = window[-1] if window else None
            if _episode_changed(previous, sample):
                return dict(ok=False, error="Episode reset during grasp verification")
            if _fresh(previous, sample):
                window = (window + [sample])[-3:]
                sustained = [all(values) for values in zip(*map(_evidence, window))]
                if (len(window) == 3 and all(map(_grasped, window))
                        and _opposed(sample["primitive"], sustained)):
                    return dict(sample, ok=True, samples=len(window))
            if time.monotonic() >= deadline:
                return _verdict(side, window[0], window[-1], sustained, False,
                                any(any(s["contacts"]) for s in window), len(window), stable=False)
            self._wait(.05)

    def _open_hand(self, side, allow_force=False):
        allowed, reason = self._check_release_allowed(side, allow_force)
        if not allowed:
            return dict(ok=False, error=reason)
        self._state()
        result = self._hand_call(self.hands.set_primitive, side, "open", progress=0.)
        self._wait(.45)
        return result

    def _release_hand(self, side, allow_force=False):
        result = self._open_hand(side, allow_force=allow_force)
        if result.get("ok"):
            self._record_hand_change(side, released=True)
        return result

    def _sequence(self, stages):
        log = []
        for name, action in stages:
            try:
                self._state()
                result = action()
            except Exception as exc:
                result = dict(ok=False, error=str(exc))
            log.append(dict(stage=name, result=result))
            if not result.get("ok"):
                return dict(ok=False, failed_stage=name, error=result.get("error", name), stages=log)
        return dict(ok=True, stages=log)

    def _pre_shape(self, side, plan):
        allowed, reason = self._check_release_allowed(side)
        if not allowed:
            return dict(ok=False, error=reason)
        result = self._hand_call(self.hands.set_primitive, side, plan["preshape_primitive"],
                                 progress=plan["preshape_progress"], idle_pose=plan["preshape_idle_pose"])
        if not result.get("ok"):
            return result
        key = side + "_pos_1000"
        # Both production transports include an initial position snapshot.
        # Acknowledgement-only adapters get the fixture's full settling time.
        if result.get(key) is None:
            self._wait(.8)
            return dict(result, aux_verified=False)
        deadline = time.monotonic() + 1.2
        while True:
            state = self._hand_call(self.hands.get_state)
            positions = np.asarray(state.get(key), float)
            if positions.shape != (6,) or not np.isfinite(positions).all():
                return dict(ok=False, error="Lost pre-shape position feedback")
            aux = float(positions[1])
            if abs(aux - plan["expected_aux_1000"]) <= 80:
                return dict(result, aux_verified=True, measured_aux_1000=aux)
            if time.monotonic() >= deadline:
                return dict(ok=False, error="Thumb opposition timed out", measured_aux_1000=aux)
            self._wait(.05)

    def pick_object(self, side, target_xyz_or_obj3d, primitive="auto", lift_m=.14, force_scale=1., table_z=None,
                    enable_fk_trim=None, enable_wrist_align=None, target_color=None, target_prompt=None,
                    backend="auto", force_open=False, *, _action_id=None):
        st = self._get_arm_state(side)
        allowed, reason = self._check_release_allowed(side, allow_force=force_open)
        if not allowed:
            return dict(ok=False, failed_stage="open", error=reason, execution_granted=_action_id is not None,
                        action_id=_action_id, epoch=st["epoch"], grasp_phase=st["grasp_phase"])
        plan = compute_pregrasp_pose(side, target_xyz_or_obj3d, primitive, self.cfg,
                                    lift_m=lift_m, table_z=table_z)
        name = plan["resolved_primitive"]
        if not math.isfinite(force_scale) or force_scale <= 0:
            raise ValueError("Invalid force scale")
        center = target_xyz_or_obj3d
        if isinstance(center, dict):
            center = center["center_xyz_m"]
        if not np.array_equal(center, clamp_palm(side, center, self.safety)):
            raise ValueError("Object outside workspace. Walk and locate again.")
        pre, grasp, lift = (np.array(plan[k]) for k in ("pre_grasp_xyz", "grasp_xyz", "lift_xyz"))
        trial = .030 if lift_m > .045 else 0.
        remaining = lift[2] - grasp[2] - trial
        if np.linalg.norm(pre - grasp) < .06 or remaining <= 0:
            raise ValueError("Insufficient approach or lift clearance")
        opts = dict(palm_mode=plan["palm_mode"], allow_waist=True)
        tabletop = plan["preshape_idle_pose"] == "pregrasp"
        if tabletop:
            other = self._get_arm_state("right" if side == "left" else "left")
            if other["grasp_phase"] != "IDLE":
                return dict(ok=False, failed_stage="raise", error="Tabletop pick requires a free opposite arm")
            opts["target_rot"] = plan["target_rot"]
        floor = plan["min_z_pelvis"]
        # Raise on the robot side of the edge before extending over the table.
        start, _ = self._palm(side)
        ready = [min(.26, pre[0]), start[1], max(.06, pre[2], (floor or 0.) + .02)]
        initial_floor = floor if floor is not None and start[2] >= floor else None
        cfg = self.cfg["wrist_servo"]
        if enable_fk_trim is None:
            enable_fk_trim = cfg["enable_fk_trim"]
        if enable_wrist_align is None:
            enable_wrist_align = cfg["enable_wrist_align"]
        if table_z is None and isinstance(target_xyz_or_obj3d, dict):
            table_z = target_xyz_or_obj3d.get("table_z_m")
        baseline = {}

        def close():
            self._set_arm_state(side, grasp_phase="CLOSING")
            result = self._hand_call(self.hands.set_primitive, side, name, progress=1., force_scale=force_scale,
                                     idle_pose=plan["preshape_idle_pose"])
            if result.get("ok"):
                self._set_arm_state(side, grasp_phase="CLOSED_ON_SUPPORT", support_confirmed=True)
            return result

        def guarded(action):
            def run():
                guard = nullcontext()
                if tabletop and (table_z is not None or plan["obj_geom"] is not None):
                    guard = self.kin.guard_hand_approach(side, plan["preshape_pos_1000"], table_z,
                                                         plan["obj_geom"])
                with guard:
                    return action()
            return run

        @guarded
        def approach():
            result = self.move_arm(side, xyz=grasp, linear=plan["obj_geom"] is None,
                                   min_z_pelvis=floor, **opts)
            if result["ok"] and enable_fk_trim:
                trim = self._fk_trim(side, grasp, floor)
                result["fk_trim"] = trim
                if not trim["ok"]:
                    return dict(result, ok=False, error=trim.get("error", "FK trim failed"))
            return result

        @guarded
        def align():
            result = self.wrist_align(side, target_color, target_prompt, center, backend=backend,
                                      table_z=table_z, min_z_pelvis=floor)
            # A later frame or safety failure can retain a previous small residual.
            # Only exhaustion of the servo budget may defer to tactile verification.
            residual = result.get("final_err_px")
            max_best_effort = float(cfg.get("best_effort_max_err_px", 120.0))
            if (result.get("error") == "Wrist alignment did not converge"
                    and residual is not None and 0 <= residual <= max_best_effort):
                return dict(result, ok=True, best_effort=True, error=None, warning=result["error"])
            return result

        def hold():
            baseline.update(self._tactile(side, name, 3.))
            return baseline.copy()

        def lift_hand(distance):
            self._begin_lift(side)
            # Preserve any lateral and vertical corrections throughout lift.
            corrected, _ = self._commanded_palm(side)
            return self.move_arm(side, xyz=corrected + [0., 0., distance], linear=True,
                                 min_z_pelvis=floor, **opts)

        def verify():
            return self.verify_grasp(side, name, 0., self.cfg["grasp_verify"]["hold_check_s"],
                                     _baseline=baseline)

        def verify_trial():
            result = verify()
            if result["ok"]:
                # Require fresh samples after the second motion as well.
                baseline.update(result)
            return result

        def open_hand():
            result = self._open_hand(side, allow_force=force_open)
            if result.get("ok"):
                self._set_arm_state(side, grasp_phase="PRE_GRASP", holding_confidence="NONE",
                                    support_confirmed=True, object_info=None)
            return result

        stages = [
            ("open", open_hand),
            ("raise", lambda: self.move_arm(side, xyz=ready, min_z_pelvis=initial_floor, **opts)),
            ("pre_grasp", lambda: self.move_arm(side, xyz=pre, linear=True, min_z_pelvis=floor, **opts)),
        ]
        if tabletop:
            stages.append(("pre_shape", lambda: self._pre_shape(side, plan)))
        stages.append(("approach", approach))
        if enable_wrist_align:
            stages.append(("wrist_align", align))
        stages.extend([("close", close), ("hold", hold)])
        if trial:
            stages.extend([("trial_lift", lambda: lift_hand(trial)), ("verify_trial", verify_trial)])
        stages.extend([("lift", lambda: lift_hand(remaining)), ("verify_hold", verify)])
        with self._arm_lock():
            if _action_id is None:
                self._next_action_id += 1
                _action_id = self._next_action_id
            arm = self._arm_state[side]
            arm.update(action_id=_action_id, epoch=arm["epoch"] + 1)
        result = self._sequence(stages)
        if self._get_arm_state(side)["grasp_phase"] == "TRIAL_LIFT":
            self._finish_lift(side, result["ok"])
        st = self._get_arm_state(side)
        return dict(result, plan=plan, action_id=_action_id, execution_granted=True,
                    epoch=st["epoch"], grasp_phase=st["grasp_phase"])

    def place_on(self, side, target_xyz, table_z=None, hover_m=.10, release_clearance_m=.05,
                 force_open=False):
        goal = _xyz(target_xyz).copy()
        if not np.isfinite([hover_m, release_clearance_m]).all() or hover_m <= 0 or release_clearance_m < 0:
            raise ValueError("Invalid placement clearances")
        floor = None if table_z is None else table_z + release_clearance_m
        goal = clamp_palm(side, goal, self.safety, floor)
        above = clamp_palm(side, goal + [0, 0, hover_m], self.safety, floor)
        if above[2] <= goal[2]:
            raise ValueError("Insufficient hover clearance")
        _, rot = self._palm(side)

        def move(xyz):
            return self.move_arm(side, xyz=xyz, palm_mode="custom_rot", target_rot=rot,
                                 linear=True, allow_waist=True, min_z_pelvis=floor)

        def release():
            # Stage 0 uses completed lowering as the support signal.
            self._set_arm_state(side, support_confirmed=True)
            return self._release_hand(side, allow_force=force_open)

        def move_above():
            # A placement may start from a grasp still resting on the table.
            # Moving above the target invalidates that earlier support.
            st = self._get_arm_state(side)
            if st["support_confirmed"] and st["grasp_phase"] not in ("IDLE", "RELEASED", "PRE_GRASP"):
                self._finish_lift(side, confirmed=False)
            return move(above)

        return self._sequence([("above", move_above), ("lower", lambda: move(goal)),
                               ("release", release), ("retract", lambda: move(above))])

"""Revo2 manipulation in the gravity-leveled pelvis frame. Distances are meters."""
from __future__ import annotations

import math
import time

import numpy as np
import yaml

from g1_edu_u8.revo2_hand.primitives import PRIMITIVE_SPECS, resolve_primitive_name
from rua_test.core.kinematics_ik import REPO_ROOT, clamp_palm, palm_bounds
from rua_test.core.sonic_zmq_bridge import wrap_angle

COMMANDS = ("walk_to_reach", "nudge_hand", "pick_object", "place_on", "pull_along", "push_along")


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
    if primitive == "auto":
        primitive = obj.get("recommended_primitive") or "p6"
    name = resolve_primitive_name(primitive)
    if name == "open" or not math.isfinite(lift_m) or lift_m <= 0:
        raise ValueError("Expected a grasp primitive and positive lift_m")
    sign = 1 if side == "left" else -1
    grasp = center.copy()
    if name in ("spherical_apple", "precision_tripod"):
        mode, offset, clearance = "top_angled", [-.035, 0, .10], .038
        grasp[2] += .021 if name == "spherical_apple" else .015
    elif name == "hook_carry":
        mode, offset, clearance = "front_hook", [-.09, 0, .045], .055
        # The distal links must pass above the bar and stop short of the drawer face.
        grasp += [-.052, 0, .032]
    else:
        mode, offset, clearance = "side_envelope", [-.065, sign * .07, 0], .05
        # The nominal pocket is only 26 mm off the palm. Leave the open
        # fingers outside the near tangent until they curl around the object.
        grasp[1] += sign * (.018 if name != "lateral_key" else .008)
        grasp[0] -= .008
    if table_z is None:
        table_z = obj.get("table_z_m")
    floor = None if table_z is None else float(table_z) + clearance
    safety = cfg["safety"]
    grasp = clamp_palm(side, grasp, safety, floor)
    pre = clamp_palm(side, grasp + offset, safety, floor)
    lift = clamp_palm(side, grasp + [0, 0, lift_m], safety, floor)
    return dict(pre_grasp_xyz=pre.tolist(), grasp_xyz=grasp.tolist(), lift_xyz=lift.tolist(),
                palm_mode=mode, resolved_primitive=name, min_z_pelvis=floor)


class ManipulationSkills:
    """Atomic skills using the daemon's bounded arm planner, SONIC and hand clients."""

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
                                      allow_waist=True, palm_mode=mode)["ok"]
                for mode in ("side_envelope", "top_angled")
            )
            if reachable or not height_ok or len(steps) == max_steps:
                break
            # Aim slightly off center so the chosen shoulder faces the object.
            y = .16 if side == "left" else -.16
            bearing = math.atan2(target[1], target[0])
            turn = wrap_angle(bearing - math.atan2(y, .38))
            if abs(turn) > math.radians(35):
                limit = min(self.safety["max_turn_step_deg"], 60.)
                deg = float(np.clip(math.degrees(turn), -limit, limit))
                result = self.turn(delta_deg=deg)
                steps.append(dict(turn_deg=deg))
            else:
                delta = target[:2] - [.38, y]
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

    def nudge_hand(self, side, dx=0., dy=0., dz=0., duration_s=.8):
        start, rot = self._palm(side)
        goal = clamp_palm(side, start + np.clip(_xyz([dx, dy, dz]), -.08, .08), self.safety)
        if np.max(np.abs(goal - start)) > .0800001:
            raise ValueError("Palm too far outside workspace for one nudge")
        return self.move_arm(side, xyz=goal, palm_mode="custom_rot", target_rot=rot,
                             duration_s=duration_s, linear=True, allow_waist=True)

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
        consecutive = 0
        while True:
            self._state()
            state = self.hands.get_state()
            status = state["primitive_status"][side]
            touch = state.get(side + "_touch_net", status.get("net_normal", []))
            holding = (status["stage"] == "FORCE_HOLD" and
                       max(touch, default=0) >= .4 * PRIMITIVE_SPECS[primitive]["contact_thresh"])
            consecutive = consecutive + 1 if status["primitive"] == primitive and holding else 0
            ok = consecutive >= 3
            if ok or time.monotonic() >= deadline:
                return dict(ok=ok, status=status, touch_net=touch,
                            error=None if ok else "No tactile force hold")
            time.sleep(.05)

    def _open_hand(self, side):
        self._state()
        result = self.hands.set_primitive(side, "open", progress=0.)
        time.sleep(.45)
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

    def pick_object(self, side, target_xyz_or_obj3d, primitive="auto", lift_m=.14, force_scale=1., table_z=None):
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
        if np.linalg.norm(pre - grasp) < .06 or lift[2] <= grasp[2]:
            raise ValueError("Insufficient approach or lift clearance")
        opts = dict(palm_mode=plan["palm_mode"], allow_waist=True)
        floor = plan["min_z_pelvis"]
        # Raise on the robot side of the edge before extending over the table.
        start, _ = self._palm(side)
        ready = [min(.26, pre[0]), start[1], max(.06, pre[2], (floor or 0.) + .02)]
        initial_floor = floor if floor is not None and start[2] >= floor else None
        stages = [
            ("open", lambda: self._open_hand(side)),
            ("raise", lambda: self.move_arm(side, xyz=ready, min_z_pelvis=initial_floor, **opts)),
            ("pre_grasp", lambda: self.move_arm(side, xyz=pre, linear=True, min_z_pelvis=floor, **opts)),
            ("approach", lambda: self.move_arm(side, xyz=grasp, linear=True, min_z_pelvis=floor, **opts)),
            ("close", lambda: self.hands.set_primitive(side, name, progress=1., force_scale=force_scale)),
            ("hold", lambda: self._tactile(side, name, 3.)),
            ("lift", lambda: self.move_arm(side, xyz=lift, linear=True, min_z_pelvis=floor, **opts)),
            ("verify_hold", lambda: self._tactile(side, name, .3)),
        ]
        return dict(self._sequence(stages), plan=plan)

    def place_on(self, side, target_xyz, table_z=None, hover_m=.10, release_clearance_m=.05):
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

        return self._sequence([("above", lambda: move(above)), ("lower", lambda: move(goal)),
                               ("release", lambda: self._open_hand(side)), ("retract", lambda: move(above))])

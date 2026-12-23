"""Revo2 manipulation in the gravity-leveled pelvis frame. Distances are meters."""
from __future__ import annotations

import math
import time
from contextlib import nullcontext

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from g1_edu_u8.revo2_hand.primitives import PRIMITIVE_SPECS, resolve_primitive_name
from rua_test.core.kinematics_ik import (
    REPO_ROOT, approach_rotation, clamp_palm, palm_bounds, rotmat_error_vec, rpy_to_rotmat,
)
from rua_test.core.sonic_zmq_bridge import wrap_angle

from .perception_3d import COLOR_HSV_RANGES, _recommend, _valid_depth
from .visual_servo import VisualServo
from .tactile_verify import TactileVerify, _episode_changed, _evidence, _fresh, _grasped, _opposed, _verdict

COMMANDS = ("walk_to_reach", "nudge_hand", "pick_object", "place_on", "pull_along", "push_along",
            "wrist_align", "verify_grasp", "safe_recover")


def _xyz(value):
    p = np.asarray(value, float).reshape(3)
    if not np.isfinite(p).all():
        raise ValueError("Expected three finite coordinates")
    return p


def _has_head_rgbd(frames):
    if not isinstance(frames, dict):
        return False
    bgr, depth = frames.get("ego_view_bgr"), frames.get("ego_depth_mm")
    return (isinstance(bgr, np.ndarray) and isinstance(depth, np.ndarray)
            and depth.ndim == 2 and bgr.shape == (*depth.shape, 3))


def _shift_plan_z(plan, dz):
    """Translate the whole plan into a lowered pelvis frame, preserving palm-relative offsets."""
    shifted = plan.copy()
    for key in ("pre_grasp_xyz", "grasp_xyz", "lift_xyz"):
        shifted[key] = (_xyz(plan[key]) + [0, 0, dz]).tolist()
    if plan["min_z_pelvis"] is not None:
        shifted["min_z_pelvis"] += dz
    geom = plan["obj_geom"]
    if geom is not None:
        shifted["obj_geom"] = dict(geom, center_xyz_m=(_xyz(geom["center_xyz_m"]) + [0, 0, dz]).tolist())
    return shifted


def _palm_base_rotation(side, wrist_rot):
    # MJCF wrist -> base_link mounting quaternions (0.5, -sign*0.5, 0.5, -sign*0.5).
    sign = 1 if side == "left" else -1
    mount = np.array([[0, 0, 1], [-sign, 0, 0], [0, -sign, 0]])
    return np.asarray(wrist_rot, float) @ mount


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
            # For short cylinders, approach around the vertical axis to keep
            # the wrist level within the pitch cap. Rotate the whole pocket
            # so the cylinder and the hand retain the same relative pose.
            if extent is not None and extent[2] / 2 <= clearance + .015:
                rot = rpy_to_rotmat(0., 0., sign * math.radians(15))
                grasp = center + rot @ (grasp - center)
                offset = rot @ offset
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
    relative = _palm_base_rotation(side, rot).T @ (center - grasp)
    preshape = list(PRIMITIVE_SPECS[name]["preshape_pos"])
    idle = "open" if name in ("hook_carry", "lateral_key") else "pregrasp"
    return dict(pre_grasp_xyz=pre.tolist(), grasp_xyz=grasp.tolist(), lift_xyz=lift.tolist(),
                palm_mode=mode, resolved_primitive=name, min_z_pelvis=floor, target_rot=rot.tolist(),
                pre_offset_m=(pre - grasp).tolist(), desired_obj_in_palm_m=relative.tolist(),
                preshape_primitive=name, preshape_progress=.22, preshape_idle_pose=idle,
                preshape_pos_1000=preshape, expected_aux_1000=preshape[1],
                close_pos_1000=list(close), obj_geom=geom)


def _waypoint_rotation(plan, key):
    # The side approach angle is only needed near the support. Carry the
    # cylinder upright with the wrist facing forward for placement.
    if key == "lift_xyz" and plan["palm_mode"] == "side_envelope":
        return np.eye(3).tolist()
    return plan["target_rot"]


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

    def _is_live_pose(self):
        state = self._state()
        return isinstance(state, dict) and any(key in state for key in ("body_dq", "debug_ts", "index"))

    def _wait_settled(self, side, timeout_s=1.5):
        start = time.monotonic()
        seen = set()
        previous = None
        samples = 0
        speed = max_dq = None
        dq_checked = False
        while time.monotonic() - start < timeout_s:
            state = self._state()
            now = time.monotonic()
            ts = state.get("debug_ts", now)
            packet = state.get("debug_ts", state.get("index", state.get("sample_seq", now)))
            if packet not in seen and (previous is None or ts > previous[0]):
                seen.add(packet)
                fk = self.kin.get_fk_summary(state["body_q"], state["base_quat"])
                palm = _xyz(fk[side + "_palm_xyz"])
                dq_checked = "body_dq" in state
                if dq_checked:
                    max_dq = float(np.max(np.abs(np.asarray(state["body_dq"])[12:])))
                if previous is not None:
                    speed = float(np.linalg.norm(palm - previous[1]) / (ts - previous[0]))
                previous = ts, palm
                if (not dq_checked or max_dq < .08) and (speed is None or speed < .015):
                    samples += 1
                    if samples == 3:
                        break
                else:
                    samples = 0
            self._wait(.04)
        settled = samples == 3
        result = dict(ok=settled, settled=settled, samples=samples, max_dq_rad_s=max_dq,
                      dq_checked=dq_checked, palm_speed_mps=speed, elapsed_s=time.monotonic() - start)
        if not settled:
            result["error"] = "Arm did not settle in time"
        return result

    def _reachable_path(self, side, state, plan):
        seed = np.array(state["body_q"], float)
        for key in ("pre_grasp_xyz", "grasp_xyz", "lift_xyz"):
            ik = self.kin.solve_arm_ik(side, plan[key], seed, state["base_quat"], allow_waist=True,
                                       palm_mode=plan["palm_mode"], target_rot=_waypoint_rotation(plan, key),
                                       min_z_pelvis=plan["min_z_pelvis"], cancel=self._cancel)
            if not ik["ok"]:
                return False
            if "upper_body_mj17" in ik:
                seed[12:] = ik["upper_body_mj17"]
        return True

    def walk_to_reach(self, target_xyz_pelvis, preferred_arm="auto", max_steps=5, *,
                      primitive="auto", obj_3d=None, target_color=None, backend="auto", visual_closed_loop=None):
        target = _xyz(target_xyz_pelvis).copy()
        side = ("left" if target[1] >= 0 else "right") if preferred_arm == "auto" else preferred_arm
        if not isinstance(max_steps, int) or max_steps < 0:
            raise ValueError("max_steps must be a non-negative integer")
        obj = obj_3d if isinstance(obj_3d, dict) else {}
        hint = target_color or obj.get("color") or obj.get("label")
        use_visual = bool(visual_closed_loop)
        if visual_closed_loop is None:
            use_visual = ((target_color is not None or hint) and hasattr(self, "cameras")
                          and callable(getattr(getattr(self, "perception", None), "locate", None))
                          and _has_head_rgbd(self.cameras.get_latest()))
        if use_visual:
            return self._walk_visual(target, side, max_steps, primitive, obj_3d, hint, backend)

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
        choices = (primitive,) if obj_3d is not None or primitive != "auto" else ("p1", "p2")
        steps = []
        for _ in range(max_steps + 1):
            state = self._state()
            initial_yaw = state["yaw_rel_init_rad"]
            height_ok = bool(low[2] <= target[2] <= high[2])
            inside = bool((target >= low).all() and (target <= high).all())
            # Rebase the object geometry after each open-loop displacement.
            obj = dict(obj_3d, center_xyz_m=target.tolist()) if isinstance(obj_3d, dict) else target.tolist()
            plans = [compute_pregrasp_pose(side, obj, code, self.cfg) for code in choices]
            reachable = inside and any(self._reachable_path(side, state, plan) for plan in plans)
            if reachable or not height_ok or len(steps) == max_steps:
                break
            bearing = math.atan2(target[1], target[0])
            turn = wrap_angle(bearing - math.atan2(aim[1], aim[0]))
            if abs(turn) > math.radians(35):
                limit = min(self.safety["max_turn_step_deg"], 60.)
                deg = float(np.clip(math.degrees(turn), -limit, limit))
                cmd = dict(turn_deg=deg)
            else:
                delta = target[:2] - aim
                dist = float(np.linalg.norm(delta))
                if dist < .01:
                    break
                speed = min(.35, self.safety["max_walk_speed_mps"], dist / .6)
                dur = min(3., self.safety["max_walk_duration_s"], dist / speed)
                velocity = delta * (speed / dist)
                cmd = dict(vx=float(velocity[0]), vy=float(velocity[1]), duration_s=dur)
            steps.append(cmd)
            try:
                result = self.turn(delta_deg=cmd["turn_deg"]) if "turn_deg" in cmd else self.walk(**cmd)
            finally:
                with getattr(self, "_observe_lock", nullcontext()):
                    self._last_observe = None
            if not result.get("ok"):
                return dict(ok=False, error=result.get("error", "Locomotion failed"),
                            steps_taken=len(steps), steps=steps, already_reachable=False,
                            needs_relocalize=True, final_reachability=dict(reachable=False, estimated=True))
            # g1_debug has IMU heading but no absolute translation.
            if "turn_deg" not in cmd:
                target[:2] -= velocity * dur
            yaw = self._state()["yaw_rel_init_rad"] - initial_yaw
            c, s = math.cos(yaw), math.sin(yaw)
            target[:2] = [[c, s], [-s, c]] @ target[:2]
            cmd["estimated_residual_xy_m"] = (target[:2] - aim).tolist()
        return dict(ok=reachable, needs_relocalize=bool(steps), already_reachable=reachable and not steps,
                    steps_taken=len(steps), steps=steps, final_reachability=dict(reachable=reachable, preferred_arm=side,
                    height_in_workspace=height_ok, target_xyz_pelvis=target.tolist(), estimated=bool(steps)),
                    error=None if reachable else "Target outside IK reach after bounded approach")

    def _walk_visual(self, target, side, max_steps, primitive, obj_3d, hint, backend):
        low, high = palm_bounds(side, self.safety)
        x_lo, x_hi = self.safety.get("approach_sweet_x_range_m", [.34, .42])
        y_tol = float(self.safety.get("approach_sweet_y_tol_m", .10))
        min_dur = float(self.safety.get("min_effective_walk_dur_s", .90))
        min_spd = float(self.safety.get("min_effective_walk_speed_mps", .18))
        max_spd = min(.35, float(self.safety["max_walk_speed_mps"]))
        max_dur = min(3., float(self.safety["max_walk_duration_s"]))
        aim = np.array([(x_lo + x_hi) * .5, .16 if side == "left" else -.16])

        def _check_visual_reachable(state, target, obj_3d):
            height_ok = bool(low[2] <= target[2] <= high[2])
            if not (height_ok and x_lo <= target[0] <= x_hi and abs(target[1] - aim[1]) <= y_tol):
                return False, height_ok
            obj = dict(obj_3d or {}, center_xyz_m=target.tolist())
            choices = (primitive,) if obj_3d is not None or primitive != "auto" else ("p1", "p2")
            plans = [compute_pregrasp_pose(side, obj, code, self.cfg) for code in choices]
            reachable = any(self._reachable_path(side, state, plan) for plan in plans)
            if not reachable and self.safety.get("enable_low_grasp_squat", True):
                reachable = any(self._reachable_path(side, state, _shift_plan_z(plan, .06))
                                for plan in plans if plan["palm_mode"] == "side_envelope")
            return reachable, height_ok

        steps = []
        pulse_gain = 1.
        latest_obj = dict(obj_3d) if isinstance(obj_3d, dict) else None
        reachable, height_ok = _check_visual_reachable(self._state(), target, latest_obj)
        visual_verified = reachable
        error = None
        if (not reachable and height_ok and max_steps > 0
                and self.safety.get("enable_approach_arm_tuck", True)
                and callable(getattr(self, "tuck_arms_for_approach", None))):
            tuck = self.tuck_arms_for_approach()
            if isinstance(tuck, dict) and tuck.get("ok") is False:
                error = tuck.get("error", "Arm tuck failed before approach")
                return dict(ok=False, visual_verified=visual_verified, needs_relocalize=not visual_verified,
                            already_reachable=False, steps_taken=0, steps=steps,
                            relocalized_obj_3d=latest_obj, final_reachability=dict(
                                reachable=False, preferred_arm=side, height_in_workspace=height_ok,
                                target_xyz_pelvis=target.tolist(), estimated=not visual_verified),
                            error=error)
        while not reachable and height_ok and len(steps) < max_steps:
            turn = wrap_angle(math.atan2(target[1], target[0]) - math.atan2(aim[1], aim[0]))
            step_min_spd = min(max_spd, min_spd * pulse_gain)
            step_min_dur = min(max_dur, min_dur * (1.0 + 0.25 * (pulse_gain - 1.0)))
            if target[0] < x_lo - .01:
                back_dist = max(.04, float(aim[0] - target[0])) * pulse_gain
                speed = min(max_spd, max(step_min_spd, back_dist / step_min_dur))
                dur = min(max_dur, max(step_min_dur, back_dist / speed))
                cmd = dict(vx=-float(speed), vy=0., duration_s=float(dur),
                           pulse_gain=round(pulse_gain, 3))
            elif abs(turn) > math.radians(35):
                limit = min(self.safety["max_turn_step_deg"], 60.)
                cmd = dict(turn_deg=float(np.clip(math.degrees(turn), -limit, limit)))
            else:
                delta = target[:2] - aim
                dist = float(np.linalg.norm(delta))
                if dist < .015:
                    break
                eff_dist = dist * pulse_gain
                speed = min(max_spd, max(step_min_spd, eff_dist / step_min_dur))
                dur = min(max_dur, max(step_min_dur, eff_dist / speed))
                velocity = (delta / dist) * speed
                cmd = dict(vx=float(velocity[0]), vy=float(velocity[1]), duration_s=float(dur),
                           pulse_gain=round(pulse_gain, 3))

            steps.append(cmd)
            visual_verified = False
            try:
                if "turn_deg" in cmd:
                    result = self.turn(delta_deg=cmd["turn_deg"])
                else:
                    result = self.walk(vx=cmd["vx"], vy=cmd["vy"], duration_s=cmd["duration_s"])
            finally:
                with getattr(self, "_observe_lock", nullcontext()):
                    self._last_observe = None
            if not result.get("ok"):
                error = result.get("error", "Locomotion failed")
                break
            self._wait(.35)
            found = self._relocate_after_walk(target, hint, backend)
            if (not found.get("ok") and "NO_COLOR_MATCH" in str(found.get("error", ""))
                    and cmd.get("vx", 0.) > 0. and len(steps) < max_steps):
                back_spd = min(max_spd, max(min_spd * 1.28, .28))
                back_dur = min(max_dur, max(min_dur, .90))
                back_cmd = dict(vx=-float(back_spd), vy=0., duration_s=float(back_dur), fov_recovery=True)
                steps.append(back_cmd)
                try:
                    back_res = self.walk(vx=back_cmd["vx"], vy=0., duration_s=back_cmd["duration_s"])
                finally:
                    with getattr(self, "_observe_lock", nullcontext()):
                        self._last_observe = None
                pulse_gain = 1.0
                if not back_res.get("ok"):
                    error = back_res.get("error", "Locomotion failed")
                    break
                self._wait(.35)
                found = self._relocate_after_walk(target, hint, backend)
                if found.get("ok"):
                    latest_obj = found["object_3d"]
                    target = _xyz(latest_obj["center_xyz_m"]).copy()
                    visual_verified = True
                    reachable, height_ok = _check_visual_reachable(self._state(), target, latest_obj)
                    continue
            if not found.get("ok"):
                error = cmd["relocalize_error"] = found.get("error", "Head localization failed")
                break
            latest_obj = found["object_3d"]
            new_target = _xyz(latest_obj["center_xyz_m"]).copy()
            advance = float(np.linalg.norm(target[:2] - aim) - np.linalg.norm(new_target[:2] - aim))
            moved = float(np.linalg.norm(new_target[:2] - target[:2]))
            cmd.update(actual_advance_m=round(advance, 4), actual_moved_m=round(moved, 4),
                       measured_xy_m=new_target[:2].round(4).tolist())
            if "pulse_gain" in cmd:
                if moved < .035:
                    pulse_gain = min(1.85, pulse_gain * 1.35)
                    cmd["deadband_boost"] = True
                elif moved >= .06 and (cmd.get("vx", 0.) < 0. or advance < 0.):
                    pulse_gain = 1.0
            target = new_target
            visual_verified = True
            reachable, height_ok = _check_visual_reachable(self._state(), target, latest_obj)

        return dict(ok=reachable, visual_verified=visual_verified, needs_relocalize=not visual_verified,
                    already_reachable=reachable and not steps, steps_taken=len(steps), steps=steps,
                    relocalized_obj_3d=latest_obj, final_reachability=dict(
                        reachable=reachable, preferred_arm=side, height_in_workspace=height_ok,
                        target_xyz_pelvis=target.tolist(), estimated=not visual_verified),
                    error=None if reachable else error or "Target outside IK reach after bounded approach")

    def _relocate_after_walk(self, target, hint, backend):
        found = self._locate_at_pregrasp(target, hint, backend)
        error = found.get("error") or ""
        detect = getattr(self, "detect_color_blobs_3d", None)
        if (found.get("ok") or hint not in COLOR_HSV_RANGES or not callable(detect)
                or not (error.startswith("NO_COLOR_MATCH") or "DEPTH" in error.upper())):
            return found
        frames = self.cameras.get_latest()
        if not _has_head_rgbd(frames):
            return found
        pose = self._pose_for_frame(frames)
        if pose.get("sync_ok") is False or pose.get("connected") is False:
            return found
        blobs = detect(frames["ego_view_bgr"], frames["ego_depth_mm"], pose, frames.get("head_intrinsics"))
        match = max((b for b in blobs if b["color"] == hint), key=lambda b: b["area_px"], default=None)
        if match is None:
            return found
        return self.perception.locate(frames, pose, dict(point_uv=match["pixel_uv"], backend=backend))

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
        if relative_to_command and np.any(abs(goal - start) > abs(delta) + 1e-10):
            raise ValueError("Command outside correction bounds")
        result = self.move_arm(side, xyz=goal, palm_mode="custom_rot", target_rot=rot,
                               duration_s=duration_s, linear=True, allow_waist=True,
                               min_z_pelvis=min_z_pelvis)
        return dict(result, command_delta_m=(goal - start).tolist())

    def _checked_hand_pose(self, side, seed, quat, xyz, rot, mode, floor, hand, table_z, obj):
        """Solve the candidate before dispatch and apply the same budgets as check_path."""
        ik = self.kin.solve_arm_ik(side, xyz, seed, quat, allow_waist=True, palm_mode=mode,
                                   target_rot=rot, min_z_pelvis=floor, cancel=self._cancel)
        if not ik["ok"]:
            return None, ik["error"]
        q = np.r_[seed[:12], ik["upper_body_mj17"]]
        return q, self._hand_clearance_error(side, q, quat, hand, table_z, obj)

    def _hand_clearance_error(self, side, q, quat, hand, table_z, obj):
        clearance = self.kin.hand_geom_clearance(side, q, quat, hand, table_z, obj)
        if table_z is not None and not clearance["min_table_clearance_m"] >= .004:
            return "Unsafe table clearance"
        if obj is not None and not clearance["min_obj_clearance_m"] >= 0:
            return "Target penetration"
        return None

    def _fk_trim(self, side, grasp, floor, target_rot=None, *, max_steps=3, table_z=None,
                 obj_geom=None, hand_q6_1000=None):
        limit = max(1, min(3, int(max_steps)))
        guarded = hand_q6_1000 is not None and (table_z is not None or obj_geom is not None)
        live = self._is_live_pose()
        info = dict(ok=True, applied=False, steps_taken=0, settled=False,
                    rot_backoff=False, command_delta_m=[0.] * 3)
        prev_dist = prev_angle = math.inf
        trim_rot = target_rot is not None
        rot_reverted = False
        unreachable = "Unreachable position or orientation"
        for step in range(limit + 1):
            if live:
                settle = self._wait_settled(side, timeout_s=1.)
                info["settled"] = settle["settled"]
                if not settle["ok"]:
                    return dict(info, ok=False, error=settle["error"], reason=settle["error"])
                if guarded:
                    state = self._state()
                    reason = self._hand_clearance_error(side, state["body_q"], state["base_quat"],
                                                        hand_q6_1000, table_z, obj_geom)
                    if reason:
                        return dict(info, ok=False, error=reason, reason=reason)
            measured, measured_rot = self._palm(side)
            error = _xyz(grasp) - measured
            rot_error = (rotmat_error_vec(np.asarray(measured_rot), np.asarray(target_rot))
                         if target_rot is not None else np.zeros(3))
            dist, angle = float(np.linalg.norm(error)), float(np.linalg.norm(rot_error))
            info.update(error_m=error.tolist(), measured_xyz=measured.tolist(), rot_err_rad=angle)
            # If SONIC resists wrist orientation windup, revert orientation trim back
            # to the clean planned target_rot and finish with position-only trimming.
            if trim_rot and math.isfinite(prev_angle) and prev_angle > .08 and angle >= prev_angle - .02:
                trim_rot = False
                rot_reverted = True
                info["rot_backoff"] = True
                prev_dist = math.inf
            if dist <= .012 and (not trim_rot or angle <= .08):
                return dict(info, reason="Converged" if not rot_reverted else "Converged (position-only after rot backoff)")
            if trim_rot:
                if dist >= prev_dist - .002 and angle >= prev_angle - .02:
                    return dict(info, reason="FK error stopped improving")
            elif dist >= prev_dist - .002:
                return dict(info, reason="FK error stopped improving")
            if step == limit:
                return dict(info, reason="FK trim step limit")
            prev_dist, prev_angle = dist, angle
            start, rot = self._commanded_palm(side)
            lag_z = float(np.clip(.55 * (measured[2] - start[2]), 0., .014)) if live else 0.
            cmd_floor = None if floor is None else floor - lag_z
            cmd_table_z = None if table_z is None else table_z - lag_z
            low, high = palm_bounds(side, self.safety, cmd_floor)
            if (start < low).any() or (start > high).any() or (high - low <= .002).any():
                return dict(info, reason="No workspace for FK trim")
            goal = np.clip(start + np.clip(error, -.035, .035), low + .001, high - .001)
            delta = goal - start
            if np.dot(delta, error) <= 0:
                if dist > .012 or not trim_rot or angle <= .08:
                    return dict(info, reason="FK trim blocked by workspace")
                delta = np.zeros(3)
            rot_step = rot_error * (.25 / angle) if (trim_rot and angle > .25) else rot_error
            if guarded:
                seed, quat = self._arm_seed()
            for scale in (1., .5):
                xyz = start + scale * delta
                if trim_rot:
                    goal_rot = Rotation.from_rotvec(scale * rot_step).as_matrix() @ rot
                elif rot_reverted and target_rot is not None:
                    goal_rot = np.asarray(target_rot, float)
                else:
                    goal_rot = rot
                if guarded:
                    _, reason = self._checked_hand_pose(side, seed, quat, xyz, goal_rot, "custom_rot",
                                                        cmd_floor, hand_q6_1000, cmd_table_z, obj_geom)
                    if reason:
                        continue
                move_guard = nullcontext()
                if guarded and hasattr(self, "kin") and callable(getattr(self.kin, "guard_hand_approach", None)):
                    ctx = self.kin.guard_hand_approach(side, hand_q6_1000, cmd_table_z, obj_geom)
                    if hasattr(ctx, "__enter__") and hasattr(ctx, "__exit__"):
                        move_guard = ctx
                with move_guard:
                    move = self.move_arm(side, xyz=xyz, palm_mode="custom_rot", target_rot=goal_rot,
                                         duration_s=.8, linear=True, allow_waist=True, min_z_pelvis=cmd_floor)
                if move["ok"]:
                    info.update(applied=True, steps_taken=step + 1, command_delta_m=(scale * delta).tolist())
                    break
                reason = move.get("error", "FK trim failed")
                if reason != unreachable and not reason.startswith(("Unsafe table clearance", "Target penetration")):
                    return dict(info, ok=False, error=reason, reason=reason)
            else:
                if reason == unreachable:
                    return dict(info, reason=reason)
                return dict(info, ok=False, error=reason, reason=reason)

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

    def _tactile(self, side, primitive, timeout, *, obj_diameter_m=None):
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
                    return _verdict(side, window[0], sample, sustained, False, True, len(window),
                                    obj_diameter_m=obj_diameter_m)
            if time.monotonic() >= deadline:
                return _verdict(side, window[0], window[-1], sustained, False,
                                any(any(s["contacts"]) for s in window), len(window), stable=False,
                                obj_diameter_m=obj_diameter_m)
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
        try:
            for idx, (name, action) in enumerate(stages, 1):
                with self._arm_lock():
                    self._active_progress = dict(stage=name, index=idx, total=len(stages), started_at=time.time())
                try:
                    self._state()
                    result = action()
                except Exception as exc:
                    result = dict(ok=False, error=str(exc))
                log.append(dict(stage=name, result=result))
                if not result.get("ok"):
                    return dict(ok=False, failed_stage=name, error=result.get("error", name), stages=log)
            return dict(ok=True, stages=log)
        finally:
            with self._arm_lock():
                self._active_progress = None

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

    def _locate_at_pregrasp(self, center, hint, backend):
        # On the live camera wait for an image received after the settling check.
        settled_at = time.time()
        deadline = time.monotonic() + self.cfg["wrist_servo"].get("max_frame_age_s", .5)
        frames = self.cameras.get_latest()
        while "age_s" in frames and not (settled_at <= frames.get("timestamp", 0.) <= time.time()):
            if time.monotonic() >= deadline:
                return dict(ok=False, error="No fresh head frame after settling")
            self._wait(.02)
            frames = self.cameras.get_latest()
        pose = self._pose_for_frame(frames)
        sync = dict(pose_image_skew_ms=pose.get("pose_image_skew_ms"), sync_ok=pose.get("sync_ok"))
        if pose.get("sync_ok") is False or pose.get("connected") is False:
            return dict(sync, ok=False, error="Head frame and SONIC pose out of sync")
        depth = frames.get("ego_depth_mm")
        try:
            _valid_depth(depth, self.cfg.get("perception", {}))
        except ValueError as exc:
            return dict(sync, ok=False, error=str(exc))
        request = dict(backend="auto" if backend == "color" else backend)
        if hint:
            found = self.perception.locate(frames, pose, dict(request, text_prompt=hint))
            if found["ok"] or not found.get("error", "").startswith("TEXT_DETECTOR_UNAVAILABLE"):
                return dict(found, **sync)
        # Wrist prompts and old head pixels are not current head-image coordinates.
        intr, rotation, origin, _, _ = self.kin.head_projection(
            depth.shape, pose["body_q"], pose["base_quat"], self.mode, frames.get("head_intrinsics"))
        fx, fy, cx, cy = intr
        x, y, z = rotation.T @ (_xyz(center) - origin)
        if z <= 0:
            return dict(sync, ok=False, error="Target behind head camera")
        request["point_uv"] = [float(fx * x / z + cx), float(fy * y / z + cy)]
        return dict(self.perception.locate(frames, pose, request), **sync)

    def _validate_relocalized_plan(self, side, plan, table_z):
        if table_z is None and plan["obj_geom"] is None:
            return "Missing geometry for hand clearance"
        seed, quat = self._arm_seed()
        for key in ("grasp_xyz", "lift_xyz"):
            # The object moves with the hand during lift.
            seed, error = self._checked_hand_pose(
                side, seed, quat, _xyz(plan[key]), _waypoint_rotation(plan, key), plan["palm_mode"],
                plan["min_z_pelvis"], plan["preshape_pos_1000"], table_z,
                plan["obj_geom"] if key == "grasp_xyz" else None)
            if error:
                return error
        return None

    def pick_object(self, side, target_xyz_or_obj3d, primitive="auto", lift_m=.14, force_scale=1., table_z=None,
                    enable_fk_trim=None, enable_wrist_align=None, target_color=None, target_prompt=None,
                    backend="auto", force_open=False, *, enable_relocalize=None, max_retries=0, _action_id=None):
        if type(max_retries) is not int or max_retries < 0:
            raise ValueError("max_retries must be a non-negative integer")
        st = self._get_arm_state(side)
        allowed, reason = self._check_release_allowed(side, allow_force=force_open)
        if not allowed:
            return dict(ok=False, failed_stage="open", error=reason, execution_granted=_action_id is not None,
                        action_id=_action_id, epoch=st["epoch"], grasp_phase=st["grasp_phase"],
                        retry_count=0, retries=[])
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
                return dict(ok=False, failed_stage="raise", error="Tabletop pick requires a free opposite arm",
                            retry_count=0, retries=[])
            opts["target_rot"] = plan["target_rot"]
        floor = plan["min_z_pelvis"]
        # Raise on the robot side of the edge before extending over the table.
        start, _ = self._palm(side)
        ready = [min(.26, pre[0]), start[1], max(.06, pre[2], (floor or 0.) + .02)]
        if tabletop and plan["palm_mode"] == "side_envelope" and start[2] > .14:
            sign = 1. if side == "left" else -1.
            ready = [.22, sign * max(.28, abs(float(pre[1]))), max(.14, float(pre[2]))]
        initial_floor = floor if floor is not None and start[2] >= floor else None
        cfg = self.cfg["wrist_servo"]
        if enable_fk_trim is None:
            enable_fk_trim = cfg["enable_fk_trim"]
        if enable_wrist_align is None:
            enable_wrist_align = cfg["enable_wrist_align"]
        if table_z is None and isinstance(target_xyz_or_obj3d, dict):
            table_z = target_xyz_or_obj3d.get("table_z_m")
        baseline = {}
        grasp_rot = None

        obj = target_xyz_or_obj3d if isinstance(target_xyz_or_obj3d, dict) else {}
        hint = target_color or (target_prompt if isinstance(target_prompt, str) else None)
        hint = hint or obj.get("color") or obj.get("label")
        auto_relocalize = (enable_relocalize is None and cfg.get("enable_pregrasp_relocalize", True)
                           and hasattr(self, "cameras")
                           and callable(getattr(getattr(self, "perception", None), "locate", None)))
        if auto_relocalize and (tabletop or plan["obj_geom"]) and (obj or hint or target_prompt is not None):
            enable_relocalize = _has_head_rgbd(self.cameras.get_latest())

        use_squat = (tabletop and self.safety.get("enable_low_grasp_squat", True)
                     and plan["palm_mode"] == "side_envelope"
                     and grasp[2] < float(self.safety.get("low_grasp_z_thresh_m", -.005))
                     and callable(getattr(self, "squat", None)) and self._is_live_pose())
        squat_h = float(self.safety.get("low_grasp_squat_height_m", .72))
        yaw_at_reloc = None

        def do_squat():
            nonlocal plan, pre, grasp, lift, center, table_z, floor, initial_floor
            result = self.squat(height_m=squat_h)
            if not result.get("ok"):
                return result
            self._squatted_for_pick = True
            # Keep the same table clearance until the settled head frame refines the plan.
            dz = max(0., .785 - squat_h)
            plan = _shift_plan_z(plan, dz)
            pre, grasp, lift = (_xyz(plan[k]) for k in ("pre_grasp_xyz", "grasp_xyz", "lift_xyz"))
            center = (_xyz(center) + [0, 0, dz]).tolist()
            ready[2] += dz
            if table_z is not None:
                table_z += dz
            floor = plan["min_z_pelvis"]
            initial_floor = floor if floor is not None and start[2] >= floor else None
            return result

        def relocalize():
            nonlocal plan, grasp, lift, center, table_z, floor, remaining, obj, yaw_at_reloc
            # A retry can acquire RGB-D even if the first attempt had only XYZ.
            if not enable_relocalize and not _has_head_rgbd(self.cameras.get_latest()):
                return dict(ok=True, relocalized=False, relocalize_status="unavailable")
            settle = self._wait_settled(side, timeout_s=1.5)
            report = dict(ok=False, relocalized=False, settle=settle)
            if not settle["ok"]:
                return dict(report, error=settle["error"])
            found = self._locate_at_pregrasp(center, hint, backend)
            report.update(pose_image_skew_ms=found.get("pose_image_skew_ms"), sync_ok=found.get("sync_ok"))
            if not found["ok"]:
                error = found.get("error", "Head localization failed")
                occluded = (found.get("occluded") or "occlu" in error.lower()
                            or error.startswith(("NO_COLOR_MATCH", "EMPTY_MASK")))
                if not occluded or found.get("sync_ok") is False or "DEPTH" in error.upper():
                    return dict(report, error=error)
                report.update(occluded=True, warning=error)
                unsafe = self._validate_relocalized_plan(side, plan, table_z)
                if unsafe:
                    return dict(report, error=unsafe)
                return dict(report, ok=True, relocalize_status="occluded_fallback")

            detected = found["object_3d"]
            new_center = _xyz(detected["center_xyz_m"])
            drift = new_center - center
            distance = float(np.linalg.norm(drift))
            report.update(pelvis_drift_reloc_m=distance, drift_vec_m=drift.tolist())
            if distance > .15:
                return dict(report, error="Re-localization drift exceeded 150 mm safety limit")
            if not np.array_equal(new_center, clamp_palm(side, new_center, self.safety)):
                return dict(report, error="Re-localized target outside workspace")
            new_table = detected.get("table_z_m")
            if new_table is None:
                new_table = table_z
            # Keep the primitive whose opposition was already set by pre_shape.
            obj = dict(obj, **detected)
            updated = compute_pregrasp_pose(side, obj, name, self.cfg,
                                            lift_m=lift_m, table_z=new_table)
            new_grasp, new_lift = _xyz(updated["grasp_xyz"]), _xyz(updated["lift_xyz"])
            new_remaining = new_lift[2] - new_grasp[2] - trial
            if new_remaining <= 0 or np.linalg.norm(updated["pre_grasp_xyz"] - new_grasp) < .06:
                return dict(report, error="Insufficient approach or lift clearance")
            unsafe = self._validate_relocalized_plan(side, updated, new_table)
            if unsafe:
                return dict(report, error=unsafe)
            plan, center, table_z = updated, new_center.tolist(), new_table
            grasp, lift, remaining, floor = new_grasp, new_lift, new_remaining, plan["min_z_pelvis"]
            opts.update(target_rot=plan["target_rot"], palm_mode=plan["palm_mode"])
            if self._is_live_pose():
                yaw_at_reloc = float(self._state().get("yaw_rel_init_rad", 0.0))
            return dict(report, ok=True, relocalized=True, relocalize_status="updated",
                        updated_center_xyz=center, updated_table_z_m=table_z,
                        updated_grasp_xyz=grasp.tolist(), updated_lift_xyz=lift.tolist())

        def close():
            nonlocal grasp_rot
            self._set_arm_state(side, grasp_phase="CLOSING")
            result = self._hand_call(self.hands.set_primitive, side, name, progress=1., force_scale=force_scale,
                                     idle_pose=plan["preshape_idle_pose"])
            if result.get("ok"):
                self._set_arm_state(side, grasp_phase="CLOSED_ON_SUPPORT", support_confirmed=True)
                _, grasp_rot = self._palm(side)
            return result

        def approach():
            nonlocal grasp, lift, floor
            guard = nullcontext()
            if tabletop and (table_z is not None or plan["obj_geom"] is not None):
                guard = self.kin.guard_hand_approach(side, plan["preshape_pos_1000"], table_z,
                                                     plan["obj_geom"])
            with guard:
                def reach_grasp():
                    return self.move_arm(side, xyz=grasp, linear=plan["obj_geom"] is None,
                                         min_z_pelvis=floor, **opts)

                result = reach_grasp()
                # A lateral change can put the thumb across the target on the direct arc.
                # check_path rejects that arc before dispatch. Route via the new pre-grasp.
                if (not result["ok"] and result.get("error", "").startswith("Target penetration")
                        and not np.allclose(pre, plan["pre_grasp_xyz"])):
                    via = self.move_arm(side, xyz=plan["pre_grasp_xyz"], min_z_pelvis=floor, **opts)
                    if not via["ok"]:
                        return via
                    result = dict(reach_grasp(), via_pre_grasp=via)
                elif (not result["ok"] and str(result.get("error", "")).startswith("Unsafe table clearance")
                      and tabletop and plan["palm_mode"] == "side_envelope" and self._is_live_pose()):
                    bump = .008
                    extent = obj.get("extent_xyz_m")
                    if extent is None or grasp[2] + bump <= _xyz(center)[2] + float(extent[2]) / 2. - .025:
                        grasp = grasp + np.array([0., 0., bump])
                        lift = lift + np.array([0., 0., bump])
                        if floor is not None:
                            floor = floor + bump
                        result = dict(reach_grasp(), table_clearance_bump_m=bump)
            # Express the stationary grasp pocket in the new pelvis heading before trim.
            if result["ok"] and yaw_at_reloc is not None and self._is_live_pose():
                cur_yaw = float(self._state().get("yaw_rel_init_rad", yaw_at_reloc))
                dyaw = wrap_angle(cur_yaw - yaw_at_reloc)
                if .005 < abs(dyaw) <= .15:
                    c, s = math.cos(-dyaw), math.sin(-dyaw)
                    x, y, z = grasp
                    grasp = np.array([c * x - s * y, s * x + c * y, z])
                    result = dict(result, approach_yaw_comp_deg=round(math.degrees(dyaw), 3))

            # Integral compliance trim intentionally commands past the virtual grasp
            # pocket to cancel SONIC steady-state lag; _fk_trim enforces true table_z
            # on the physical hand while shifting the virtual command guard by lag_z.
            if result["ok"] and enable_fk_trim:
                trim_guard = (self.kin.guard_hand_approach(side, plan["preshape_pos_1000"], table_z, None)
                              if tabletop and table_z is not None else nullcontext())
                with trim_guard:
                    trim = self._fk_trim(side, grasp, floor, target_rot=np.array(plan["target_rot"]),
                                         table_z=table_z, obj_geom=None,
                                         hand_q6_1000=plan["preshape_pos_1000"])
                result["fk_trim"] = trim
                if not trim["ok"]:
                    return dict(result, ok=False, error=trim.get("error", "FK trim failed"))
            if result["ok"] and not enable_wrist_align and self._is_live_pose():
                measured, _ = self._palm(side)
                dx, dy, dz = (grasp - _xyz(measured)).tolist()
                xy_error = math.hypot(dx, dy)
                if xy_error > .022 or abs(dz) > .018:
                    return dict(result, ok=False, error_code="APPROACH_TRACKING_SHORTFALL",
                                error=f"APPROACH_TRACKING_SHORTFALL: XY {xy_error:.4f} m, Z {dz:.4f} m",
                                palm_err_m=[dx, dy, dz])
            return result

        def align():
            return self.wrist_align(side, target_color, target_prompt, center, backend=backend,
                                    table_z=table_z, min_z_pelvis=floor,
                                    desired_obj_in_palm_m=plan["desired_obj_in_palm_m"],
                                    obj_geom=plan["obj_geom"], hand_q6_1000=plan["preshape_pos_1000"])

        def object_diameter():
            extent = obj.get("extent_xyz_m")
            return float(max(extent[:2])) if extent is not None else None

        def hold():
            baseline.update(self._tactile(side, name, 3., obj_diameter_m=object_diameter()))
            return baseline.copy()

        def lift_hand(distance, *, final=False):
            self._begin_lift(side)
            # Preserve any lateral and vertical corrections throughout lift.
            corrected, _ = self._commanded_palm(side)
            lift_opts = opts
            if final and tabletop:
                lift_opts = dict(opts, target_rot=_waypoint_rotation(plan, "lift_xyz"))
            return self.move_arm(side, xyz=corrected + [0., 0., distance], linear=True,
                                 min_z_pelvis=floor, **lift_opts)

        def verify():
            return self.verify_grasp(side, name, 0., self.cfg["grasp_verify"]["hold_check_s"],
                                     obj_diameter_m=object_diameter(), _baseline=baseline)

        def verify_trial():
            result = verify()
            if result["ok"]:
                # Require fresh samples after the second motion as well.
                baseline.update(result)
            return result

        def open_hand(allow_force=False):
            result = self._open_hand(side, allow_force=allow_force)
            if result.get("ok"):
                self._set_arm_state(side, grasp_phase="PRE_GRASP", holding_confidence="NONE",
                                    support_confirmed=True, object_info=None)
            return result

        def retreat():
            # Reverse the approach to the latest pre-grasp without repeating squat or raise.
            nonlocal pre
            pre = _xyz(plan["pre_grasp_xyz"])
            guard = nullcontext()
            if table_z is not None:
                retreat_table_z = table_z
                if self._is_live_pose():
                    retreat_table_z -= float(np.clip(
                        self._palm(side)[0][2] - self._commanded_palm(side)[0][2], 0., .014))
                guard = self.kin.guard_hand_approach(side, PRIMITIVE_SPECS["open"]["preshape_pos"],
                                                     retreat_table_z, None)
            with guard:
                return self.move_arm(side, xyz=pre, linear=True, min_z_pelvis=floor, **opts)

        initial = [("open", lambda: open_hand(force_open))]
        if use_squat:
            initial.append(("squat", do_squat))
        initial.extend([
            ("raise", lambda: self.move_arm(side, xyz=ready, min_z_pelvis=initial_floor, **opts)),
            ("pre_grasp", lambda: self.move_arm(side, xyz=pre, linear=True, min_z_pelvis=floor, **opts)),
        ])
        retry = [("open", open_hand), ("retreat", retreat)]
        if tabletop:
            shape = ("pre_shape", lambda: self._pre_shape(side, plan))
            initial.append(shape)
            retry.append(shape)
        if enable_relocalize:
            initial.append(("relocalize", relocalize))
        if enable_relocalize or auto_relocalize:
            retry.append(("relocalize", relocalize))
        stages = [("approach", approach)]
        if enable_wrist_align:
            stages.append(("wrist_align", align))
        stages.extend([("close", close), ("hold", hold)])
        if trial:
            stages.extend([("trial_lift", lambda: lift_hand(trial)), ("verify_trial", verify_trial)])
        stages.extend([("lift", lambda: lift_hand(remaining, final=True)), ("verify_hold", verify)])
        with self._arm_lock():
            if _action_id is None:
                self._next_action_id += 1
                _action_id = self._next_action_id
            arm = self._arm_state[side]
            arm.update(action_id=_action_id, epoch=arm["epoch"] + 1)
        retries = []
        result = self._sequence(initial + stages)
        while not result["ok"] and len(retries) < max_retries:
            st = self._get_arm_state(side)
            if (result.get("failed_stage") not in ("approach", "hold")
                    or st["grasp_phase"] not in ("PRE_GRASP", "CLOSED_ON_SUPPORT")
                    or not st["support_confirmed"]):
                break
            retries.append(dict(failed_stage=result["failed_stage"], grasp_phase=st["grasp_phase"],
                                error=result.get("error"), stages=result["stages"]))
            baseline.clear()
            result = self._sequence(retry + stages)
        result.update(retry_count=len(retries), retries=retries)
        if use_squat and getattr(self, "_squatted_for_pick", False):
            result.update(squat_assist=True, squat_height_m=squat_h)
        lift_clamped = None
        for stage in result["stages"]:
            if stage["stage"] == "relocalize":
                result["relocalize"] = stage["result"]
            elif stage["stage"] == "lift":
                lift_clamped = stage["result"].get("clamped_xyz")
        if self._get_arm_state(side)["grasp_phase"] == "TRIAL_LIFT":
            self._finish_lift(side, result["ok"])
        st = self._get_arm_state(side)
        if result["ok"] and st["grasp_phase"] == "LIFTED_HOLDING":
            extent = obj.get("extent_xyz_m")
            bottom = float(table_z) if table_z is not None else None
            if bottom is None and extent is not None:
                bottom = float(center[2]) - float(extent[2]) / 2
            # Undo both lift motions, retaining any FK trim and wrist nudges.
            grasp_palm = grasp if lift_clamped is None else _xyz(lift_clamped) - [0, 0, trial + remaining]
            if grasp_rot is None:
                grasp_rot = plan["target_rot"]
            pre_offset = _xyz(plan["pre_grasp_xyz"]) - _xyz(plan["grasp_xyz"])
            local = _palm_base_rotation(side, grasp_rot).T @ pre_offset
            norm = np.linalg.norm(local)
            backoff_dir = (local / norm).tolist() if norm > 1e-4 else [-1., 0., 0.]
            held = dict(primitive=name, extent_xyz_m=_xyz(extent).tolist() if extent is not None else None,
                        table_z_m=float(table_z) if table_z is not None else None,
                        obj_bottom_to_palm_z_m=float(grasp_palm[2] - bottom) if bottom is not None else None,
                        obj_center_in_palm_local_m=plan["desired_obj_in_palm_m"],
                        palm_rot_at_grasp=np.asarray(grasp_rot).tolist(),
                        backoff_dir_palm_local=backoff_dir,
                        palm_xy_offset_from_obj_m=(grasp_palm[:2] - np.asarray(center, float)[:2]).tolist())
            self._set_arm_state(side, object_info=held)
            result["held_object"] = held
            if use_squat:
                self._restore_pick_height(result)
        return dict(result, plan=plan, action_id=_action_id, execution_granted=True,
                    epoch=st["epoch"], grasp_phase=st["grasp_phase"])

    def _restore_pick_height(self, result):
        # A failed stand must not erase the confirmed grasp or prevent a later recovery.
        stand = self._sequence([("stand", lambda: self.squat(height_m=None))])
        result["stages"].extend(stand["stages"])
        if stand["ok"]:
            self._squatted_for_pick = False
        else:
            result.update(ok=False, failed_stage="stand", error=stand["error"])

    def safe_recover(self, side, retract_z_m=.10, retract_x_m=-.06, go_home=False,
                     action_id=None, epoch=None, allow_open=None, force_open=False):
        result = super().safe_recover(side, retract_z_m, retract_x_m, go_home,
                                      action_id, epoch, allow_open, force_open)
        if result["ok"] and getattr(self, "_squatted_for_pick", False):
            self._restore_pick_height(result)
        return result

    def _verify_release(self, side):
        deadline = time.monotonic() + .8
        while True:
            state = self._hand_call(self.hands.get_state)
            status = state.get("primitive_status", {}).get(side, {})
            stage = status.get("stage")
            pos = state.get(side + "_pos_1000", [])
            touch = state.get(side + "_touch_net", status.get("net_normal"))
            opened = (stage in ("IDLE", "DISARMED", "OPEN")
                      or (len(pos) == 6 and all(v <= 220 for v in pos[2:6])))
            clear = touch is None or all(v < 4. for v in touch)
            if opened and clear:
                return dict(ok=True, stage=stage, pos_1000=pos, touch_net=touch)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return dict(ok=False, error="Release verification failed", stage=stage,
                            pos_1000=pos, touch_net=touch)
            self._wait(min(.05, remaining))

    def place_on(self, side, target_xyz, table_z=None, hover_m=.10, release_clearance_m=.05,
                 force_open=False, *, verify_release=False):
        st = self._get_arm_state(side)
        if st["grasp_phase"] in ("IDLE", "RELEASED") and not force_open:
            return dict(ok=False, failed_stage="precheck", error="No object held in this arm", stages=[])
        support = _xyz(target_xyz).copy()
        if not np.isfinite([hover_m, release_clearance_m]).all() or hover_m <= 0 or release_clearance_m < 0:
            raise ValueError("Invalid placement clearances")
        floor = None if table_z is None else float(table_z) + float(release_clearance_m)
        # Use the commanded orientation so SONIC wrist droop does not compound during placement.
        _, rot = self._commanded_palm(side)
        held = st.get("object_info")
        goal = support.copy()
        source = "caller_palm_xyz"
        if isinstance(held, dict) and held.get("obj_bottom_to_palm_z_m") is not None:
            # Rotate the pocket with the current wrist. Height is relative to gravity.
            center_offset = _palm_base_rotation(side, rot) @ _xyz(held["obj_center_in_palm_local_m"])
            goal[:2] -= center_offset[:2]
            goal[2] += float(held["obj_bottom_to_palm_z_m"]) + .008
            source = "server_held_object"
        if isinstance(held, dict) and held.get("extent_xyz_m") is not None:
            ext = held["extent_xyz_m"]
            tilt_margin = min(.010, .15 * max(float(ext[0]), float(ext[1])) / 2.)
            goal[2] += tilt_margin
        goal = clamp_palm(side, goal, self.safety, floor)
        above = clamp_palm(side, goal + [0, 0, hover_m], self.safety, floor)
        if above[2] <= goal[2]:
            raise ValueError("Insufficient hover clearance")

        def move(xyz):
            return self.move_arm(side, xyz=xyz, palm_mode="custom_rot", target_rot=rot,
                                 linear=True, allow_waist=True, min_z_pelvis=floor)

        def lower():
            result = move(goal)
            if result["ok"] and self._is_live_pose():
                # Record residual sway without failing a completed descent.
                result = dict(result, settle=self._wait_settled(side, timeout_s=1.))
            return result

        def release():
            self._set_arm_state(side, support_confirmed=True)
            return self._release_hand(side, allow_force=force_open)

        def move_above():
            # A placement may start from a grasp still resting on the table.
            # Moving above the target invalidates that earlier support.
            st = self._get_arm_state(side)
            if st["support_confirmed"] and st["grasp_phase"] not in ("IDLE", "RELEASED", "PRE_GRASP"):
                self._finish_lift(side, confirmed=False)
            return move(above)

        stages = [("above", move_above), ("lower", lower), ("release", release)]
        if verify_release:
            stages.append(("verify_release", lambda: self._verify_release(side)))
        if isinstance(held, dict):
            backoff_local = np.asarray(held.get("backoff_dir_palm_local", [-1., 0., 0.]), dtype=float)
            delta = .045 * (_palm_base_rotation(side, rot) @ backoff_local) + np.array([0., 0., .015])
            backoff = clamp_palm(side, goal + delta, self.safety, floor)
            stages.append(("backoff", lambda: move(backoff)))
        stages.append(("retract", lambda: move(above)))
        return dict(self._sequence(stages), transform_source=source, computed_release_xyz=goal.tolist(),
                    support_point_xyz=support.tolist())

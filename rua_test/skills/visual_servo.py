"""Wrist RGB visual feedback in the gravity-leveled pelvis frame."""
import math
import time
from contextlib import nullcontext
from itertools import product
from numbers import Real

import cv2
import numpy as np

from rua_test.core.kinematics_ik import clamp_palm, palm_bounds

_HUES = {"blue": (96, 132), "green": (40, 85), "red": (-12, 11),
         "purple": (133, 165), "yellow": (20, 36), "orange": (7, 19)}
_CENTER = np.array([319.5, 239.5])


def _project(point, origin, rotation, focal):
    optical = rotation.T @ (point - origin)
    if optical[2] <= 0:
        raise ValueError("Target behind wrist camera")
    return _CENTER + focal * optical[:2] / optical[2], float(optical[2])


def _visible_edge_center(geom, target, origin, rotation, focal, projected, bounds):
    """Estimate the center when the hand hides one side of a known solid.

    Require three measured silhouette edges within two pixels of the model
    and the fourth inside it. Otherwise keep the ordinary mask centroid.
    """
    shape, size = geom["type"], geom["size"]
    if shape == "sphere":
        radius, = size
        x, y, z = rotation.T @ (target - origin)
        if z <= radius:
            return None
        # Tangent rays to the sphere in each optical coordinate plane.
        xy = np.array([x, y])
        tangent = radius * np.sqrt(xy**2 + z**2 - radius**2)
        edges = np.array([xy*z - tangent, xy*z + tangent]) / (z**2 - radius**2)
    else:
        if shape == "box":
            vertices = np.array(list(product((-1, 1), repeat=3))) * size
        elif shape == "cylinder":
            radius, half_height = size
            theta = np.linspace(0, 2*np.pi, 128, endpoint=False)
            rim = radius * np.column_stack((np.cos(theta), np.sin(theta)))
            vertices = np.vstack([np.column_stack((rim, np.full(len(rim), h)))
                                  for h in (-half_height, half_height)])
        else:
            return None
        optical = (target + vertices - origin) @ rotation
        if np.any(optical[:, 2] <= 0):
            return None
        rays = optical[:, :2] / optical[:, 2:]
        edges = np.array([rays.min(axis=0), rays.max(axis=0)])
    residual = bounds - (_CENTER + focal * edges)
    visible = np.abs(residual) <= 2.
    if visible.sum() < 3 or np.any(residual[0] < -2.) or np.any(residual[1] > 2.):
        return None
    return projected + np.sum(residual * visible, axis=0) / visible.sum(axis=0)


def _color_mask(image, color, seed):
    hue, sat, val = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2HSV))
    if color:
        lo, hi = _HUES[color]
        is_blue = color == "blue"
    else:
        u, v = seed
        if sat[v, u] < 70 or val[v, u] < 35:
            raise ValueError("No saturated color at wrist prompt")
        lo, hi = int(hue[v, u]) - 10, int(hue[v, u]) + 10
        is_blue = 96 <= hue[v, u] <= 132
    # Match the head detector's blue saturation cut to reject the blue-gray bench.
    min_sat = 165 if is_blue else 100
    mask = ((hue.astype(int) - lo) % 180 <= hi - lo) & (sat >= min_sat) & (val >= 35)
    count, labels, stats, centers = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    candidates = [i for i in range(1, count) if stats[i, -1] >= 120]
    if not candidates:
        raise ValueError("No matching wrist contour")
    if seed is not None:
        hit = labels[seed[1], seed[0]]
        if hit in candidates:
            return labels == hit
        best = min(candidates, key=lambda i: np.linalg.norm(centers[i] - seed))
    else:
        best = max(candidates, key=lambda i: stats[i, -1])
    return labels == best


def _prompt(target_color, target_prompt):
    if target_color:
        color = target_color.lower()
        if color not in _HUES:
            raise ValueError("Unsupported wrist color")
        return color, None
    if isinstance(target_prompt, str):
        words = target_prompt.lower().split()
        color = next((c for c in _HUES if c in words), None)
        if not color:
            raise ValueError("Use a color phrase or a wrist point prompt")
        return color, None
    if isinstance(target_prompt, dict):
        target_prompt = target_prompt.get("point_uv")
    return None, target_prompt


def _pixel(uv):
    u, v = map(round, uv)
    if not (0 <= u < 640 and 0 <= v < 480):
        raise ValueError("Prompt outside wrist image")
    return u, v


def _unexpected_contact_detected(daemon, side, cfg):
    """Only fresh external contact before closure can stop visual alignment."""
    try:
        hstate = daemon.get_cached_hand_state()
    except Exception:
        return False
    if not isinstance(hstate, dict) or not hstate:
        return False
    get_age = getattr(daemon, "get_cached_hand_age_s", None)
    try:
        age = get_age() if callable(get_age) else None
    except (AttributeError, TypeError, ValueError):
        age = None
    if not isinstance(age, Real) or not math.isfinite(age):
        age = hstate.get("age_s")
        if age is None and isinstance(hstate.get("received_monotonic"), Real):
            age = time.monotonic() - hstate["received_monotonic"]
        if age is None and isinstance(hstate.get("timestamp"), Real):
            stamp = hstate["timestamp"]
            age = (time.time() if stamp >= 1e9 else time.monotonic()) - stamp
    max_age = float(cfg.get("max_contact_age_s", .4))
    if age is not None and (not isinstance(age, Real) or not 0 <= age <= max_age):
        return False
    status = (hstate.get("primitive_status") or {}).get(side)
    stage = status.get("stage") if isinstance(status, dict) else status
    if stage not in (None, "IDLE", "DISARMED", "PRE_SHAPE"):
        return False
    threshold = float(cfg.get("unexpected_contact_net", cfg.get("tactile_short_circuit_net", 6.0)))
    if not math.isfinite(threshold) or threshold <= 0:
        return False
    values = hstate.get(side + "_touch_net")
    return isinstance(values, (list, tuple, np.ndarray)) and any(
        isinstance(v, Real) and math.isfinite(v) and v >= threshold for v in values)


class VisualServo:
    def wrist_align(self, side, target_color=None, target_prompt=None, target_xyz_pelvis=None,
                    max_steps=3, max_step_m=.005, tol_px=28., backend="auto", *,
                    table_z=None, min_z_pelvis=None, desired_obj_in_palm_m=None,
                    obj_geom=None, hand_q6_1000=None):
        if (type(max_steps) is not int or max_steps < 0 or not math.isfinite(max_step_m)
                or max_step_m <= 0 or not math.isfinite(tol_px) or tol_px < 0):
            raise ValueError("Invalid wrist servo limits")
        if backend not in ("auto", "fallback", "color", "sam2_tiny"):
            raise ValueError("Unknown wrist backend")
        cfg = self.cfg["wrist_servo"]
        floor = (float(min_z_pelvis) if min_z_pelvis is not None else
                 (cfg["table_z"] if table_z is None else table_z) + cfg["clearance_m"])
        check_hand = hand_q6_1000 is not None and (table_z is not None or obj_geom is not None)
        offset = None
        if desired_obj_in_palm_m is not None:
            offset = np.asarray(desired_obj_in_palm_m, float)
            if offset.shape != (3,) or not np.isfinite(offset).all():
                raise ValueError("Expected three finite object coordinates in the palm frame")
            sign = 1 if side == "left" else -1
            mount = np.array([[0, 0, 1], [-sign, 0, 0], [0, -sign, 0]])
        palm_bounds(side, self.safety, floor)
        color, point = _prompt(target_color, target_prompt)
        target = None if target_xyz_pelvis is None else np.asarray(target_xyz_pelvis, float).reshape(3)
        if target is not None and not np.isfinite(target).all():
            raise ValueError("Non-finite wrist target")
        limit = float(cfg.get("max_step_m", .005))
        if not math.isfinite(limit) or limit <= 0:
            raise ValueError("Invalid configured wrist step limit")
        limit, steps = min(.005, limit, max_step_m), min(3, max_steps)
        report = dict(ok=False, aligned=False, steps_taken=0, initial_err_px=None,
                      final_err_px=None, applied_nudges_m=[], used_fallback=False, observations=[])
        last_stamp = None
        for i in range(steps + 1):
            state = self._state()
            if _unexpected_contact_detected(self, side, cfg):
                return dict(report, error="CONTACT_UNVERIFIED", contact_stop=True)
            frames = self.cameras.get_latest()
            image = frames.get(side + "_wrist_bgr")
            stamp = frames.get("timestamp")
            if (image is None or image.shape != (480, 640, 3)
                    or frames.get("age_s", 0) > cfg["max_frame_age_s"]
                    or (last_stamp is not None and stamp == last_stamp)):
                return dict(report, error="Missing, stale or invalid wrist frame")
            last_stamp = stamp
            palm, origin, rotation, focal = self.kin.wrist_projection(
                side, state["body_q"], state["base_quat"])
            if not np.array_equal(palm, clamp_palm(side, palm, self.safety, floor)):
                return dict(report, error="Palm outside workspace or below table clearance")
            table_gap = None
            if check_hand:
                clearance = self.kin.hand_geom_clearance(side, state["body_q"], state["base_quat"],
                                                         hand_q6_1000, table_z, obj_geom)
                table_gap = clearance["min_table_clearance_m"]
                if table_gap is not None and table_gap < 0:
                    return dict(report, error="Hand below table clearance")
            override = cfg["anchor_px"].get(side)
            expected = palm
            if offset is not None and override is None:
                fk = self.kin.get_fk_summary(state["body_q"], state["base_quat"])
                base_rot = np.asarray(fk[side + "_wrist_rot"], float) @ mount
                expected = palm + base_rot @ offset
            try:
                anchor, depth = _project(expected, origin, rotation, focal)
            except ValueError as exc:
                return dict(report, error=str(exc))
            if override is not None:
                _pixel(override)
                anchor = np.array(override, float)
            projected = None
            try:
                if target is not None:
                    try:
                        projected, depth = _project(target, origin, rotation, focal)
                    except ValueError:
                        if not color:
                            raise
                        projected = None
                seed = _pixel(point) if point is not None else None
                if projected is not None:
                    clipped = np.clip(projected, [0, 0], [639, 479])
                    if np.linalg.norm(projected - clipped) <= 1e-6:
                        seed = _pixel(projected)
                    elif color:
                        # 3D center projected beyond the wrist border while the
                        # object itself (e.g., tall bottle) remains in view.
                        seed = None
                    else:
                        seed = _pixel(projected)
                if not color and seed is None:
                    raise ValueError("Provide a wrist color, prompt or 3D target")
                mask = None
                if backend == "sam2_tiny" or (backend == "auto" and not color):
                    if seed is None:
                        ys, xs = np.where(_color_mask(image, color, None))
                        seed = _pixel([xs.mean(), ys.mean()])
                    mask = self.perception.wrist_mask(image, seed, self._cancel)
                used = "sam2_tiny"
                if mask is None:
                    mask = _color_mask(image, color, seed)
                    used = "color"
                    report["used_fallback"] = True
                ys, xs = np.where(mask)
                if len(xs) < 120:
                    raise ValueError("Insufficient wrist segmentation")
            except ValueError as exc:
                return dict(report, error=str(exc))
            centroid = np.array([xs.mean(), ys.mean()])
            uv = centroid.copy()
            if obj_geom is not None and offset is not None and projected is not None and seed is not None:
                bounds = np.array([[xs.min() - .5, ys.min() - .5], [xs.max() + .5, ys.max() + .5]])
                center = _visible_edge_center(obj_geom, target, origin, rotation, focal, projected, bounds)
                if center is not None:
                    uv = center
            # If the object extends past either image border along an axis
            # (e.g., a tall bottle close to the wide-angle wrist camera), its
            # 2D mask centroid is truncated on that axis. Preserve the 3D prior.
            clipped_axes, full_span = [], 0
            for axis, pixels in enumerate((xs, ys)):
                span_max = image.shape[1-axis] - 1
                touches_lo, touches_hi = pixels.min() == 0, pixels.max() == span_max
                if touches_lo or touches_hi:
                    clipped_axes.append(axis)
                    spans_axis = touches_lo and touches_hi
                    if spans_axis:
                        full_span += 1
                    if projected is not None and (spans_axis or 0 <= projected[axis] <= span_max):
                        uv[axis] = projected[axis]
            err = uv - anchor
            norm = float(np.linalg.norm(err))
            depth = float(np.clip(depth, .06, .25))
            report["observations"].append(dict(uv=uv.tolist(), reference_px=anchor.tolist(),
                                                clipped_axes=clipped_axes, centroid_px=centroid.tolist(),
                                                error_px=err.tolist(), depth_m=depth, backend=used))
            if clipped_axes and projected is None:
                return dict(report, error="Wrist target border-clipped without 3D prior")
            if full_span == 2:
                return dict(report, error="Wrist target spans both image axes")
            if _unexpected_contact_detected(self, side, cfg):
                return dict(report, error="CONTACT_UNVERIFIED", contact_stop=True)
            if not i:
                report["initial_err_px"] = norm
            report["final_err_px"] = norm
            if norm <= tol_px:
                return dict(report, ok=True, aligned=True)
            if i == steps:
                break
            # For fixed orientation and optical depth Z, translating the
            # camera by t changes uv by -(f/Z) R[:, :2]^T t.
            delta = rotation[:, :2] @ err * (depth / focal)
            dnorm = float(np.linalg.norm(delta))
            if dnorm > limit:
                delta *= limit / dnorm
            delta = clamp_palm(side, palm + delta, self.safety, floor) - palm
            # A fixed-orientation translation shifts every hand vertex by dz.
            # The approach guard additionally checks the actual swept IK path.
            if (not 1e-6 <= np.linalg.norm(delta) <= limit + 1e-9
                    or (table_gap is not None and table_gap + delta[2] < 0)):
                return dict(report, error="Wrist correction blocked by workspace or table")
            self._state()
            guard = (self.kin.guard_hand_approach(side, hand_q6_1000, table_z, obj_geom)
                     if check_hand else nullcontext())
            with guard:
                move = self.nudge_hand(side, *delta, min_z_pelvis=floor, relative_to_command=True)
            if not move.get("ok"):
                return dict(report, error=move.get("error", "Wrist nudge failed"))
            report["applied_nudges_m"].append(move.get("command_delta_m", delta.tolist()))
            report["steps_taken"] += 1
            if point is not None:
                point = anchor
        return dict(report, error="Wrist alignment did not converge")

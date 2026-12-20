"""Wrist RGB visual feedback in the gravity-leveled pelvis frame."""
import math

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


def _tactile_contact_detected(daemon, side, cfg):
    """Return True if the open hand already feels external contact against the target."""
    getter = getattr(daemon, "get_cached_hand_state", None)
    if getter is None:
        return False
    try:
        hstate = getter()
    except Exception:
        return False
    if not isinstance(hstate, dict) or not hstate:
        return False
    pstatus = (hstate.get("primitive_status") or {}).get(side)
    if isinstance(pstatus, dict) and pstatus.get("stage") not in (None, "IDLE", "DISARMED"):
        return False
    thresh_n = float(cfg.get("tactile_short_circuit_N", 0.12))
    thresh_net = float(cfg.get("tactile_short_circuit_net", 6.0))
    if thresh_n <= 0 and thresh_net <= 0:
        return False
    touch_unit = hstate.get("touch_unit")
    if touch_unit == "N":
        vals = hstate.get(side + "_touch")
        if isinstance(vals, (list, tuple)) and any(isinstance(v, (int, float)) and v >= thresh_n for v in vals):
            return True
    vals_net = hstate.get(side + "_touch_net")
    if isinstance(vals_net, (list, tuple)) and any(isinstance(v, (int, float)) and v >= thresh_net for v in vals_net):
        return True
    return False


class VisualServo:
    def wrist_align(self, side, target_color=None, target_prompt=None, target_xyz_pelvis=None,
                    max_steps=3, max_step_m=.03, tol_px=28., backend="auto", *,
                    table_z=None, min_z_pelvis=None):
        if (type(max_steps) is not int or max_steps < 0 or not math.isfinite(max_step_m)
                or max_step_m <= 0 or not math.isfinite(tol_px) or tol_px < 0):
            raise ValueError("Invalid wrist servo limits")
        if backend not in ("auto", "fallback", "color", "sam2_tiny"):
            raise ValueError("Unknown wrist backend")
        cfg = self.cfg["wrist_servo"]
        floor = (cfg["table_z"] if table_z is None else table_z) + cfg["clearance_m"]
        if min_z_pelvis is not None:
            floor = max(floor, min_z_pelvis)
        palm_bounds(side, self.safety, floor)
        color, point = _prompt(target_color, target_prompt)
        target = None if target_xyz_pelvis is None else np.asarray(target_xyz_pelvis, float).reshape(3)
        if target is not None and not np.isfinite(target).all():
            raise ValueError("Non-finite wrist target")
        limit, steps = min(.03, max_step_m), min(3, max_steps)
        report = dict(ok=False, aligned=False, steps_taken=0, initial_err_px=None,
                      final_err_px=None, applied_nudges_m=[], used_fallback=False, observations=[])
        last_stamp = None
        for i in range(steps + 1):
            state = self._state()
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
            if _tactile_contact_detected(self, side, cfg):
                return dict(report, ok=True, aligned=True, tactile_contact_short_circuit=True)
            anchor, depth = _project(palm, origin, rotation, focal)
            override = cfg["anchor_px"].get(side)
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
            uv = np.array([xs.mean(), ys.mean()])
            # If the object extends past either image border along an axis
            # (e.g., a tall bottle close to the wide-angle wrist camera), its
            # 2D mask centroid is truncated on that axis. Preserve the 3D prior.
            unobservable, full_span = [], 0
            for axis, pixels in enumerate((xs, ys)):
                span_max = image.shape[1-axis] - 1
                touches_lo, touches_hi = (pixels.min() == 0), (pixels.max() == span_max)
                if touches_lo and touches_hi:
                    full_span += 1
                    unobservable.append(axis)
                    uv[axis] = projected[axis] if projected is not None else anchor[axis]
                elif touches_lo or touches_hi:
                    # Single-border clipping (e.g., tall bottle extending past one edge):
                    # if the 3D prior lies inside the frame, trust it; if no prior exists,
                    # hold the anchor on that axis; if the 3D prior is itself past the
                    # border, keep the mask centroid so the hand still moves toward it.
                    if projected is None:
                        unobservable.append(axis)
                        uv[axis] = anchor[axis]
                    elif 0 <= projected[axis] <= span_max:
                        unobservable.append(axis)
                        uv[axis] = projected[axis]
            if full_span == 2 or (len(unobservable) == 2 and projected is None):
                return dict(report, error="Wrist target spans both image axes")
            err = uv - anchor
            norm = float(np.linalg.norm(err))
            depth = float(np.clip(depth, .06, .25))
            report["observations"].append(dict(uv=uv.tolist(), reference_px=anchor.tolist(),
                                                clipped_axes=unobservable,
                                                error_px=err.tolist(), depth_m=depth, backend=used))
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
            delta = clamp_palm(side, palm + np.clip(delta, -limit, limit), self.safety, floor) - palm
            if np.max(np.abs(delta)) > limit + 1e-9 or np.linalg.norm(delta) < 1e-6:
                return dict(report, error="Wrist correction blocked by workspace or table")
            self._state()
            move = self.nudge_hand(side, *delta, min_z_pelvis=floor, relative_to_command=True)
            if not move.get("ok"):
                return dict(report, error=move.get("error", "Wrist nudge failed"))
            report["applied_nudges_m"].append(move.get("command_delta_m", delta.tolist()))
            report["steps_taken"] += 1
            if point is not None:
                point = anchor
        return dict(report, error="Wrist alignment did not converge")

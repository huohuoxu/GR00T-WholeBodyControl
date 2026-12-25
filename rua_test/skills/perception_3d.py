"""Prompted RGB-D perception. Native pixels, aligned Z16 millimeters, pelvis-level meters."""
from __future__ import annotations

import base64
from contextlib import nullcontext
import os
from pathlib import Path
import sys
from time import perf_counter, time_ns

import cv2
import numpy as np

from rua_test.core.kinematics_ik import G1KinematicsIK

RUNTIME = Path(__file__).resolve().parents[1] / "runtime"
TEXT_ERROR = "TEXT_DETECTOR_UNAVAILABLE: pass point_uv or bbox_xyxy from VLM/Skydive"
COLOR_HSV_RANGES = {
    "yellow": [((20, 160, 80), (36, 255, 255))],
    "orange": [((7, 155, 80), (19, 255, 255))],
    "cardboard": [((10, 55, 50), (26, 155, 235))],
    "red": [((0, 110, 70), (11, 255, 255)), ((168, 110, 70), (180, 255, 255))],
    "blue": [((100, 165, 60), (132, 255, 255))],
    "purple": [((133, 70, 60), (160, 255, 255))],
    "green": [((40, 90, 60), (85, 255, 255))],
}


def _valid_depth(depth, cfg, allow_empty=False):
    if not isinstance(depth, np.ndarray) or depth.ndim != 2 or depth.dtype != np.uint16:
        raise ValueError("DEPTH_UNAVAILABLE: aligned uint16 head depth in mm required")
    valid = (depth >= cfg.get("depth_min_m", .15) * 1000) & (depth <= cfg.get("depth_max_m", 2.5) * 1000)
    if not allow_empty and not valid.any():
        raise ValueError("NO_VALID_DEPTH: check camera alignment and depth range")
    return valid


def color_mask(hsv, color):
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for lower, upper in COLOR_HSV_RANGES[color]:
        mask |= cv2.inRange(hsv, lower, upper)
    return mask


def _color_box(image, prompt, foreground=None):
    color = "cardboard" if prompt in ("brown", "cardboard box") else prompt
    if color not in COLOR_HSV_RANGES:
        raise ValueError(TEXT_ERROR)
    selected = color_mask(cv2.cvtColor(image, cv2.COLOR_BGR2HSV), color)
    if foreground is not None:
        selected &= foreground
    contours, _ = cv2.findContours(selected, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours or max(map(cv2.contourArea, contours)) < 16:
        raise ValueError(f"NO_COLOR_MATCH: {prompt}")
    x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
    return x, y, x + w - 1, y + h - 1


def _color_seed_and_box(image, prompt, depth_mm, valid, foreground=None):
    color = "cardboard" if prompt in ("brown", "cardboard box") else prompt
    if color not in COLOR_HSV_RANGES:
        raise ValueError(TEXT_ERROR)
    selected = color_mask(cv2.cvtColor(image, cv2.COLOR_BGR2HSV), color)
    if foreground is not None:
        selected &= foreground
    contours, _ = cv2.findContours(selected, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours or max(map(cv2.contourArea, contours)) < 16:
        raise ValueError(f"NO_COLOR_MATCH: {prompt}")
    contour = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(contour)
    raw_box = (x, y, x + w - 1, y + h - 1)
    cmask = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(cmask, [contour], -1, 1, thickness=-1, offset=(-x, -y))
    rs, cs = np.nonzero((cmask > 0) & valid[y:y + h, x:x + w])
    if len(rs) > 0:
        dvals = depth_mm[y + rs, x + cs].astype(float)
        dmed = float(np.median(dvals))
        mad = float(np.median(np.abs(dvals - dmed)))
        keep = np.abs(dvals - dmed) <= max(12.0, 2.5 * mad)
        if np.any(keep):
            rs, cs = rs[keep], cs[keep]
        mr, mc = float(np.mean(rs)), float(np.mean(cs))
        i = int(np.argmin((rs - mr) ** 2 + (cs - mc) ** 2))
        seed = (int(x + cs[i]), int(y + rs[i]))
    else:
        seed = None
    return seed, raw_box


def _pixel(pair, w, h):
    u, v = pair
    if not (0 <= u <= w - 1 and 0 <= v <= h - 1):
        raise ValueError("Prompt outside image")
    return round(u), round(v)


class SegmenterBackend:
    """One mutable predictor per worker. No torch import for depth_flood."""

    def __init__(self, config=None, text_detector=None, *, isolated=False):
        self.isolated = isolated
        self.cfg = config or {}
        self.device = self.cfg.get("sam2_device", "cuda")
        self.text_detector = text_detector
        self.predictor = None
        self.status = "unloaded"
        if not self.cfg.get("lazy_load", True) and self.cfg.get("backend") != "fallback":
            self.load()

    def load(self):
        if self.predictor is not None:
            return True
        try:
            checkpoint = Path(self.cfg.get("sam2_checkpoint", RUNTIME / "models/sam2.1_hiera_tiny.pt"))
            if not checkpoint.is_file():
                raise FileNotFoundError(checkpoint)
            if self.isolated and self.device == "cpu":
                # SAM's video modules otherwise initialize CUDA even on CPU.
                os.environ["CUDA_VISIBLE_DEVICES"] = ""
            import torch
            if self.isolated:
                torch.set_num_threads(3)
            if self.device == "cuda":
                if not torch.cuda.is_available():
                    raise RuntimeError("CUDA unavailable")
                if self.isolated:
                    # Reserve space for the context and CUDA libraries outside the
                    # allocator. Only change process-wide settings in a dedicated job.
                    total = torch.cuda.get_device_properties(0).total_memory
                    torch.cuda.set_per_process_memory_fraction(min(1., 480 * 2**20 / total))
            deps = str(RUNTIME / "sam2_deps")
            if deps not in sys.path:
                sys.path.append(deps)
            from sam2.build_sam import build_sam2
            from sam2.sam2_image_predictor import SAM2ImagePredictor

            # Keep the native prompt/output grid, reduce the encoder's square input.
            size = 512
            model = build_sam2("configs/sam2.1/sam2.1_hiera_t.yaml", str(checkpoint),
                               device=self.device, hydra_overrides_extra=[
                                   f"model.image_size={size}",
                                   "++model.image_encoder.neck.position_encoding.warmup_cache=false",
                                   "++model.memory_encoder.position_encoding.warmup_cache=false",
                               ])
            predictor = SAM2ImagePredictor(model)
            # sam2 1.1.0 hardcodes the three feature maps for a 1024px encoder.
            predictor._bb_feat_sizes = [(size // stride,) * 2 for stride in (4, 8, 16)]
            self.predictor = predictor
            self.status = f"sam2_tiny on {self.device}"
            return True
        except Exception as exc:
            self.status = f"SAM unavailable ({exc}), using depth_flood"
            return False

    def unload(self):
        self.predictor = None
        self.status = "unloaded"
        if self.device == "cuda" and "torch" in sys.modules:
            import torch
            if torch.cuda.is_initialized():
                torch.cuda.empty_cache()

    def _sam(self, image, point, negative, box, depth, valid, foreground):
        import torch
        points = ([point] if point else []) + negative
        labels = ([1] if point else []) + [0] * len(negative)
        fp16 = self.device == "cuda" and self.cfg.get("sam2_fp16", True)
        with torch.inference_mode(), (torch.autocast("cuda", dtype=torch.float16) if fp16 else nullcontext()):
            self.predictor.set_image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            masks, scores, _ = self.predictor.predict(
                point_coords=np.asarray(points, np.float32) if points else None,
                point_labels=np.asarray(labels, np.int32) if labels else None,
                box=np.asarray(box, np.float32) if box else None, multimask_output=box is None)
            idx = int(np.argmax(scores))
            # A click on e.g. packing tape may select just the marking. Reuse
            # the embedding and disambiguate with the depth component's box.
            if point and not box and not negative and scores[idx] < .85 and foreground is not None:
                u, v = point
                if valid[v, u] and foreground[v, u]:
                    region = self._flood(depth, valid & foreground, point, [], None)
                    x, y, w, h = cv2.boundingRect(region.astype(np.uint8))
                    if 1.5 * masks[idx].sum() < region.sum() < .5 * region.size:
                        masks, scores, _ = self.predictor.predict(
                            point_coords=np.asarray(points), point_labels=np.asarray(labels),
                            box=np.array([x, y, x+w-1, y+h-1]), multimask_output=False)
                        idx = 0
            if not masks[idx].any() or not np.isfinite(scores[idx]):
                raise ValueError("empty or invalid prediction")
            return masks[idx].astype(bool), float(scores[idx])

    @staticmethod
    def _flood(depth, valid, point, negative, box):
        if box:
            x, y, x2, y2 = box
            valid[:y] = valid[y2 + 1:] = False
            valid[:, :x] = valid[:, x2 + 1:] = False
            if point is None:
                point = ((x + x2) // 2, (y + y2) // 2)
        u, v = point
        if not valid[v, u]:
            rows, cols = np.nonzero(valid)
            if not len(rows):
                raise ValueError("NO_VALID_DEPTH in prompt")
            dist = (cols - u)**2 + (rows - v)**2
            i = dist.argmin()
            if dist[i] > 25 and not box:
                raise ValueError("NO_VALID_DEPTH near point")
            point = (int(cols[i]), int(rows[i]))
        borders = np.pad((~valid).astype(np.uint8), 1, constant_values=1)
        for x, y in negative:
            cv2.circle(borders, (x + 1, y + 1), 4, 1, -1)
        # Floating range compares neighbors, allowing sloping tops and curved sides.
        cv2.floodFill(depth.astype(np.float32), borders, point, 0, 12, 12,
                      flags=4 | cv2.FLOODFILL_MASK_ONLY | (2 << 8))
        mask = borders[1:-1, 1:-1] == 2
        if not mask.any():
            raise ValueError("EMPTY_MASK: conflicting prompts")
        return mask

    def segment(self, ego_bgr, depth_mm, *, point_uv=None, bbox_xyxy=None, negative_points=None,
                text_prompt=None, backend=None, foreground=None):
        """Return bool mask, SAM quality (0 for unscored flood), backend, elapsed ms."""
        start = perf_counter()
        valid = _valid_depth(depth_mm, self.cfg)
        h, w = valid.shape
        if not isinstance(ego_bgr, np.ndarray) or ego_bgr.shape != (h, w, 3):
            raise ValueError("Aligned BGR and depth frames required")
        backend = backend or self.cfg.get("backend", "auto")
        if backend not in ("auto", "sam2_tiny", "fallback", "depth_flood"):
            raise ValueError("Unknown segmentation backend")
        point = _pixel(point_uv, w, h) if point_uv is not None else None
        negative = [_pixel(p, w, h) for p in (negative_points or [])]
        box = None
        color_prompt = False
        color_seed = None
        if text_prompt and point is None and bbox_xyxy is None:
            if not isinstance(text_prompt, str):
                raise ValueError("text_prompt must be a string")
            if self.text_detector is not None:
                bbox_xyxy = self.text_detector(ego_bgr, text_prompt)
            if bbox_xyxy is None:
                color_seed, bbox_xyxy = _color_seed_and_box(
                    ego_bgr, text_prompt.strip().lower(), depth_mm, valid, foreground)
                color_prompt = True
        if bbox_xyxy is not None:
            x, y, x2, y2 = bbox_xyxy
            box = (*_pixel((x, y), w, h), *_pixel((x2, y2), w, h))
            if box[0] >= box[2] or box[1] >= box[3]:
                raise ValueError("Expected increasing bbox_xyxy")
        if not point and not box:
            raise ValueError("Provide point_uv, bbox_xyxy or text_prompt")
        if backend in ("fallback", "depth_flood"):
            self.status = "depth_flood requested"
        elif self.load():
            try:
                mask, score = self._sam(ego_bgr, point, negative, box, depth_mm, valid, foreground)
                self.status = f"sam2_tiny on {self.device}"
                return mask, score, "sam2_tiny", (perf_counter() - start) * 1000
            except Exception as exc:
                failure = str(exc)
            self.unload()
            self.status = f"SAM inference failed ({failure}), using depth_flood"
        if color_prompt:
            u, v = color_seed if color_seed is not None else ((box[0] + box[2]) // 2, (box[1] + box[3]) // 2)
            if foreground is not None and (foreground[v, u] or not valid[v, u]):
                valid = valid & foreground
            pad = max(6, min(64, round(0.4 * max(box[2] - box[0], box[3] - box[1]))))
            padded = (max(0, box[0] - pad), max(0, box[1] - pad),
                      min(w - 1, box[2] + pad), min(h - 1, box[3] + pad))
            point, box = (u, v), padded
        elif foreground is not None:
            # The dominant plane can itself be the top of a large prompted object.
            u, v = point or ((box[0] + box[2]) // 2, (box[1] + box[3]) // 2)
            if foreground[v, u] or not valid[v, u]:
                valid = valid & foreground
        mask = self._flood(depth_mm, valid, point, negative, box)
        return mask, 0., "depth_flood", (perf_counter() - start) * 1000


def _project(rows, cols, depth, projection):
    (fx, fy, cx, cy), rotation, origin = projection[:3]
    z = depth[rows, cols].astype(float) / 1000
    optical = np.column_stack(((cols - cx) * z / fx, (rows - cy) * z / fy, z))
    return optical @ rotation.T + origin


def _fit_plane(points):
    """Deterministic RANSAC, then least-squares z = a*x + b*y + c on consensus."""
    if len(points) < 40:
        return None
    rng = np.random.default_rng(335)
    p, q, r = points[rng.integers(len(points), size=(3, 192))]
    normals = np.cross(q - p, r - p)
    usable = np.abs(normals[:, 2]) > np.maximum(1e-5, np.linalg.norm(normals, axis=1) * np.cos(np.deg2rad(15)))
    normals = normals[usable]
    if not len(normals):
        return None
    normals /= normals[:, 2:3]
    offsets = (normals * p[usable]).sum(axis=1)
    # Score only a bounded sample, then refine on the full subsampled frame.
    sample = points[::max(1, len(points) // 600)]
    errors = np.einsum("ij,kj->ik", normals, sample) - offsets[:, None]
    best = np.argmax(np.count_nonzero(np.abs(errors) < .007, axis=1))
    residual = points @ normals[best] - offsets[best]
    for _ in range(2):
        inside = np.abs(residual) < .007
        if inside.sum() < max(30, .12 * len(points)):
            return None
        xyz = points[inside]
        design = np.column_stack((xyz[:, :2], np.ones(len(xyz))))
        a, b, c = np.linalg.lstsq(design, xyz[:, 2], rcond=None)[0]
        normal = np.array([-a, -b, 1.])
        residual = points @ normal - c
    normal /= np.linalg.norm(normal)
    if normal[2] < np.cos(np.deg2rad(15)) or not -.45 <= c <= .35:
        return None
    return dict(table_z_m=float(c), table_normal=normal.tolist(), inlier_ratio=float(inside.mean()))


def _above_table(depth, projection, plane):
    """Prevent the flood from crossing an object/table contact edge."""
    (fx, fy, cx, cy), rotation, origin = projection[:3]
    normal = np.array(plane["table_normal"])
    a, b, c = normal @ rotation
    u = np.arange(depth.shape[1], dtype=np.float32)
    v = np.arange(depth.shape[0], dtype=np.float32)
    slope = a * ((u - cx) / fx) + (b * ((v - cy) / fy))[:, None] + c
    return slope * depth > 1000 * (.004 + normal[2] * plane["table_z_m"] - normal @ origin)


def _recommend(extent):
    x, y, z = extent
    width = max(x, y)
    if y > .16:
        return "bimanual_box", "Lateral span exceeds 16 cm"
    if min(extent) < .018 and max(extent) > .045:
        return "p4", "Thin edge for lateral pinch"
    if max(extent) < .05:
        return "p3", "Small object for precision tripod"
    if z > 1.45 * width:
        return "p1", "Tall narrow body for cylinder power grasp"
    if min(extent) > .68 * max(extent) and width < .115:
        return "p2", "Compact round proportions for spherical grasp"
    return "p6", "Irregular proportions, use soft adaptive closure"


def _reach(center, workspace, bimanual):
    x, y, z = map(float, center)
    z_ok = workspace["z_min"] <= z <= workspace["z_max"]
    common = z_ok and workspace["x_min"] <= x <= workspace["x_max"]
    left = common and workspace["y_left_min"] <= y <= workspace["y_left_max"]
    right = common and workspace["y_right_min"] <= y <= workspace["y_right_max"]
    side = "left" if y >= 0 else "right"
    if left != right:
        side = "left" if left else "right"
    walk = None
    if not (left or right):
        target_y = 0 if bimanual else (.16 if side == "left" else -.16)
        walk = dict(dx_m=x - .36, dy_m=y - target_y, dyaw_deg=0.)
    return dict(reachable_left=left, reachable_right=right, preferred_arm=side,
                suggested_walk=walk, height_in_workspace=z_ok)


class Geometry3DEstimator:
    """CPU-only geometry. All points use +X forward, +Y left, +Z gravity up."""

    def __init__(self, cfg, kin=None):
        self.cfg = cfg.get("perception", {})
        self.workspace = cfg["safety"]["palm_workspace"]
        self.kin = kin or G1KinematicsIK(head_camera=cfg["head_camera"])

    def estimate_table_plane(self, depth_mm, projection, exclude_mask=None):
        """z at pelvis XY origin, unit normal and consensus among height candidates."""
        sample = depth_mm[::10, ::10]
        valid = _valid_depth(sample, self.cfg, allow_empty=True)
        if exclude_mask is not None:
            valid &= ~exclude_mask[::10, ::10]
        rows, cols = np.nonzero(valid)
        points = _project(rows * 10, cols * 10, depth_mm, projection)
        use = (points[:, 0] > .2) & (points[:, 2] >= -.45) & (points[:, 2] <= .35)
        return _fit_plane(points[use])

    def mask_to_cloud(self, mask, depth_mm, projection):
        valid = _valid_depth(depth_mm, self.cfg)
        radius = min(2, max(0, int(self.cfg.get("mask_erode_px", 2))))
        if radius:
            kernel = np.ones((2 * radius + 1,) * 2, np.uint8)
            inner = cv2.erode(mask.astype(np.uint8), kernel).astype(bool)
            if inner.sum() >= max(20, .4 * mask.sum()):
                mask = inner
        rows, cols = np.nonzero(mask & valid)
        if len(rows) < 12:
            raise ValueError("NO_VALID_DEPTH: too few usable object pixels")
        d = depth_mm[rows, cols].astype(float)
        median = np.median(d)
        mad = np.median(np.abs(d - median))
        keep = np.abs(d - median) <= max(18, 5 * mad)
        if keep.sum() < 12:
            raise ValueError("NO_VALID_DEPTH: too few inliers")
        return _project(rows[keep], cols[keep], depth_mm, projection)

    def estimate(self, mask, depth_mm, projection, plane=None):
        """Measured visible centroid and near-X surface, plus an estimated solid center.

        Use trimmed axis-aligned bounds. For small, near-round footprints with
        hidden backs, infer thickness from lateral span. A nearby support plane
        can bound the unseen bottom. Never extrapolate a large box's hidden back.
        """
        rows, _ = np.nonzero(mask)
        bottom_clipped = rows.size > 0 and rows.max() >= mask.shape[0] - 3
        if bottom_clipped and rows.min() <= 2:
            raise ValueError("OBJECT_VERTICAL_SPAN_CLIPPED: step back to view full object")
        cloud = self.mask_to_cloud(mask, depth_mm, projection)
        lo, hi = np.percentile(cloud, [.5, 99.5], axis=0)
        visible = cloud.mean(axis=0)
        _, axes = np.linalg.eigh(np.cov(cloud.T))
        axes = axes[:, ::-1]
        primary = axes[:, 0]
        if primary[2] < 0:
            primary *= -1
        lengths = np.ptp(np.percentile((cloud - visible) @ axes, [.5, 99.5], axis=0), axis=0)
        dx, dy, dz = hi - lo
        compensated = []
        if .025 < dy < .115 and .32 * dy < dx < dy and dz > .6 * dy:
            hi[0] = lo[0] + dy
            compensated.append("round_footprint")
        height = None
        if plane:
            nx, ny, nz = plane["table_normal"]
            x, y = (lo[:2] + hi[:2]) / 2
            support = plane["table_z_m"] - (nx * x + ny * y) / nz
            height = float(hi[2] - support)
            if bottom_clipped and hi[2] > support + .02:
                lo[2] = support
                compensated.append("bottom_border_clamped")
            elif 0 < lo[2] - support < .028:
                lo[2] = support
                compensated.append("support_bottom")
        extent = hi - lo
        center = (hi + lo) / 2
        # Measured point on the nearest X face, close to its mid-height.
        face = cloud[np.abs(cloud[:, 0] - lo[0]) <= .005]
        if not len(face):
            face = cloud[[np.argmin(np.abs(cloud[:, 0] - lo[0]))]]
        front = face[np.argmin(np.linalg.norm(face[:, 1:] - center[1:], axis=1))]
        primitive, reason = _recommend(extent)
        return dict(
            frame="pelvis_level", center_xyz_m=center.tolist(), extent_xyz_m=extent.tolist(),
            visible_centroid_xyz_m=visible.tolist(), front_surface_xyz_m=front.tolist(),
            center_assumptions=compensated, point_count=len(cloud),
            pca_extents_m=lengths.tolist(), pca_primary_axis=primary.tolist(),
            tilt_deg=float(np.degrees(np.arccos(np.clip(primary[2], 0., 1.)))),
            height_above_table_m=height, recommended_primitive=primitive, rationale=reason,
            reachability=_reach(center, self.workspace, primitive == "bimanual_box"),
            **(plane or dict(table_z_m=None, table_normal=None, inlier_ratio=0.)))


def render_segmentation_preview(ego_bgr, mask, obj, point_uv=None, negative_points=None):
    image = ego_bgr.copy()
    tint = np.array([70, 225, 110])
    image[mask] = .55 * image[mask] + .45 * tint
    x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
    cv2.rectangle(image, (x, y), (x + w - 1, y + h - 1), (80, 255, 160), 2)
    if point_uv is not None:
        cv2.drawMarker(image, tuple(map(round, point_uv)), (0, 255, 255), cv2.MARKER_CROSS, 16, 2)
    for point in negative_points or []:
        cv2.drawMarker(image, tuple(map(round, point)), (0, 0, 255), cv2.MARKER_TILTED_CROSS, 12, 2)
    reach = obj["reachability"]
    arms = " ".join(side for side in ("left", "right") if reach["reachable_" + side])
    z = obj["table_z_m"]
    table = "n/a" if z is None else f"{z:.3f} m"
    lines = ["Center m   " + " ".join(f"{n:+.3f}" for n in obj["center_xyz_m"]),
             "Size cm    " + " x ".join(f"{n * 100:.1f}" for n in obj["extent_xyz_m"]),
             f"Table Z {table}    Reach {arms or 'outside'}"]
    image[-80:, :380] //= 3
    for i, line in enumerate(lines):
        cv2.putText(image, line, (10, len(image) - 57 + i * 23), cv2.FONT_HERSHEY_SIMPLEX,
                    .52, (240, 255, 255), 1, cv2.LINE_AA)
    return image


class TabletopPerception:
    def __init__(self, cfg, mode, runtime_dir=RUNTIME, *, isolated=False):
        self.mode = mode
        self.geometry = Geometry3DEstimator(cfg)
        self.segmenter = SegmenterBackend(self.geometry.cfg, isolated=isolated)
        self.runtime = Path(runtime_dir)

    def locate_3d(self, frames, state, *, point_uv=None, negative_points=None, bbox_xyxy=None,
                  text_prompt=None, backend=None, save_preview=False, return_jpeg=False):
        try:
            depth, bgr = frames.get("ego_depth_mm"), frames.get("ego_view_bgr")
            geo = self.geometry
            _valid_depth(depth, geo.cfg)
            projection = geo.kin.head_projection(depth.shape, state["body_q"], state["base_quat"],
                                                 self.mode, frames.get("head_intrinsics"))
            plane = geo.estimate_table_plane(depth, projection)
            foreground = _above_table(depth, projection, plane) if plane else None
            mask, score, used, latency = self.segmenter.segment(
                bgr, depth, point_uv=point_uv, negative_points=negative_points, bbox_xyxy=bbox_xyxy,
                text_prompt=text_prompt, backend=backend, foreground=foreground)
            plane = geo.estimate_table_plane(depth, projection, mask)
            obj = geo.estimate(mask, depth, projection, plane)
            x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
            result = dict(ok=True, object_3d=obj, backend_used=used, score=score,
                          status=self.segmenter.status, latency_ms=latency, bbox_xyxy=[x, y, x+w-1, y+h-1])
            if save_preview or return_jpeg:
                image = render_segmentation_preview(bgr, mask, obj, point_uv, negative_points)
                if save_preview:
                    self.runtime.mkdir(exist_ok=True, parents=True)
                    path = self.runtime / f"segment_{time_ns()}.png"
                    if not cv2.imwrite(str(path), image):
                        raise OSError("Could not save segmentation preview")
                    result["preview_path"] = str(path)
                if return_jpeg:
                    ok, jpeg = cv2.imencode(".jpg", image)
                    if not ok:
                        raise OSError("Could not encode segmentation preview")
                    result["jpeg_b64"] = base64.b64encode(jpeg).decode("ascii")
            return result
        except (ValueError, TypeError, KeyError, OSError, cv2.error) as exc:
            return dict(ok=False, error=str(exc))

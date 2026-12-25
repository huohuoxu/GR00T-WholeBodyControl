"""Forward kinematics, 3D depth back-projection, and bounded least-squares upper-body IK
for Unitree G1 EDU U8 (g1_29dof_rev_1_0_revo2.xml).

Coordinate Frame Convention (`pelvis_level` — default for all RUA commands):
- Origin: `pelvis` center
- +X: Horizontally forward along the robot's current facing heading
- +Y: Horizontally left
- +Z: Vertically UP against gravity (pitch/roll tilt from IMU `base_quat` is included,
      so even when the torso bends forward via `waist_pitch`, +Z remains strictly vertical!)
"""

from __future__ import annotations

import copy
from contextlib import contextmanager
from contextvars import ContextVar
import math
from pathlib import Path
import threading
from typing import Any, Dict, Optional, Sequence, Tuple

import mujoco
import numpy as np
import yaml
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from g1_edu_u8.revo2_hand.constants import FINGER_NAMES, stark1000_to_rad
from gear_sonic.utils.mujoco_sim.revo2_hand_bridge import REVO2_ACTIVE_SUFFIXES

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MJCF_PATH = REPO_ROOT / "gear_sonic/data/robot_model/model_data/g1/g1_29dof_rev_1_0_revo2.xml"

BODY_JOINT_NAMES_29 = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
]

# Palm grasp-center offset inside left_base_link / right_base_link local frame:
# In Revo2 base_link: +X is palm normal (inward), +/-Y is pinky/thumb, +Z is toward fingers (knuckles at +0.081m).
# Putting grasp center at (+0.025m off palm surface, 0.0m lateral, +0.062m distal along palm) places
# the target cylinder center right inside the thumb-index-middle grasp pocket!
LEFT_PALM_OFFSET_IN_BASE = np.array([0.026, -0.005, 0.062], dtype=np.float64)
RIGHT_PALM_OFFSET_IN_BASE = np.array([0.026, 0.005, 0.062], dtype=np.float64)


def remove_yaw_from_quat_wxyz(q: Sequence[float]) -> np.ndarray:
    """Return quaternion with yaw zeroed while preserving pitch & roll relative to gravity."""
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if norm < 1e-8:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    w, x, y, z = w / norm, x / norm, y / norm, z / norm
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    cy = math.cos(-0.5 * yaw)
    sy = math.sin(-0.5 * yaw)
    # q_noyaw = q_z(-yaw) * q
    nw = cy * w - sy * z
    nx = cy * x - sy * y
    ny = cy * y + sy * x
    nz = cy * z + sy * w
    return np.array([nw, nx, ny, nz], dtype=np.float64)


def rpy_to_rotmat(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    return rz @ ry @ rx


def rotmat_error_vec(r_cur: np.ndarray, r_des: np.ndarray) -> np.ndarray:
    """3D orientation error vector in world/pelvis_level frame moving r_cur -> r_des."""
    return Rotation.from_matrix(r_des @ r_cur.T).as_rotvec()


class G1KinematicsIK:
    """MuJoCo-backed FK, 3D depth back-projection, and smooth upper-body IK solver."""

    def __init__(self, mjcf_path: Path = DEFAULT_MJCF_PATH, head_camera=None, safety=None):
        if head_camera is None or safety is None:
            cfg = yaml.safe_load((REPO_ROOT / "rua_test/config.yaml").read_text())
            head_camera = head_camera or cfg["head_camera"]
            safety = safety or cfg["safety"]
        self.safety = {"min_palm_separation_m": .12, **safety}
        self.head_intrinsics = head_camera["intrinsics"]
        self.T_torso_color = np.asarray(head_camera["T_torso_color"], dtype=float)
        self._mj_lock = threading.Lock()
        self.model = mujoco.MjModel.from_xml_path(str(mjcf_path))
        self.data = mujoco.MjData(self.model)

        self.body_jnt_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, nm)
            for nm in BODY_JOINT_NAMES_29
        ]
        self.body_qpos_adrs = np.array([self.model.jnt_qposadr[j] for j in self.body_jnt_ids], dtype=int)
        self.body_dof_adrs = np.array([self.model.jnt_dofadr[j] for j in self.body_jnt_ids], dtype=int)
        self.body_jnt_min = np.array([self.model.jnt_range[j, 0] for j in self.body_jnt_ids], dtype=np.float64)
        self.body_jnt_max = np.array([self.model.jnt_range[j, 1] for j in self.body_jnt_ids], dtype=np.float64)

        self.left_base_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "left_base_link")
        self.right_base_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "right_base_link")
        self.left_wrist_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "left_wrist_yaw_link")
        self.right_wrist_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_yaw_link")
        self.torso_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")

        self.head_cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "head_camera")
        self.left_wrist_cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "left_wrist_camera")
        self.right_wrist_cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "right_wrist_camera")
        self._hands = {}
        self._distance_model = None
        self._approach = ContextVar("hand_clearance", default=None)

    def _hand_geometry(self, side):
        if side not in ("left", "right"):
            raise ValueError("Expected left or right hand")
        if side not in self._hands:
            m = self.model
            active = [m.joint(f"{side}_{suffix}").id for suffix in REVO2_ACTIVE_SUFFIXES]
            mimic = [(m.jnt_qposadr[a], m.jnt_qposadr[b], m.eq_data[i, :5])
                     for i, (a, b) in enumerate(zip(m.eq_obj1id, m.eq_obj2id))
                     if m.eq_type[i] == mujoco.mjtEq.mjEQ_JOINT and b in active]
            if len(mimic) != 5:
                raise ValueError("Expected five Revo2 distal joint equalities")
            prefixes = tuple(f"{side}_{finger}_" for finger in FINGER_NAMES)
            meshes = []
            for g, bid in enumerate(m.geom_bodyid):
                name = m.body(bid).name
                if not (name == f"{side}_base_link" or name.startswith(prefixes)):
                    continue
                if not (m.geom_contype[g] or m.geom_conaffinity[g]):
                    continue
                if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
                    raise ValueError(f"Unsupported Revo2 collision geometry on {name}")
                mesh = m.geom_dataid[g]
                start = m.mesh_vertadr[mesh]
                vertices = m.mesh_vert[start:start + m.mesh_vertnum[mesh]].astype(float)
                meshes.append((g, name, vertices))
            self._hands[side] = m.jnt_qposadr[active], mimic, meshes
        return self._hands[side]

    def _object_probe(self, obj):
        """Use a private model copy for distance queries only. Sizes follow MJCF."""
        types = {"sphere": (mujoco.mjtGeom.mjGEOM_SPHERE, 1),
                 "cylinder": (mujoco.mjtGeom.mjGEOM_CYLINDER, 2),
                 "box": (mujoco.mjtGeom.mjGEOM_BOX, 3)}
        kind, n = types[obj["type"]]
        size = np.asarray(obj["size"], float).reshape(n)
        center = np.asarray(obj["center_xyz_m"], float).reshape(3)
        if not np.isfinite(np.r_[center, size]).all() or np.any(size <= 0):
            raise ValueError("Invalid target geometry")
        if self._distance_model is None:
            self._distance_model = copy.copy(self.model)
            self._distance_data = mujoco.MjData(self._distance_model)
        m, d = self._distance_model, self._distance_data
        # Reuse a non-hand geom slot. Only mj_geomDistance sees this proxy.
        g = m.body_geomadr[m.body("pelvis").id]
        m.geom_type[g], m.geom_dataid[g] = kind, -1
        m.geom_size[g] = 0
        m.geom_size[g, :n] = size
        m.geom_rbound[g] = np.linalg.norm(size)
        d.geom_xpos[g] = center
        d.geom_xmat[g] = np.eye(3).ravel()
        return g

    def hand_geom_clearance(self, side, body_q29, base_quat_wxyz, hand_q6_1000,
                            table_z_pelvis=None, obj_geom=None):
        """Signed mesh clearances in pelvis_level to a plane and an axis-aligned solid."""
        with self._mj_lock:
            m, d = self.model, self.data
            active, mimic, meshes = self._hand_geometry(side)
            q = np.asarray(body_q29, float).reshape(29)
            hand = np.asarray(hand_q6_1000, float).reshape(6)
            if not np.isfinite(np.r_[q, hand, base_quat_wxyz]).all() or (
                    table_z_pelvis is not None and not math.isfinite(table_z_pelvis)):
                raise ValueError("Non-finite clearance input")
            d.qpos[:3] = 0
            d.qpos[3:7] = remove_yaw_from_quat_wxyz(base_quat_wxyz)
            d.qpos[self.body_qpos_adrs] = q
            d.qpos[active] = stark1000_to_rad(hand)
            for distal, proximal, coefficients in mimic:
                delta = d.qpos[proximal] - m.qpos0[proximal]
                d.qpos[distal] = m.qpos0[distal] + np.polynomial.polynomial.polyval(delta, coefficients)
            mujoco.mj_kinematics(m, d)
            if obj_geom is not None:
                probe = self._object_probe(obj_geom)
                query = self._distance_data
            table = target = lowest = closest = None
            for g, name, vertices in meshes:
                mujoco.mj_local2Global(d, d.geom_xpos[g], d.geom_xmat[g], m.geom_pos[g],
                                       m.geom_quat[g], m.geom_bodyid[g], 0)
                if table_z_pelvis is not None:
                    z = vertices @ d.geom_xmat[g, 6:9]
                    gap = float(z.min() + d.geom_xpos[g, 2] - table_z_pelvis)
                    if table is None or gap < table:
                        table, lowest = gap, name
                if obj_geom is not None:
                    query.geom_xpos[g] = d.geom_xpos[g]
                    query.geom_xmat[g] = d.geom_xmat[g]
                    gap = mujoco.mj_geomDistance(self._distance_model, query, g, probe, 1e6, None)
                    if target is None or gap < target:
                        target, closest = gap, name
            return dict(min_table_clearance_m=table, lowest_body=lowest,
                        min_obj_clearance_m=target, closest_body=closest)

    def sweep_hand_clearance(self, side, q_start_29, q_goal_29, base_quat_wxyz, hand_q6_1000,
                             table_z_pelvis=None, obj_geom=None, steps=21):
        """Sample both endpoints and limit the largest joint increment to 0.02 rad."""
        delta = np.max(np.abs(np.subtract(q_goal_29, q_start_29)))
        count = max(2, steps, 1 + math.ceil(delta / .02))
        worst = dict(samples=count, min_table_clearance_m=None, min_obj_clearance_m=None,
                     lowest_body=None, closest_body=None, table_sample_index=None, obj_sample_index=None)
        for i, q in enumerate(np.linspace(q_start_29, q_goal_29, count)):
            sample = self.hand_geom_clearance(side, q, base_quat_wxyz, hand_q6_1000,
                                              table_z_pelvis, obj_geom)
            for kind, body in (("table", "lowest_body"), ("obj", "closest_body")):
                key = f"min_{kind}_clearance_m"
                if sample[key] is not None and (worst[key] is None or sample[key] < worst[key]):
                    worst[key], worst[body] = sample[key], sample[body]
                    worst[kind + "_sample_index"] = i
        return worst

    def sync_state(self, body_q29: Sequence[float], base_quat_wxyz: Sequence[float] = (1.0, 0.0, 0.0, 0.0)) -> None:
        """Set pelvis at origin with yaw zeroed (gravity-leveled pelvis frame) and update FK."""
        self.data.qpos[0:3] = 0.0
        self.data.qpos[3:7] = remove_yaw_from_quat_wxyz(base_quat_wxyz)
        q29 = np.asarray(body_q29, dtype=np.float64).reshape(29)
        self.data.qpos[self.body_qpos_adrs] = q29
        mujoco.mj_forward(self.model, self.data)

    def _palm_pose(self, side: str) -> Tuple[np.ndarray, np.ndarray]:
        bid = self.left_base_bid if side == "left" else self.right_base_bid
        offset = LEFT_PALM_OFFSET_IN_BASE if side == "left" else RIGHT_PALM_OFFSET_IN_BASE
        b_pos = self.data.xpos[bid].copy()
        b_rot = self.data.xmat[bid].reshape(3, 3).copy()
        return b_pos + b_rot @ offset, b_rot

    def get_fk_summary(
        self,
        body_q29: Sequence[float],
        base_quat_wxyz: Sequence[float] = (1.0, 0.0, 0.0, 0.0),
    ) -> Dict[str, Any]:
        with self._mj_lock:
            self.sync_state(body_q29, base_quat_wxyz)
            lp, _ = self._palm_pose("left")
            rp, _ = self._palm_pose("right")
            lw = self.data.xpos[self.left_wrist_bid].copy()
            rw = self.data.xpos[self.right_wrist_bid].copy()
            rotations = {side + "_wrist_rot": self.data.xmat[bid].reshape(3, 3).tolist()
                         for side, bid in (("left", self.left_wrist_bid), ("right", self.right_wrist_bid))}
            hc_pos = self.data.cam_xpos[self.head_cam_id].copy()
        return {
            "frame": "pelvis_level (+X forward, +Y left, +Z vertical up)",
            **rotations,
            "left_palm_xyz": np.round(lp, 4).tolist(),
            "right_palm_xyz": np.round(rp, 4).tolist(),
            "left_wrist_xyz": np.round(lw, 4).tolist(),
            "right_wrist_xyz": np.round(rw, 4).tolist(),
            "head_camera_xyz": np.round(hc_pos, 4).tolist(),
            "waist_ypr_rad": np.round(np.asarray(body_q29)[12:15], 4).tolist(),
        }

    def wrist_projection(self, side, body_q29, base_quat_wxyz):
        """Return a consistent FK snapshot in pelvis_level, with optical axes right/down/forward."""
        cam = getattr(self, side + "_wrist_cam_id")
        if cam < 0:
            raise ValueError("Missing wrist camera")
        with self._mj_lock:
            self.sync_state(body_q29, base_quat_wxyz)
            palm, _ = self._palm_pose(side)
            origin = self.data.cam_xpos[cam].copy()
            rotation = self.data.cam_xmat[cam].reshape(3, 3) * [1, -1, -1]
            focal = 240. / math.tan(math.radians(self.model.cam_fovy[cam]) / 2)
        return palm, origin, rotation, focal

    def head_projection(self, shape_hw, body_q29, base_quat_wxyz, mode, real_intrinsics=None):
        """Snapshot (fx, fy, cx, cy), optical and torso poses in the leveled pelvis frame."""
        h, w = shape_hw
        if mode == "sim":
            fovy = math.radians(float(self.model.cam_fovy[self.head_cam_id]))
            fx = fy = (h * 0.5) / math.tan(fovy * 0.5)
            # OpenGL samples at pixel centers, indexed from (0, 0).
            cx, cy = (w - 1) * 0.5, (h - 1) * 0.5
        else:
            intr = real_intrinsics
            if not intr or intr.get("width", w) != w or intr.get("height", h) != h:
                intr = self.head_intrinsics.get(f"{w}x{h}")
            if not intr:
                raise ValueError(f"No aligned head calibration for {w}x{h}")
            fx, fy, cx, cy = (float(intr[key]) for key in ("fx", "fy", "cx", "cy"))

        if not np.isfinite([fx, fy, cx, cy]).all() or min(fx, fy) <= 0:
            raise ValueError("Invalid head calibration")
        with self._mj_lock:
            self.sync_state(body_q29, base_quat_wxyz)
            t_pos = self.data.xpos[self.torso_bid].copy()
            t_rot = self.data.xmat[self.torso_bid].reshape(3, 3).copy()
            if mode == "sim":
                # Convert MuJoCo right/up/backward to optical right/down/forward.
                origin = self.data.cam_xpos[self.head_cam_id].copy()
                rotation = self.data.cam_xmat[self.head_cam_id].reshape(3, 3) * [1, -1, -1]
            else:
                rotation = t_rot @ self.T_torso_color[:3, :3]
                origin = t_pos + t_rot @ self.T_torso_color[:3, 3]
        return (fx, fy, cx, cy), rotation, origin, t_rot, t_pos

    def pixel_to_3d(
        self,
        u: float,
        v: float,
        depth_mm_img: np.ndarray,
        body_q29: Sequence[float],
        base_quat_wxyz: Sequence[float] = (1.0, 0.0, 0.0, 0.0),
        mode: str = "sim",
        real_intrinsics: Optional[Dict[str, float]] = None,
        patch_radius: int = 3,
    ) -> Dict[str, Any]:
        """Back-project pixel (u, v) in head depth image to 3D (X, Y, Z) in pelvis_level frame."""
        h, w = depth_mm_img.shape[:2]
        ui, vi = round(u), round(v)
        if not (0 <= ui < w and 0 <= vi < h):
            return {"ok": False, "error": f"Pixel ({ui}, {vi}) outside {w}x{h} head image"}

        u0, u1 = max(0, ui - patch_radius), min(w, ui + patch_radius + 1)
        v0, v1 = max(0, vi - patch_radius), min(h, vi + patch_radius + 1)
        patch = depth_mm_img[v0:v1, u0:u1]
        valid = patch[(patch > 80) & (patch < 5000)]
        if valid.size == 0:
            # Expand search slightly if exact pixel hit a specular zero hole
            u0, u1 = max(0, ui - 8), min(w, ui + 9)
            v0, v1 = max(0, vi - 8), min(h, vi + 9)
            patch = depth_mm_img[v0:v1, u0:u1]
            valid = patch[(patch > 80) & (patch < 5000)]
        if valid.size == 0:
            return {"ok": False, "error": f"No valid depth at pixel ({ui}, {vi})"}

        depth_m = float(np.median(valid)) / 1000.0
        try:
            intr, rotation, origin, torso_rotation, torso_origin = self.head_projection(
                (h, w), body_q29, base_quat_wxyz, mode, real_intrinsics
            )
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}
        fx, fy, cx, cy = intr
        p_color = depth_m * np.array([(u - cx) / fx, (v - cy) / fy, 1.0])
        p_pelvis = origin + rotation @ p_color
        p_torso = torso_rotation.T @ (p_pelvis - torso_origin)

        horiz_dist = math.hypot(float(p_pelvis[0]), float(p_pelvis[1]))
        bearing_deg = math.degrees(math.atan2(float(p_pelvis[1]), float(p_pelvis[0])))
        return {
            "ok": True,
            "pixel_uv": [ui, vi],
            "depth_m": round(depth_m, 4),
            "xyz_pelvis_m": np.round(p_pelvis, 4).tolist(),
            "xyz_torso_m": np.round(p_torso, 4).tolist(),
            "horizontal_dist_m": round(horiz_dist, 4),
            "bearing_deg_left_pos": round(bearing_deg, 2),
        }

    def solve_arm_ik(
        self, side, target_xyz, current_body_q29, base_quat_wxyz=(1., 0., 0., 0.),
        grasp_style="side", target_rpy=None, use_palm_center=True, allow_waist=False,
        orientation_weight=.35, max_iters=120, *, palm_mode=None, target_rot=None,
        min_z_pelvis=None, cancel=None,
    ):
        """Target a grasp pocket. Rotations use the wrist frame (+X fingers, +Z thumb).

        Explicitly oriented envelope and angled plans reserve space above
        the tabletop for the other hand when using the shared waist.
        """
        rot = approach_rotation(side, palm_mode or grasp_style, target_rpy, target_rot)
        tabletop = target_rot is not None and palm_mode in ("side_envelope", "top_angled")
        return self._solve({side: (target_xyz, rot)}, current_body_q29, base_quat_wxyz,
                           use_palm_center, allow_waist, orientation_weight, max_iters, min_z_pelvis,
                           cancel, tabletop=tabletop)

    def solve_bimanual_ik(
        self, left_target_xyz, right_target_xyz, current_body_q29,
        base_quat_wxyz=(1., 0., 0., 0.), grasp_style="side", left_rpy=None, right_rpy=None,
        use_palm_center=True, allow_waist=True, orientation_weight=.32, max_iters=130,
        *, palm_mode=None, left_rot=None, right_rot=None, min_z_pelvis=None, cancel=None,
    ):
        """Solve both arm tasks together with optional shared waist pitch."""
        mode = palm_mode or grasp_style
        targets = {
            "left": (left_target_xyz, approach_rotation("left", mode, left_rpy, left_rot)),
            "right": (right_target_xyz, approach_rotation("right", mode, right_rpy, right_rot)),
        }
        return self._solve(targets, current_body_q29, base_quat_wxyz, use_palm_center,
                           allow_waist, orientation_weight, max_iters, min_z_pelvis, cancel)

    def _arm_bounds(self, *, bimanual=False):
        """Return MJCF bounds and posture weights in 29-joint body order."""
        lo, hi = self.body_jnt_min + .01, self.body_jnt_max - .01
        reg = np.full(29, .004)
        if bimanual:
            # Bimanual IK has its own shared pitch range and no yaw adjustment.
            lo[14], hi[14] = -.25, .36
            reg[14] = .016
            return lo, hi, reg

        for joint, axis, limits, weight in ((12, "yaw", (-.45, .45), .018),
                                            (14, "pitch", (-.12, .18), .065)):
            low, high = self.safety.get(f"ik_waist_{axis}_limits_rad", limits)
            lo[joint] = max(self.body_jnt_min[joint], float(low))
            hi[joint] = min(self.body_jnt_max[joint], float(high))
            reg[joint] = float(self.safety.get(f"ik_waist_{axis}_reg", weight))

        # Use the wrist margin in place of the generic 0.01 rad inset.
        wrists = [20, 21, 27, 28]
        margin = float(self.safety.get("ik_wrist_limit_margin_rad", .04))
        lo[wrists] = self.body_jnt_min[wrists] + margin
        hi[wrists] = self.body_jnt_max[wrists] - margin
        if margin < 0 or not np.all(lo < hi):
            raise ValueError("Invalid IK joint limits or wrist margin")
        return lo, hi, reg

    def _solve(self, targets, seed, quat, palm, waist, orientation_weight, iterations, floor, cancel,
               tabletop=False):
        q = np.asarray(seed, float).reshape(29).copy()
        if (not np.isfinite(q).all() or not np.isfinite(quat).all()
                or not math.isfinite(orientation_weight) or orientation_weight <= 0):
            raise ValueError("Invalid IK seed, quaternion or orientation weight")
        both = len(targets) == 2
        active = ([14] if both else [12, 14]) if waist else []
        tasks = {}
        for side, (xyz, rot) in targets.items():
            start = 15 if side == "left" else 22
            active.extend(range(start, start + 7))
            goal = clamp_palm(side, xyz, self.safety, floor)
            # Leave room for sub-mm numerical residuals at the workspace boundary.
            low, high = palm_bounds(side, self.safety, floor)
            aim = np.clip(goal, low + .0008, high - .0008)
            wrist = self.left_wrist_bid if side == "left" else self.right_wrist_bid
            tasks[side] = goal, aim, rot, wrist

        # Waist motion also moves the idle palm. Allow its shoulder and elbow
        # to compensate only as needed to keep that palm within the box.
        compensate = waist and not both
        if compensate:
            idle = "right" if "left" in tasks else "left"
            idle_start = 22 if idle == "right" else 15
            idle_wrist = self.right_wrist_bid if idle == "right" else self.left_wrist_bid
            active.extend(range(idle_start, idle_start + 4))
            idle_low, idle_high = palm_bounds(idle, self.safety)
            if tabletop:
                # The resting hand otherwise intersects the table and can
                # displace the working wrist by over 15 mm via the waist.
                idle_low[2] = max(idle_low[2], .16)

        lo, hi, reg = self._arm_bounds(bimanual=both)
        dofs = self.body_dof_adrs[active]
        prior = q.copy()
        if tabletop and waist:
            # Bias toward a bent elbow and let waist pitch stay near zero via
            # ik_waist_pitch_reg so SONIC's upright torso policy tracks cleanly.
            elbow = start + 3
            prior[elbow] = min(.75, q[elbow])
        prior, reg = prior[active], reg[active]
        # Tabletop pockets need sub-mm accuracy for wrist camera alignment.
        task_weight = 15. if tabletop else 1.
        jp, jr = np.zeros((2, 3, self.model.nv))

        def evaluate(x, jac=False):
            if cancel is not None and cancel.is_set():
                raise InterruptedError("IK cancelled")
            q[active] = x
            self.data.qpos[self.body_qpos_adrs] = q
            mujoco.mj_kinematics(self.model, self.data)
            if jac:
                mujoco.mj_comPos(self.model, self.data)
            parts = []
            for side, (_, aim, rot, wrist) in tasks.items():
                pos = self._palm_pose(side)[0] if palm else self.data.xpos[wrist]
                cur = self.data.xmat[wrist].reshape(3, 3)
                if jac:
                    # The base link is rigidly attached to the wrist. Each rotated
                    # basis vector has derivative omega x vector.
                    mujoco.mj_jac(self.model, self.data, jp, jr, pos, wrist)
                    parts.append(task_weight * jp[:, dofs])
                    parts.extend(weight * np.cross(jr[:, dofs].T, v).T for v in cur.T)
                else:
                    parts.extend((task_weight * (pos - aim), weight * (cur - rot).T.ravel()))
            if compensate:
                pos = self._palm_pose(idle)[0]
                excess = pos - np.clip(pos, idle_low + .006, idle_high - .006)
                if jac:
                    mujoco.mj_jac(self.model, self.data, jp, None, pos, idle_wrist)
                    parts.append(jp[:, dofs] * (excess != 0)[:, None])
                else:
                    parts.append(excess)
            parts.append(np.diag(reg) if jac else reg * (x - prior))
            return np.concatenate(parts)

        with self._mj_lock:
            self.sync_state(q, quat)
            # Bounded trust-region least squares avoids sticking at a clipped
            # wrist limit. Reduce orientation weight only if position suffers.
            lower, upper = lo[active], hi[active]
            x = np.clip(q[active], lower, upper)
            result = {}
            for scale in (1., .18, .04):
                weight = task_weight * orientation_weight * scale
                fit = least_squares(evaluate, x, jac=lambda a: evaluate(a, True),
                                    bounds=(lower, upper), max_nfev=iterations, ftol=1e-6)
                x = fit.x
                evaluate(x)
                valid = True
                for side, (goal, _, rot, wrist) in tasks.items():
                    pos = self._palm_pose(side)[0] if palm else self.data.xpos[wrist]
                    err = float(np.linalg.norm(pos - goal))
                    angle = float(np.linalg.norm(rotmat_error_vec(self.data.xmat[wrist].reshape(3, 3), rot)))
                    prefix = side + "_" if both else ""
                    result.update({prefix + "achieved_xyz": pos.tolist(), prefix + "clamped_xyz": goal.tolist(),
                                   prefix + "pos_err_m": err, prefix + "rot_err_rad": angle})
                    valid &= err < .01 and angle < .15
                if valid:
                    break
            error = self._palm_guard(targets, floor)
            if not valid and not error:
                error = "Unreachable position or orientation"
            return dict(result, ok=not error, error=error, upper_body_mj17=q[12:].copy())

    def _palm_guard(self, sides, floor=None):
        """Check actual palm centers, including when the target was a wrist."""
        palms = {s: self._palm_pose(s)[0] for s in ("left", "right")}
        if np.linalg.norm(palms["left"] - palms["right"]) < self.safety["min_palm_separation_m"]:
            return "Insufficient palm separation"
        for side, pos in palms.items():
            if not np.array_equal(pos, clamp_palm(side, pos, self.safety, floor if side in sides else None)):
                return f"{side} palm outside workspace or below clearance"
        return None

    @contextmanager
    def guard_hand_approach(self, side, hand, table_z, obj_geom):
        """Check the daemon's actual IK segments, including any FK trim retries."""
        token = self._approach.set((side, hand, table_z, obj_geom))
        try:
            yield
        finally:
            self._approach.reset(token)

    def check_path(self, seed, quat, goal, sides, floor=None):
        """Check the joint-space arc at <= 0.02 rad intervals before dispatch."""
        q = np.asarray(seed, float).copy()
        start = q[12:].copy()
        guard = self._approach.get()
        if guard is not None and guard[0] in sides:
            side, hand, table_z, obj = guard
            swept = self.sweep_hand_clearance(side, q, np.r_[q[:12], goal], quat, hand,
                                              table_z, obj, steps=101)
            if table_z is not None and swept["min_table_clearance_m"] < .004:
                return f"Unsafe table clearance at {swept['lowest_body']} ({swept['min_table_clearance_m']:.6f} m)"
            if obj is not None and swept["min_obj_clearance_m"] < 0:
                return f"Target penetration at {swept['closest_body']} ({swept['min_obj_clearance_m']:.6f} m)"
        count = max(2, math.ceil(np.max(np.abs(goal - start)) / .02))
        with self._mj_lock:
            self.sync_state(q, quat)
            for sample in np.linspace(start, goal, count + 1):
                q[12:] = sample
                self.data.qpos[self.body_qpos_adrs] = q
                mujoco.mj_kinematics(self.model, self.data)
                error = self._palm_guard(sides, floor)
                if error:
                    return error
        return None


def palm_bounds(side, safety, min_z_pelvis=None):
    if side not in ("left", "right"):
        raise ValueError("side must be left or right")
    ws = safety["palm_workspace"]
    low = np.array([ws["x_min"], ws[f"y_{side}_min"], ws["z_min"]], float)
    high = np.array([ws["x_max"], ws[f"y_{side}_max"], ws["z_max"]], float)
    if min_z_pelvis is not None:
        if not math.isfinite(min_z_pelvis) or min_z_pelvis > high[2]:
            raise ValueError("Invalid minimum palm height")
        low[2] = max(low[2], min_z_pelvis)
    return low, high


def clamp_palm(side, xyz, safety, min_z_pelvis=None):
    p = np.asarray(xyz, float).reshape(3)
    if not np.isfinite(p).all():
        raise ValueError("Non-finite XYZ")
    return np.clip(p, *palm_bounds(side, safety, min_z_pelvis))


def approach_rotation(side, mode, rpy=None, rot=None):
    sign = 1 if side == "left" else -1
    if rot is not None:
        matrix = np.asarray(rot, float).reshape(3, 3)
        if not np.allclose(matrix.T @ matrix, np.eye(3), atol=1e-6) or np.linalg.det(matrix) < 0:
            raise ValueError("Expected right-handed orthonormal rotation")
        return matrix
    if rpy is not None:
        return rpy_to_rotmat(*rpy)
    if mode in ("side", "side_envelope"):
        return np.eye(3)
    if mode in ("top", "top_angled"):
        return rpy_to_rotmat(sign * math.pi / 2, .18 if mode == "top_angled" else 0., 0.)
    if mode == "front_hook":
        return rpy_to_rotmat(sign * math.pi / 2, .36, 0.)
    raise ValueError("Unknown palm mode or missing custom rotation")


def trajectory_duration(start, goal, requested, safety):
    """Peak speed of a half-cosine segment is pi/2 times its average speed."""
    vmax = min(float(safety["max_joint_vel_rad_s"]), 1.2)
    delta = float(np.max(np.abs(np.subtract(goal, start))))
    if not np.isfinite([vmax, requested, delta]).all() or vmax <= 0 or requested < 0:
        raise ValueError("Invalid trajectory duration, goal or speed")
    return max(safety["min_arm_move_duration_s"], requested, math.pi * delta / (2 * vmax) + 1e-6)

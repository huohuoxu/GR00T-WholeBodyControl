"""Forward kinematics, 3D depth back-projection, and damped-least-squares upper-body IK
for Unitree G1 EDU U8 (g1_29dof_rev_1_0_revo2.xml).

Coordinate Frame Convention (`pelvis_level` — default for all RUA commands):
- Origin: `pelvis` center
- +X: Horizontally forward along the robot's current facing heading
- +Y: Horizontally left
- +Z: Vertically UP against gravity (pitch/roll tilt from IMU `base_quat` is included,
      so even when the torso bends forward via `waist_pitch`, +Z remains strictly vertical!)
"""

from __future__ import annotations

import math
from pathlib import Path
import threading
from typing import Any, Dict, Optional, Sequence, Tuple

import mujoco
import numpy as np
import yaml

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
    r_err = r_des @ r_cur.T
    trace = np.clip((np.trace(r_err) - 1.0) * 0.5, -1.0, 1.0)
    angle = math.acos(float(trace))
    if angle < 1e-6:
        return np.zeros(3, dtype=np.float64)
    axis = np.array(
        [r_err[2, 1] - r_err[1, 2], r_err[0, 2] - r_err[2, 0], r_err[1, 0] - r_err[0, 1]],
        dtype=np.float64,
    ) / (2.0 * math.sin(angle))
    return axis * angle


class G1KinematicsIK:
    """MuJoCo-backed FK, 3D depth back-projection, and smooth upper-body IK solver."""

    def __init__(self, mjcf_path: Path = DEFAULT_MJCF_PATH, head_camera: Optional[Dict[str, Any]] = None):
        if head_camera is None:
            with (REPO_ROOT / "rua_test/config.yaml").open(encoding="utf-8") as stream:
                head_camera = yaml.safe_load(stream)["head_camera"]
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
            hc_pos = self.data.cam_xpos[self.head_cam_id].copy()
        return {
            "frame": "pelvis_level (+X forward, +Y left, +Z vertical up)",
            "left_palm_xyz": np.round(lp, 4).tolist(),
            "right_palm_xyz": np.round(rp, 4).tolist(),
            "left_wrist_xyz": np.round(lw, 4).tolist(),
            "right_wrist_xyz": np.round(rw, 4).tolist(),
            "head_camera_xyz": np.round(hc_pos, 4).tolist(),
            "waist_ypr_rad": np.round(np.asarray(body_q29)[12:15], 4).tolist(),
        }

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
        self,
        side: str,
        target_xyz: Sequence[float],
        current_body_q29: Sequence[float],
        base_quat_wxyz: Sequence[float] = (1.0, 0.0, 0.0, 0.0),
        grasp_style: str = "side",
        target_rpy: Optional[Sequence[float]] = None,
        use_palm_center: bool = True,
        allow_waist: bool = False,
        orientation_weight: float = 0.35,
        max_iters: int = 120,
    ) -> Dict[str, Any]:
        """Solve damped-least-squares IK for left or right arm (and optional waist) in pelvis_level frame.

        Returns 17-DOF upper-body joint vector in MuJoCo order (q29[12:29]).
        """
        assert side in ("left", "right"), f"Invalid side: {side}"
        q_work = np.asarray(current_body_q29, dtype=np.float64).reshape(29).copy()
        target_pos = np.asarray(target_xyz, dtype=np.float64).reshape(3)

        # Build desired orientation matrix for wrist_yaw_link in pelvis_level frame:
        # Note: when wrist_yaw_link has identity rotation (arm straight forward +X):
        #   +X_wrist = forward (+X_pelvis)
        #   -Y_wrist (left) / +Y_wrist (right) = palm normal (inward!)
        #   +Z_wrist = thumb up (+Z_pelvis)!
        # So identity rotation of wrist_yaw_link IS ALREADY the ideal vertical-cylinder side-grasp orientation!
        if target_rpy is not None:
            r_des_wrist = rpy_to_rotmat(float(target_rpy[0]), float(target_rpy[1]), float(target_rpy[2]))
        elif grasp_style == "top":
            # Rotate wrist roll by +/-90 deg so palm faces downward (-Z)
            roll_top = math.pi * 0.5 if side == "left" else -math.pi * 0.5
            r_des_wrist = rpy_to_rotmat(roll_top, 0.0, 0.0)
        else:
            # "side": palm facing inward (+Y for right, -Y for left), thumb up (+Z), fingers forward (+X)
            r_des_wrist = np.eye(3, dtype=np.float64)

        # Active joint indices within the 29-DOF body vector
        arm_slice = list(range(15, 22)) if side == "left" else list(range(22, 29))
        active_indices = ([12, 14] + arm_slice) if allow_waist else arm_slice
        active_dof_adrs = self.body_dof_adrs[active_indices]

        # Comfortable forward-reach posture prior (acted strictly in Jacobian nullspace!)
        q_nom = np.asarray(current_body_q29, dtype=np.float64).reshape(29).copy()
        q_nom[12:15] = 0.0
        if side == "left":
            q_nom[15:22] = np.array([-0.65, 0.22, 0.0, 0.85, 0.0, 0.0, 0.0])
        else:
            q_nom[22:29] = np.array([-0.65, -0.22, 0.0, 0.85, 0.0, 0.0, 0.0])

        bid_wrist = self.left_wrist_bid if side == "left" else self.right_wrist_bid
        bid_base = self.left_base_bid if side == "left" else self.right_base_bid
        palm_off = LEFT_PALM_OFFSET_IN_BASE if side == "left" else RIGHT_PALM_OFFSET_IN_BASE

        # Safe joint bounds (cap waist_pitch <= 0.36 rad & waist_yaw <= 0.45 rad for standing COM stability)
        j_min = self.body_jnt_min.copy() + 0.02
        j_max = self.body_jnt_max.copy() - 0.02
        j_min[12], j_max[12] = -0.45, 0.45
        j_min[14], j_max[14] = -0.25, 0.36

        def _run_dls(q_seed: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float, float]:
            qw = q_seed.copy()
            jacp = np.zeros((3, self.model.nv), dtype=np.float64)
            jacr = np.zeros((3, self.model.nv), dtype=np.float64)
            jacr_w = np.zeros((3, self.model.nv), dtype=np.float64)
            damping = 0.035
            null_gain = 0.04
            n_act = len(active_indices)
            eye_act = np.eye(n_act, dtype=np.float64)

            w_reg = np.full(n_act, damping * damping, dtype=np.float64)
            if allow_waist:
                w_reg[0] *= 3.5  # waist_yaw
                w_reg[1] *= 2.5  # waist_pitch

            for _ in range(max_iters):
                self.sync_state(qw, base_quat_wxyz)
                if use_palm_center:
                    cur_pos = self.data.xpos[bid_base] + self.data.xmat[bid_base].reshape(3, 3) @ palm_off
                    mujoco.mj_jac(self.model, self.data, jacp, jacr, cur_pos, bid_base)
                else:
                    cur_pos = self.data.xpos[bid_wrist].copy()
                    mujoco.mj_jacBody(self.model, self.data, jacp, jacr, bid_wrist)

                mujoco.mj_jacBody(self.model, self.data, None, jacr_w, bid_wrist)
                r_cur_wrist = self.data.xmat[bid_wrist].reshape(3, 3)

                e_pos = target_pos - cur_pos
                e_rot = rotmat_error_vec(r_cur_wrist, r_des_wrist)
                if np.linalg.norm(e_pos) < 1.0e-3 and np.linalg.norm(e_rot) < 0.025:
                    break

                jp = jacp[:, active_dof_adrs]
                jr = jacr_w[:, active_dof_adrs] * orientation_weight
                j_full = np.vstack([jp, jr])
                e_full = np.concatenate([e_pos, e_rot * orientation_weight])

                j_pinv = np.linalg.solve(j_full.T @ j_full + np.diag(w_reg), j_full.T)
                dq_task = j_pinv @ e_full
                null_proj = eye_act - j_pinv @ j_full
                dq_null = null_proj @ (null_gain * (q_nom[active_indices] - qw[active_indices]))
                dq = np.clip(dq_task + dq_null, -0.15, 0.15)

                qw[active_indices] = np.clip(qw[active_indices] + dq, j_min[active_indices], j_max[active_indices])

            self.sync_state(qw, base_quat_wxyz)
            f_pos = (
                self.data.xpos[bid_base] + self.data.xmat[bid_base].reshape(3, 3) @ palm_off
                if use_palm_center
                else self.data.xpos[bid_wrist].copy()
            )
            f_rot_err = float(np.linalg.norm(rotmat_error_vec(self.data.xmat[bid_wrist].reshape(3, 3), r_des_wrist)))
            p_err = float(np.linalg.norm(target_pos - f_pos))
            return qw, f_pos, p_err, f_rot_err

        # Try from current pose first (smooth continuity); if trapped in elbow=0 local extremum, try forward-reach seed
        with self._mj_lock:
            q_best, final_pos, pos_err, final_rot_err = _run_dls(q_work)
            if pos_err > 0.015:
                q_seed2 = q_work.copy()
                if side == "left":
                    q_seed2[15:22] = np.array([-0.75, 0.25, 0.0, 0.95, 0.0, 0.0, 0.0])
                else:
                    q_seed2[22:29] = np.array([-0.75, -0.25, 0.0, 0.95, 0.0, 0.0, 0.0])
                if allow_waist:
                    q_seed2[14] = max(q_seed2[14], 0.12)
                q2, f_pos2, p_err2, f_rot2 = _run_dls(q_seed2)
                if p_err2 < pos_err - 0.003:
                    q_best, final_pos, pos_err, final_rot_err = q2, f_pos2, p_err2, f_rot2

        return {
            "ok": pos_err < 0.05,
            "upper_body_mj17": q_best[12:29].copy(),
            "achieved_xyz": np.round(final_pos, 4).tolist(),
            "pos_err_m": round(pos_err, 4),
            "rot_err_rad": round(float(final_rot_err), 4),
        }

    def solve_bimanual_ik(
        self,
        left_target_xyz: Sequence[float],
        right_target_xyz: Sequence[float],
        current_body_q29: Sequence[float],
        base_quat_wxyz: Sequence[float] = (1.0, 0.0, 0.0, 0.0),
        grasp_style: str = "side",
        left_rpy: Optional[Sequence[float]] = None,
        right_rpy: Optional[Sequence[float]] = None,
        use_palm_center: bool = True,
        allow_waist: bool = True,
        orientation_weight: float = 0.32,
        max_iters: int = 130,
    ) -> Dict[str, Any]:
        """Solve coupled bimanual damped-least-squares IK (left_arm + right_arm + optional shared waist_pitch)
        so BOTH palms move synchronously in lockstep (e.g. squeezing and lifting a cardboard box)."""
        q_work = np.asarray(current_body_q29, dtype=np.float64).reshape(29).copy()
        q_work[12] = 0.0  # Keep waist_yaw centered for symmetric bimanual manipulation
        q_work[13] = 0.0
        tgt_l = np.asarray(left_target_xyz, dtype=np.float64).reshape(3)
        tgt_r = np.asarray(right_target_xyz, dtype=np.float64).reshape(3)

        if left_rpy is not None:
            r_des_l = rpy_to_rotmat(float(left_rpy[0]), float(left_rpy[1]), float(left_rpy[2]))
        elif grasp_style == "top":
            r_des_l = rpy_to_rotmat(math.pi * 0.5, 0.0, 0.0)
        else:
            r_des_l = np.eye(3, dtype=np.float64)

        if right_rpy is not None:
            r_des_r = rpy_to_rotmat(float(right_rpy[0]), float(right_rpy[1]), float(right_rpy[2]))
        elif grasp_style == "top":
            r_des_r = rpy_to_rotmat(-math.pi * 0.5, 0.0, 0.0)
        else:
            r_des_r = np.eye(3, dtype=np.float64)

        arm_both = list(range(15, 29))
        active_indices = ([14] + arm_both) if allow_waist else arm_both
        active_dof_adrs = self.body_dof_adrs[active_indices]

        q_nom = q_work.copy()
        q_nom[12:15] = 0.0
        q_nom[15:22] = np.array([-0.65, 0.25, 0.0, 0.85, 0.0, 0.0, 0.0])
        q_nom[22:29] = np.array([-0.65, -0.25, 0.0, 0.85, 0.0, 0.0, 0.0])

        j_min = self.body_jnt_min.copy() + 0.02
        j_max = self.body_jnt_max.copy() - 0.02
        j_min[14], j_max[14] = -0.20, 0.34

        def _run_coupled(q_seed: np.ndarray):
            qw = q_seed.copy()
            jacp_l = np.zeros((3, self.model.nv), dtype=np.float64)
            jacr_l = np.zeros((3, self.model.nv), dtype=np.float64)
            jacp_r = np.zeros((3, self.model.nv), dtype=np.float64)
            jacr_r = np.zeros((3, self.model.nv), dtype=np.float64)
            jacrw_l = np.zeros((3, self.model.nv), dtype=np.float64)
            jacrw_r = np.zeros((3, self.model.nv), dtype=np.float64)

            damping = 0.035
            null_gain = 0.04
            n_act = len(active_indices)
            eye_act = np.eye(n_act, dtype=np.float64)
            w_reg = np.full(n_act, damping * damping, dtype=np.float64)
            if allow_waist:
                w_reg[0] *= 3.0  # waist_pitch regularization

            for _ in range(max_iters):
                self.sync_state(qw, base_quat_wxyz)
                if use_palm_center:
                    cur_l = self.data.xpos[self.left_base_bid] + self.data.xmat[self.left_base_bid].reshape(3, 3) @ LEFT_PALM_OFFSET_IN_BASE
                    cur_r = self.data.xpos[self.right_base_bid] + self.data.xmat[self.right_base_bid].reshape(3, 3) @ RIGHT_PALM_OFFSET_IN_BASE
                    mujoco.mj_jac(self.model, self.data, jacp_l, jacr_l, cur_l, self.left_base_bid)
                    mujoco.mj_jac(self.model, self.data, jacp_r, jacr_r, cur_r, self.right_base_bid)
                else:
                    cur_l = self.data.xpos[self.left_wrist_bid].copy()
                    cur_r = self.data.xpos[self.right_wrist_bid].copy()
                    mujoco.mj_jacBody(self.model, self.data, jacp_l, jacr_l, self.left_wrist_bid)
                    mujoco.mj_jacBody(self.model, self.data, jacp_r, jacr_r, self.right_wrist_bid)

                mujoco.mj_jacBody(self.model, self.data, None, jacrw_l, self.left_wrist_bid)
                mujoco.mj_jacBody(self.model, self.data, None, jacrw_r, self.right_wrist_bid)

                ep_l = tgt_l - cur_l
                ep_r = tgt_r - cur_r
                er_l = rotmat_error_vec(self.data.xmat[self.left_wrist_bid].reshape(3, 3), r_des_l)
                er_r = rotmat_error_vec(self.data.xmat[self.right_wrist_bid].reshape(3, 3), r_des_r)

                if max(np.linalg.norm(ep_l), np.linalg.norm(ep_r)) < 1.0e-3 and max(np.linalg.norm(er_l), np.linalg.norm(er_r)) < 0.025:
                    break

                j_full = np.vstack([
                    jacp_l[:, active_dof_adrs],
                    jacrw_l[:, active_dof_adrs] * orientation_weight,
                    jacp_r[:, active_dof_adrs],
                    jacrw_r[:, active_dof_adrs] * orientation_weight,
                ])
                e_full = np.concatenate([ep_l, er_l * orientation_weight, ep_r, er_r * orientation_weight])

                j_pinv = np.linalg.solve(j_full.T @ j_full + np.diag(w_reg), j_full.T)
                dq_task = j_pinv @ e_full
                dq_null = (eye_act - j_pinv @ j_full) @ (null_gain * (q_nom[active_indices] - qw[active_indices]))
                dq = np.clip(dq_task + dq_null, -0.15, 0.15)
                qw[active_indices] = np.clip(qw[active_indices] + dq, j_min[active_indices], j_max[active_indices])

            self.sync_state(qw, base_quat_wxyz)
            fl = (
                self.data.xpos[self.left_base_bid] + self.data.xmat[self.left_base_bid].reshape(3, 3) @ LEFT_PALM_OFFSET_IN_BASE
                if use_palm_center else self.data.xpos[self.left_wrist_bid].copy()
            )
            fr = (
                self.data.xpos[self.right_base_bid] + self.data.xmat[self.right_base_bid].reshape(3, 3) @ RIGHT_PALM_OFFSET_IN_BASE
                if use_palm_center else self.data.xpos[self.right_wrist_bid].copy()
            )
            el = float(np.linalg.norm(tgt_l - fl))
            er = float(np.linalg.norm(tgt_r - fr))
            return qw, fl, fr, el, er

        with self._mj_lock:
            q_best, fl, fr, el, er = _run_coupled(q_work)
            if max(el, er) > 0.015:
                q_s2 = q_work.copy()
                q_s2[15:22] = np.array([-0.75, 0.25, 0.0, 0.95, 0.0, 0.0, 0.0])
                q_s2[22:29] = np.array([-0.75, -0.25, 0.0, 0.95, 0.0, 0.0, 0.0])
                if allow_waist:
                    q_s2[14] = max(q_s2[14], 0.10)
                q2, fl2, fr2, el2, er2 = _run_coupled(q_s2)
                if max(el2, er2) < max(el, er) - 0.003:
                    q_best, fl, fr, el, er = q2, fl2, fr2, el2, er2

        return {
            "ok": max(el, er) < 0.055,
            "upper_body_mj17": q_best[12:29].copy(),
            "left_achieved_xyz": np.round(fl, 4).tolist(),
            "right_achieved_xyz": np.round(fr, 4).tolist(),
            "left_pos_err_m": round(el, 4),
            "right_pos_err_m": round(er, 4),
        }

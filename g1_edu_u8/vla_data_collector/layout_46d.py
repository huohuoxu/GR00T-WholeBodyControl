"""Canonical 46-D state/action packing, grasp-openness proxy, root kinematics, and PIL 224x224
letterboxing strictly aligned with OpenHLM `src/openpi/policies/brainco_layout.py`.

46-D Dual-Action-Expert Vector Layout:
  [0:7]   left_arm (7, rad: shoulder_pitch/roll/yaw, elbow, wrist_roll/pitch/yaw)  <- MuJoCo body_q[15:22]
  [7]     left_grasp_open_proxy (1, [0, 1]: 1.0 = open, 0.0 = closed)
  [8:15]  right_arm (7, rad: shoulder_pitch/roll/yaw, elbow, wrist_roll/pitch/yaw) <- MuJoCo body_q[22:29]
  [15]    right_grasp_open_proxy (1, [0, 1]: 1.0 = open, 0.0 = closed)
  [16:22] left_leg (6, rad: hip_pitch/roll/yaw, knee, ankle_pitch/roll)            <- MuJoCo body_q[0:6]
  [22:28] right_leg (6, rad: hip_pitch/roll/yaw, knee, ankle_pitch/roll)           <- MuJoCo body_q[6:12]
  [28:31] waist (3, rad: yaw, roll, pitch)                                         <- MuJoCo body_q[12:15]
  [31:34] root (3: roll [rad], pitch [rad], yaw_vel [rad/s])                       <- base_quat (wxyz)
  [34:40] left_hand (6, Stark normalized [0=open, 1=closed]: thumb_oc, thumb_lat, index, middle, ring, little)
  [40:46] right_hand (6, Stark normalized [0=open, 1=closed])
"""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation as R

BODY_DIM = 34
HAND_DIM = 12
TOTAL_DIM = 46

LEFT_ARM_SLICE = slice(0, 7)
GRIP_L_IDX = 7
RIGHT_ARM_SLICE = slice(8, 15)
GRIP_R_IDX = 15
LEFT_LEG_SLICE = slice(16, 22)
RIGHT_LEG_SLICE = slice(22, 28)
WAIST_SLICE = slice(28, 31)
ROOT_SLICE = slice(31, 34)
LOWER_WAIST_ROOT_SLICE = slice(16, 34)
LEFT_HAND_SLICE = slice(34, 40)
RIGHT_HAND_SLICE = slice(40, 46)
HAND_SLICE = slice(34, 46)

# MuJoCo / Unitree hardware 29-DoF slices inside `g1_debug["body_q"]`
MUJOCO_LEFT_LEG_SLICE = slice(0, 6)
MUJOCO_RIGHT_LEG_SLICE = slice(6, 12)
MUJOCO_WAIST_SLICE = slice(12, 15)
MUJOCO_LEFT_ARM_SLICE = slice(15, 22)
MUJOCO_RIGHT_ARM_SLICE = slice(22, 29)

# Exclude [1] thumb_lat (opposition pre-shaping angle); use the 5 flexion channels only.
FLEX_CHANNEL_IDXS = (0, 2, 3, 4, 5)
FLEX_WEIGHTS = np.array([0.25, 0.25, 0.20, 0.15, 0.15], dtype=np.float32)

# SONIC default standing posture (used only if body state is unavailable during camera-only dry tests)
SONIC_DEFAULT_ANGLES_29 = np.array(
    [
        -0.312, 0.0, 0.0, 0.669, -0.363, 0.0,  # left_leg (0..5)
        -0.312, 0.0, 0.0, 0.669, -0.363, 0.0,  # right_leg (6..11)
        0.0, 0.0, 0.0,                         # waist (12..14)
        0.2, 0.2, 0.0, 0.6, 0.0, 0.0, 0.0,     # left_arm (15..21)
        0.2, -0.2, 0.0, 0.6, 0.0, 0.0, 0.0,    # right_arm (22..28)
    ],
    dtype=np.float32,
)

MASK_WBT_46 = np.ones(TOTAL_DIM, dtype=np.float32)
MASK_TABLETOP_46 = np.ones(TOTAL_DIM, dtype=np.float32)
MASK_TABLETOP_46[LOWER_WAIST_ROOT_SLICE] = 0.0


def grasp_open_ratio(
    hand6: np.ndarray,
    low: float = 0.0,
    high: float = 0.8,
) -> np.ndarray:
    """Compute OpenHLM grasp openness proxy in [0, 1] (1.0 = open, 0.0 = closed).

    Matches `openpi.policies.brainco_layout.grasp_open_ratio` verbatim.
    """
    arr = np.asarray(hand6, dtype=np.float32)
    if arr.shape[-1] != 6:
        raise ValueError(f"Expected hand6 last dim == 6, got shape {arr.shape}")
    flex = arr[..., list(FLEX_CHANNEL_IDXS)]
    denom = max(float(high) - float(low), 1e-6)
    c = np.clip((flex - float(low)) / denom, 0.0, 1.0)
    closure = np.sum(c * FLEX_WEIGHTS, axis=-1)
    return np.clip(1.0 - closure, 0.0, 1.0).astype(np.float32)


def quat_wxyz_to_euler_xyz(quats_wxyz: np.ndarray) -> np.ndarray:
    """Convert Unitree/MuJoCo `(qw, qx, qy, qz)` quaternion(s) `[..., 4]` to intrinsic XYZ `(roll, pitch, yaw)`."""
    q = np.asarray(quats_wxyz, dtype=np.float64)
    if q.shape[-1] != 4:
        raise ValueError(f"Expected quaternion last dim == 4, got shape {q.shape}")
    orig_shape = q.shape[:-1]
    q_xyzw = q[..., [1, 2, 3, 0]].reshape(-1, 4)
    norms = np.linalg.norm(q_xyzw, axis=-1, keepdims=True)
    q_xyzw = np.where(norms > 1e-8, q_xyzw / np.maximum(norms, 1e-8), np.array([0.0, 0.0, 0.0, 1.0]))
    eulers = R.from_quat(q_xyzw).as_euler("xyz", degrees=False)
    return eulers.reshape(*orig_shape, 3).astype(np.float32)


def compute_root_rpy_yawvel_from_wxyz(
    quats_wxyz: np.ndarray,
    fps: float = 30.0,
) -> np.ndarray:
    """Convert `[T, 4]` `wxyz` quaternions to `[T, 3]` `(roll, pitch, yaw_vel)` matching OpenHLM."""
    eulers = quat_wxyz_to_euler_xyz(quats_wxyz)  # [T, 3]
    roll = eulers[:, 0]
    pitch = eulers[:, 1]
    yaw = eulers[:, 2].astype(np.float64)
    yaw_vel = np.zeros_like(roll, dtype=np.float32)
    if len(yaw) > 1:
        delta_yaw = yaw[1:] - yaw[:-1]
        delta_yaw = (delta_yaw + np.pi) % (2.0 * np.pi) - np.pi
        yaw_vel[1:] = (delta_yaw * float(fps)).astype(np.float32)
    return np.stack([roll, pitch, yaw_vel], axis=-1).astype(np.float32)


def assemble_frame_46_from_mujoco29(
    body_q_29: np.ndarray,
    root_3: np.ndarray,
    hand_12: np.ndarray,
    *,
    hand_low: float = 0.0,
    hand_high: float = 0.8,
) -> np.ndarray:
    """Pack MuJoCo-order `body_q_29` (`[..., 29]`), `root_3` (`[..., 3]`), and Stark-order
    `hand_12` (`[..., 12]` in `[0=open, 1=closed]`) into canonical 46-D OpenHLM layout.
    """
    bq = np.asarray(body_q_29, dtype=np.float32)
    rt = np.asarray(root_3, dtype=np.float32)
    h12 = np.clip(np.asarray(hand_12, dtype=np.float32), 0.0, 1.0)
    if bq.shape[-1] != 29:
        raise ValueError(f"Expected body_q_29 last dim == 29, got {bq.shape}")
    if rt.shape[-1] != 3:
        raise ValueError(f"Expected root_3 last dim == 3, got {rt.shape}")
    if h12.shape[-1] != 12:
        raise ValueError(f"Expected hand_12 last dim == 12, got {h12.shape}")

    lh = h12[..., 0:6]
    rh = h12[..., 6:12]
    gl = grasp_open_ratio(lh, low=hand_low, high=hand_high)[..., None]
    gr = grasp_open_ratio(rh, low=hand_low, high=hand_high)[..., None]
    return np.concatenate(
        [
            bq[..., MUJOCO_LEFT_ARM_SLICE],   # [0:7]
            gl,                                # [7]
            bq[..., MUJOCO_RIGHT_ARM_SLICE],  # [8:15]
            gr,                                # [15]
            bq[..., MUJOCO_LEFT_LEG_SLICE],   # [16:22]
            bq[..., MUJOCO_RIGHT_LEG_SLICE],  # [22:28]
            bq[..., MUJOCO_WAIST_SLICE],      # [28:31]
            rt,                                # [31:34]
            lh,                                # [34:40]
            rh,                                # [40:46]
        ],
        axis=-1,
    ).astype(np.float32)


def build_episode_state_action_46d(
    body_q_seq: np.ndarray,
    base_quat_wxyz_seq: np.ndarray,
    hand_state_12_seq: np.ndarray,
    hand_cmd_12_seq: np.ndarray,
    *,
    fps: float = 30.0,
    lookahead: int = 1,
    mask_mode: str = "wbt",
    hand_low: float = 0.0,
    hand_high: float = 0.8,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build `(state_46 [T, 46], actions_46 [T, 46], mask_46 [46])` for one real-robot episode.

    - `state[t]`: measured `body_q[t]`, `root_rpy_yawvel[t]`, measured `hand_state_12[t]` (+ grasp proxy).
    - `actions[t]`:
        * Body `[0:34]` (except `[7, 15]`): realized kinematic reference `t + lookahead` (`lookahead=1` @ 30 Hz
          = `+33.3 ms`, matching `UnifoLM_WBT` training conversion & seamless across PLANNER <-> SMPL POSE).
        * Hand `[34:46]` + grasp proxies `[7, 15]`: commanded 6-DoF Stark target `hand_cmd_12[t]` so
          `FORCE_HOLD` clamping intent is preserved.
    """
    bq = np.asarray(body_q_seq, dtype=np.float32)
    quats = np.asarray(base_quat_wxyz_seq, dtype=np.float64)
    hs = np.clip(np.asarray(hand_state_12_seq, dtype=np.float32), 0.0, 1.0)
    hc = np.clip(np.asarray(hand_cmd_12_seq, dtype=np.float32), 0.0, 1.0)

    n_t = bq.shape[0]
    if n_t < 1:
        raise ValueError("Episode must contain at least 1 frame")

    root_seq = compute_root_rpy_yawvel_from_wxyz(quats, fps=fps)  # [T, 3]
    state_46 = assemble_frame_46_from_mujoco29(
        bq, root_seq, hs, hand_low=hand_low, hand_high=hand_high
    )

    k = max(0, int(lookahead))
    target_idx = np.minimum(np.arange(n_t) + k, n_t - 1)
    actions_46 = assemble_frame_46_from_mujoco29(
        bq[target_idx], root_seq[target_idx], hc, hand_low=hand_low, hand_high=hand_high
    )

    mode_key = str(mask_mode or "wbt").strip().lower()
    if mode_key == "tabletop":
        mask_46 = MASK_TABLETOP_46.copy()
    else:
        mask_46 = MASK_WBT_46.copy()

    return state_46, actions_46, mask_46


def resize_with_pad_rgb224(
    bgr_or_rgb: np.ndarray,
    *,
    is_bgr: bool = True,
    target_size: int = 224,
) -> np.ndarray:
    """Aspect-preserving PIL Bilinear letterbox resize to `(target_size, target_size, 3)` RGB `uint8`.

    Matches `openpi_client.image_tools.resize_with_pad` (black zero padding centered).
    """
    arr = np.asarray(bgr_or_rgb)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 image, got shape {arr.shape}")
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    rgb = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB) if is_bgr else arr

    cur_h, cur_w = rgb.shape[:2]
    if cur_h == target_size and cur_w == target_size:
        return np.ascontiguousarray(rgb)

    ratio = max(cur_w / float(target_size), cur_h / float(target_size))
    new_w = max(1, int(cur_w / ratio))
    new_h = max(1, int(cur_h / ratio))

    pil_img = Image.fromarray(rgb, mode="RGB")
    resized = pil_img.resize((new_w, new_h), resample=Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (target_size, target_size), (0, 0, 0))
    pad_x = max(0, (target_size - new_w) // 2)
    pad_y = max(0, (target_size - new_h) // 2)
    canvas.paste(resized, (pad_x, pad_y))
    return np.asarray(canvas, dtype=np.uint8)

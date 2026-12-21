"""Hardware-aligned constants, unit conversions, and gesture presets for BrainCo Revo2 hands.

Channel ordering (indices 0..5) matches the physical BrainCo Stark RS-485 / ROS2 protocol
(`ros2_stark_msgs/msg/SetMotorMulti` and `unitree-g1-brainco-hand` Hand class):
  [0] thumb_flex : thumb_proximal_joint    (0.0 ~ 1.04720 rad <-> 0 ~ 1000)
  [1] thumb_aux  : thumb_metacarpal_joint  (0.0 ~ 1.55334 rad <-> 0 ~ 1000)
  [2] index      : index_proximal_joint    (0.0 ~ 1.41000 rad <-> 0 ~ 1000)
  [3] middle     : middle_proximal_joint   (0.0 ~ 1.41000 rad <-> 0 ~ 1000)
  [4] ring       : ring_proximal_joint     (0.0 ~ 1.41000 rad <-> 0 ~ 1000)
  [5] pinky      : pinky_proximal_joint    (0.0 ~ 1.41000 rad <-> 0 ~ 1000)
"""

from typing import Dict
import numpy as np

LEFT_SLAVE_ID = 126   # 0x7E (default RS-485 slave ID for Revo2 left hand)
RIGHT_SLAVE_ID = 127  # 0x7F (default RS-485 slave ID for Revo2 right hand)

JOINT_LABELS = ["thumb_flex", "thumb_aux", "index", "middle", "ring", "pinky"]
FINGER_NAMES = ["thumb", "index", "middle", "ring", "pinky"]

UPPER_LIMITS_RAD = np.array([1.04720, 1.55334, 1.41, 1.41, 1.41, 1.41], dtype=np.float64)

# Standard hand gestures in Stark-aligned 6-DOF order:
# [thumb_flex, thumb_aux(abduct), index, middle, ring, pinky] (radians)
# Note: thumb_flex is kept <= 0.5236 rad (Stark <= 500) for real Revo2 hardware safety.
PRESET_POSES_RAD: Dict[str, np.ndarray] = {
    "open":  np.array([0.00, 0.00, 0.00, 0.00, 0.00, 0.00], dtype=np.float64),
    "pinch": np.array([0.48, 1.01, 0.88, 0.00, 0.00, 0.00], dtype=np.float64),
    "ok":    np.array([0.48, 1.01, 0.88, 0.15, 0.10, 0.05], dtype=np.float64),
    "point": np.array([0.50, 0.85, 0.00, 1.25, 1.25, 1.25], dtype=np.float64),
    "fist":  np.array([0.52, 0.99, 1.20, 1.20, 1.20, 1.20], dtype=np.float64),
}


def rad_to_stark1000(q_rad: np.ndarray) -> np.ndarray:
    """Convert 6-DOF joint angles in radians to Stark SDK uint16 range [0, 1000]."""
    arr = np.asarray(q_rad, dtype=np.float64)
    ratio = np.clip(arr / UPPER_LIMITS_RAD, 0.0, 1.0)
    return np.rint(ratio * 1000.0).astype(np.int32)


def stark1000_to_rad(pos_1000: np.ndarray) -> np.ndarray:
    """Convert Stark SDK [0, 1000] positions to 6-DOF joint angles in radians."""
    arr = np.asarray(pos_1000, dtype=np.float64)
    ratio = np.clip(arr / 1000.0, 0.0, 1.0)
    return ratio * UPPER_LIMITS_RAD

"""Real-robot ROS2 Humble backend for BrainCo Revo2 Tactile hands on Unitree G1 EDU U8.

Interfaces directly with `external_dependencies/unitree-g1-brainco-hand/ros2_stark_ws`
(`ros2 launch ros2_stark_controller_new stark_launch.py`), using dual RS-485 serial ports:
  - Left hand  (namespace `/left_hand`,  slave_id = 126 / 0x7E)
  - Right hand (namespace `/right_hand`, slave_id = 127 / 0x7F)
"""

from threading import Lock, Thread
import time
from typing import Any, Dict, Optional
import numpy as np

from g1_edu_u8.revo2_hand.constants import (
    FINGER_NAMES,
    LEFT_SLAVE_ID,
    RIGHT_SLAVE_ID,
    UPPER_LIMITS_RAD,
    rad_to_stark1000,
    stark1000_to_rad,
)


class RealRevo2Backend:
    """ROS2 Stark controller client matching SimRevo2Backend's exact interface."""

    def __init__(
        self,
        left_ns: str = "/left_hand",
        right_ns: str = "/right_hand",
        left_slave_id: int = LEFT_SLAVE_ID,
        right_slave_id: int = RIGHT_SLAVE_ID,
        default_speed: int = 990,
    ):
        try:
            import rclpy
            from rclpy.executors import SingleThreadedExecutor
            from ros2_stark_msgs.msg import MotorStatus, SetMotorMulti, TouchStatus
        except ImportError as exc:
            raise RuntimeError(
                "未能导入 ROS2 `rclpy` 或 `ros2_stark_msgs`！\n"
                "实机模式请在系统终端（退出 .venv_sim）先加载 ROS2 与强脑驱动工作空间：\n"
                "  source /opt/ros/humble/setup.bash\n"
                "  source external_dependencies/unitree-g1-brainco-hand/ros2_stark_ws/install/setup.bash"
            ) from exc

        self._rclpy = rclpy
        self._SetMotorMulti = SetMotorMulti
        self.left_slave_id = int(left_slave_id)
        self.right_slave_id = int(right_slave_id)
        self.default_speed = int(default_speed)

        self._owns_rclpy = not rclpy.ok()
        if self._owns_rclpy:
            rclpy.init()

        self._node = rclpy.create_node("g1_edu_u8_revo2_hand_client")
        l_prefix = left_ns.rstrip("/")
        r_prefix = right_ns.rstrip("/")

        self._pub_left = self._node.create_publisher(
            SetMotorMulti, f"{l_prefix}/set_motor_multi_{self.left_slave_id}", 10
        )
        self._pub_right = self._node.create_publisher(
            SetMotorMulti, f"{r_prefix}/set_motor_multi_{self.right_slave_id}", 10
        )

        self._lock = Lock()
        self._start_ts = time.monotonic()
        self._left_pos_1000 = np.zeros(6, dtype=np.int32)
        self._right_pos_1000 = np.zeros(6, dtype=np.int32)
        self._left_target_rad = np.zeros(6, dtype=np.float64)
        self._right_target_rad = np.zeros(6, dtype=np.float64)
        self._touch_forces: Dict[str, float] = {
            f"{s}_{f}_touch": 0.0 for s in ("left", "right") for f in FINGER_NAMES
        }
        self._touch_detail: Dict[str, Dict[str, Any]] = {}

        self._node.create_subscription(
            MotorStatus, f"{l_prefix}/motor_status_{self.left_slave_id}", self._on_left_motor, 10
        )
        self._node.create_subscription(
            MotorStatus, f"{r_prefix}/motor_status_{self.right_slave_id}", self._on_right_motor, 10
        )
        self._node.create_subscription(
            TouchStatus, f"{l_prefix}/touch_status_{self.left_slave_id}", self._on_left_touch, 10
        )
        self._node.create_subscription(
            TouchStatus, f"{r_prefix}/touch_status_{self.right_slave_id}", self._on_right_touch, 10
        )

        self._running = True
        self._executor = SingleThreadedExecutor()
        self._executor.add_node(self._node)
        self._spin_thread = Thread(target=self._spin_loop, daemon=True, name="RealRevo2RosSpin")
        self._spin_thread.start()
        time.sleep(0.15)

    def _spin_loop(self):
        while self._running and self._rclpy.ok():
            self._executor.spin_once(timeout_sec=0.05)

    def _on_left_motor(self, msg):
        with self._lock:
            self._left_pos_1000 = np.asarray(msg.positions[:6], dtype=np.int32)

    def _on_right_motor(self, msg):
        with self._lock:
            self._right_pos_1000 = np.asarray(msg.positions[:6], dtype=np.int32)

    def _parse_touch(self, side: str, msg):
        with self._lock:
            for idx, finger in enumerate(FINGER_NAMES):
                if idx >= len(msg.data):
                    break
                item = msg.data[idx]
                normal_sum = float(item.normal_force1 + item.normal_force2 + item.normal_force3)
                key = f"{side}_{finger}_touch"
                self._touch_forces[key] = normal_sum
                self._touch_detail[key] = {
                    "normal": [int(item.normal_force1), int(item.normal_force2), int(item.normal_force3)],
                    "tangential": [
                        int(item.tangential_force1),
                        int(item.tangential_force2),
                        int(item.tangential_force3),
                    ],
                    "mutual_proximity": int(item.mutual_proximity),
                    "status": int(item.status),
                }

    def _on_left_touch(self, msg):
        self._parse_touch("left", msg)

    def _on_right_touch(self, msg):
        self._parse_touch("right", msg)

    def get_state(self) -> Dict[str, Any]:
        with self._lock:
            l1000 = self._left_pos_1000.copy()
            r1000 = self._right_pos_1000.copy()
            lt = self._left_target_rad.copy()
            rt = self._right_target_rad.copy()
            tf = dict(self._touch_forces)
            td = dict(self._touch_detail)
        return {
            "backend": "real",
            "timestamp": time.monotonic() - self._start_ts,
            "left_q_rad": stark1000_to_rad(l1000),
            "right_q_rad": stark1000_to_rad(r1000),
            "left_target_rad": lt,
            "right_target_rad": rt,
            "left_pos_1000": l1000,
            "right_pos_1000": r1000,
            "left_q_all": {},
            "right_q_all": {},
            "touch_forces": tf,
            "touch_detail": td,
            "touch_unit": "raw",
        }

    def set_targets_rad(
        self,
        left_rad: Optional[np.ndarray] = None,
        right_rad: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        if left_rad is not None:
            l_clip = np.clip(np.asarray(left_rad, dtype=np.float64), 0.0, UPPER_LIMITS_RAD)
            l_1000 = rad_to_stark1000(l_clip)
            msg = self._SetMotorMulti()
            msg.slave_id = self.left_slave_id
            msg.mode = 6  # Position + target speed mode on Revo2
            msg.positions = [int(v) for v in l_1000]
            msg.speeds = [self.default_speed] * 6
            self._pub_left.publish(msg)
            with self._lock:
                self._left_target_rad = l_clip

        if right_rad is not None:
            r_clip = np.clip(np.asarray(right_rad, dtype=np.float64), 0.0, UPPER_LIMITS_RAD)
            r_1000 = rad_to_stark1000(r_clip)
            msg = self._SetMotorMulti()
            msg.slave_id = self.right_slave_id
            msg.mode = 6
            msg.positions = [int(v) for v in r_1000]
            msg.speeds = [self.default_speed] * 6
            self._pub_right.publish(msg)
            with self._lock:
                self._right_target_rad = r_clip

        return self.get_state()

    def close(self):
        self._running = False
        if self._spin_thread.is_alive():
            self._spin_thread.join(timeout=0.3)
        try:
            self._executor.remove_node(self._node)
            self._node.destroy_node()
            if self._owns_rclpy and self._rclpy.ok():
                self._rclpy.shutdown()
        except Exception:
            pass

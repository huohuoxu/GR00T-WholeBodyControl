"""ZMQ bridge to SONIC C++ g1_deploy_onnx_ref (--input-type zmq_manager).

Handles:
1. 50 Hz command/planner/pose publishing on tcp://*:5556 (HEADER_SIZE=1280 packed protocol).
2. Automatic remapping between MuJoCo 17-DOF upper-body joint order (q_mj[12:29]) and
   SONIC C++ ZMQManager's IsaacLab-interleaved 17-DOF order.
3. Non-blocking background subscription to tcp://127.0.0.1:5557 (g1_debug msgpack stream)
   for live 29-DOF body_q, base_quat, init_base_quat, and heading tracking.
"""

from __future__ import annotations

from collections import deque
import json
import math
import struct
import threading
import time
from typing import Any, Dict, Optional, Sequence

import msgpack
import numpy as np
import zmq

HEADER_SIZE = 1280  # Must match C++ ZMQPackedMessageSubscriber::HEADER_SIZE

# From policy_parameters.hpp:
# upper_body_joint_isaaclab_order_in_mujoco_index =
#   [12, 13, 14, 15, 22, 16, 23, 17, 24, 18, 25, 19, 26, 20, 27, 21, 28]
# Relative to MuJoCo upper-body slice q_mj[12:29] (indices 0..16):
#   0: waist_yaw (12), 1: waist_roll (13), 2: waist_pitch (14),
#   3..9: left arm (15..21), 10..16: right arm (22..28)
MUJOCO_UPPER17_TO_SONIC_ISAAC17 = [
    0, 1, 2,
    3, 10,
    4, 11,
    5, 12,
    6, 13,
    7, 14,
    8, 15,
    9, 16,
]

# Natural comfortable default arm pose during locomotion (in MuJoCo upper-17 order:
# [waist_y, waist_r, waist_p, L_sh_p, L_sh_r, L_sh_y, L_elb, L_wr_r, L_wr_p, L_wr_y,
#  R_sh_p, R_sh_r, R_sh_y, R_elb, R_wr_r, R_wr_p, R_wr_y])
DEFAULT_UPPER17_MUJOCO = np.array(
    [
        0.0, 0.0, 0.0,
        0.05, 0.22, 0.0, 0.75, 0.0, 0.0, 0.0,
        0.05, -0.22, 0.0, 0.75, 0.0, 0.0, 0.0,
    ],
    dtype=np.float64,
)


def quat_wxyz_to_yaw(q: Sequence[float]) -> float:
    """Extract yaw angle (rad, Z-up) from quaternion (w, x, y, z)."""
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


def wrap_angle(rad: float) -> float:
    return (rad + math.pi) % (2.0 * math.pi) - math.pi


def mujoco_upper17_to_isaac17(q_upper_mj17: Sequence[float]) -> np.ndarray:
    arr = np.asarray(q_upper_mj17, dtype=np.float32).reshape(17)
    return arr[MUJOCO_UPPER17_TO_SONIC_ISAAC17]


class SonicZmqBridge:
    """Bidirectional ZMQ bridge to g1_deploy_onnx_ref (--input-type zmq_manager)."""

    def __init__(
        self,
        cmd_bind_host: str = "*",
        cmd_port: int = 5556,
        debug_host: str = "127.0.0.1",
        debug_port: int = 5557,
        debug_topic: str = "g1_debug",
    ):
        self.ctx = zmq.Context()

        # PUB socket -> g1_deploy_onnx_ref subscribes to tcp://localhost:5556
        self.pub = self.ctx.socket(zmq.PUB)
        self.pub.setsockopt(zmq.SNDHWM, 10)
        self.pub.setsockopt(zmq.LINGER, 0)
        self.cmd_endpoint = f"tcp://{cmd_bind_host}:{cmd_port}"
        self.pub.bind(self.cmd_endpoint)

        # SUB socket <- g1_deploy_onnx_ref publishes telemetry on tcp://*:5557
        self.debug_endpoint = f"tcp://{debug_host}:{debug_port}"
        self.debug_topic = debug_topic.encode("utf-8")
        self.sub = self.ctx.socket(zmq.SUB)
        self.sub.setsockopt(zmq.RCVHWM, 5)
        self.sub.setsockopt(zmq.LINGER, 0)
        self.sub.setsockopt(zmq.SUBSCRIBE, self.debug_topic)
        self.sub.connect(self.debug_endpoint)

        self._lock = threading.Lock()
        self._debug_history = deque(maxlen=256)
        self._latest_debug: Dict[str, Any] = {}
        self._last_debug_ts: float = 0.0
        self._running = True
        self._sub_thread = threading.Thread(target=self._debug_recv_loop, daemon=True)
        self._sub_thread.start()

    def _pack_message(self, topic: bytes, header: Dict[str, Any], payload: bytes) -> bytes:
        header_json = json.dumps(header, separators=(",", ":")).encode("utf-8")
        if len(header_json) > HEADER_SIZE:
            raise ValueError(f"ZMQ packed header exceeds {HEADER_SIZE} bytes: {len(header_json)}")
        header_bytes = header_json + b"\x00" * (HEADER_SIZE - len(header_json))
        return topic + header_bytes + payload

    def send_command(
        self,
        start: bool,
        stop: bool = False,
        planner: bool = True,
        delta_heading: Optional[float] = None,
    ) -> None:
        fields = [
            {"name": "start", "dtype": "u8", "shape": [1]},
            {"name": "stop", "dtype": "u8", "shape": [1]},
            {"name": "planner", "dtype": "u8", "shape": [1]},
        ]
        data = struct.pack(
            "BBB",
            1 if start else 0,
            1 if stop else 0,
            1 if planner else 0,
        )
        if delta_heading is not None:
            fields.append({"name": "delta_heading", "dtype": "f32", "shape": [1]})
            data += struct.pack("<f", float(delta_heading))

        header = {"v": 1, "endian": "le", "count": 1, "fields": fields}
        self.pub.send(self._pack_message(b"command", header, data))

    def send_planner(
        self,
        mode: int,
        movement_world: Sequence[float],
        facing_world: Sequence[float],
        speed: float = -1.0,
        height: float = -1.0,
        upper_body_pos_mj17: Optional[Sequence[float]] = None,
        upper_body_vel_mj17: Optional[Sequence[float]] = None,
    ) -> None:
        fields = [
            {"name": "mode", "dtype": "i32", "shape": [1]},
            {"name": "movement", "dtype": "f32", "shape": [3]},
            {"name": "facing", "dtype": "f32", "shape": [3]},
            {"name": "speed", "dtype": "f32", "shape": [1]},
            {"name": "height", "dtype": "f32", "shape": [1]},
        ]
        mv = [float(movement_world[0]), float(movement_world[1]), float(movement_world[2])]
        fc = [float(facing_world[0]), float(facing_world[1]), float(facing_world[2])]
        data = struct.pack("<iffffffff", int(mode), mv[0], mv[1], mv[2], fc[0], fc[1], fc[2], float(speed), float(height))

        if upper_body_pos_mj17 is not None:
            fields.append({"name": "upper_body_position", "dtype": "f32", "shape": [17]})
            ub_isaac = mujoco_upper17_to_isaac17(upper_body_pos_mj17)
            data += ub_isaac.tobytes()

        if upper_body_vel_mj17 is not None:
            fields.append({"name": "upper_body_velocity", "dtype": "f32", "shape": [17]})
            ub_vel_isaac = mujoco_upper17_to_isaac17(upper_body_vel_mj17)
            data += ub_vel_isaac.tobytes()

        header = {"v": 1, "endian": "le", "count": 1, "fields": fields}
        self.pub.send(self._pack_message(b"planner", header, data))

    def _debug_recv_loop(self) -> None:
        poller = zmq.Poller()
        poller.register(self.sub, zmq.POLLIN)
        prefix_len = len(self.debug_topic)
        while self._running:
            try:
                socks = dict(poller.poll(100))
                if self.sub not in socks:
                    continue
                raw = self.sub.recv(flags=zmq.NOBLOCK)
                ts = time.time()
                if len(raw) <= prefix_len:
                    continue
                payload = msgpack.unpackb(raw[prefix_len:], raw=False)
                if isinstance(payload, dict) and "body_q" in payload:
                    with self._lock:
                        self._latest_debug = payload
                        self._last_debug_ts = ts
                        self._debug_history.append((ts, payload.copy()))
            except Exception:
                time.sleep(0.05)

    def get_robot_state(self) -> Dict[str, Any]:
        with self._lock:
            dbg = self._latest_debug
            ts = self._last_debug_ts
        age_s = time.time() - ts if ts > 0 else 999.0
        return self._format_robot_state(dbg if age_s < 1.0 else {}, ts, age_s)

    def get_state_at(self, frame_ts: float, max_skew_s: float = 0.15) -> Dict[str, Any]:
        """Match wall-clock receipt times. Historical matches may be older than live telemetry."""
        try:
            frame_ts = float(frame_ts)
        except (TypeError, ValueError, OverflowError):
            frame_ts = 0.
        ts, dbg = 0., {}
        if math.isfinite(frame_ts) and frame_ts > 0:
            with self._lock:
                ts, dbg = min(self._debug_history, key=lambda item: abs(item[0] - frame_ts),
                              default=(0., {}))
        skew = ts - frame_ts if dbg else None
        # Account for rounding when adding a fractional second to a wall-clock timestamp.
        synced = skew is not None and abs(skew) <= max_skew_s + math.ulp(ts)
        state = self._format_robot_state(dbg if synced else {}, ts, time.time() - ts if ts else 999.)
        return dict(state, sync_ok=synced, pose_image_skew_ms=round(skew * 1000., 2)
                    if skew is not None else None)

    @staticmethod
    def _format_robot_state(dbg, ts, age_s):
        if "body_q" not in dbg:
            return {
                "connected": False,
                "debug_ts": ts,
                "index": 0,
                "age_s": round(age_s, 3),
                "body_q": np.zeros(29, dtype=np.float64),
                "body_dq": np.zeros(29, dtype=np.float64),
                "base_quat": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
                "init_base_quat": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
                "yaw_world_rad": 0.0,
                "yaw_rel_init_rad": 0.0,
            }

        body_q = np.asarray(dbg.get("body_q", np.zeros(29)), dtype=np.float64)
        body_dq = np.asarray(dbg.get("body_dq", np.zeros(29)), dtype=np.float64)
        base_quat = np.asarray(dbg.get("base_quat", [1.0, 0.0, 0.0, 0.0]), dtype=np.float64)
        init_quat = np.asarray(dbg.get("init_base_quat", base_quat), dtype=np.float64)
        yaw_world = quat_wxyz_to_yaw(base_quat)
        yaw_init = quat_wxyz_to_yaw(init_quat)
        # Expose both world IMU yaw and heading-zeroed relative yaw (initial heading = +X)
        yaw_rel = wrap_angle(yaw_world - yaw_init)
        return {
            "connected": True,
            "debug_ts": ts,
            "age_s": round(age_s, 3),
            "index": int(dbg.get("index", 0)),
            "body_q": body_q,
            "body_dq": body_dq,
            "base_quat": base_quat,
            "init_base_quat": init_quat,
            "yaw_world_rad": yaw_world,
            "yaw_rel_init_rad": yaw_rel,
        }

    def close(self) -> None:
        self._running = False
        try:
            self.sub.close()
            self.pub.close()
            self.ctx.term()
        except Exception:
            pass

"""Lightweight ZMQ bridge for BrainCo Revo2 Tactile 5-finger hands in MuJoCo.

Channel ordering (0..5) is aligned 100% with the real BrainCo Stark RS-485/ROS2 SDK
(`ros2_stark_msgs/msg/SetMotorMulti` uint16[6] positions in 0..1000):
  [0] thumb_proximal_joint    (thumb_flex : 0 ~ 1.04720 rad <-> 0 ~ 1000)
  [1] thumb_metacarpal_joint  (thumb_aux  : 0 ~ 1.55334 rad <-> 0 ~ 1000)
  [2] index_proximal_joint    (index      : 0 ~ 1.41000 rad <-> 0 ~ 1000)
  [3] middle_proximal_joint   (middle     : 0 ~ 1.41000 rad <-> 0 ~ 1000)
  [4] ring_proximal_joint     (ring       : 0 ~ 1.41000 rad <-> 0 ~ 1000)
  [5] pinky_proximal_joint    (pinky      : 0 ~ 1.41000 rad <-> 0 ~ 1000)
"""

from threading import RLock, Thread
from typing import Any, Dict, Optional
import numpy as np
import zmq

REVO2_ACTIVE_SUFFIXES = [
    "thumb_proximal_joint",    # 0: thumb flexion   (0 ~ 1.04720 rad)
    "thumb_metacarpal_joint",  # 1: thumb abduction (0 ~ 1.55334 rad)
    "index_proximal_joint",    # 2: index flexion   (0 ~ 1.41 rad)
    "middle_proximal_joint",   # 3: middle flexion  (0 ~ 1.41 rad)
    "ring_proximal_joint",     # 4: ring flexion    (0 ~ 1.41 rad)
    "pinky_proximal_joint",    # 5: pinky flexion   (0 ~ 1.41 rad)
]

REVO2_ALL_SUFFIXES = [
    "thumb_proximal_joint",
    "thumb_distal_joint",
    "thumb_metacarpal_joint",
    "index_proximal_joint",
    "index_distal_joint",
    "middle_proximal_joint",
    "middle_distal_joint",
    "ring_proximal_joint",
    "ring_distal_joint",
    "pinky_proximal_joint",
    "pinky_distal_joint",
]

REVO2_UPPER_LIMITS = np.array([1.04720, 1.55334, 1.41, 1.41, 1.41, 1.41], dtype=np.float64)

REVO2_TOUCH_SENSORS = [
    "left_thumb_touch",
    "left_index_touch",
    "left_middle_touch",
    "left_ring_touch",
    "left_pinky_touch",
    "right_thumb_touch",
    "right_index_touch",
    "right_middle_touch",
    "right_ring_touch",
    "right_pinky_touch",
]


def external_touch_forces(model, data, sensor_bodies, forces):
    """Gate touch readings by contact with a body outside the robot.

    A closed hand can press its own fingertips together. MuJoCo touch
    sensors include these forces and report contacts on welded links too.
    """
    if not any(forces.values()):
        return forces
    bodies = model.geom_bodyid[data.contact.geom]
    roots = model.body_rootid[bodies]
    external = bodies[roots[:, 0] != roots[:, 1]]
    touched = set(model.body_weldid[external].flat)
    return {name: value if sensor_bodies[name] in touched else 0.0 for name, value in forces.items()}


def contact_force_breakdown(model, data, side, target_body_name=None):
    """Offline referee only. Sum contact-frame force magnitudes in newtons.

    A contact between two fingers counts once in totals and once for each
    participating hand body in by_body. Torques are excluded.
    """
    import mujoco

    if side not in ("left", "right"):
        raise ValueError("Expected left or right hand")
    prefixes = tuple(f"{side}_{digit}_" for digit in ("thumb", "index", "middle", "ring", "pinky"))
    robot_root = model.body_rootid[model.body("pelvis").id]

    def categories():
        return {key: dict(normal_N=0.0, tangential_N=0.0, count=0)
                for key in ("target", "work_table", "self_robot", "other_external")}

    totals, by_body = categories(), {}
    f6 = np.empty(6)
    for ci, pair in enumerate(model.geom_bodyid[data.contact.geom]):
        names = [model.body(int(b)).name for b in pair]
        hands = [i for i, name in enumerate(names)
                 if name == f"{side}_base_link" or name.startswith(prefixes)]
        if not hands:
            continue
        other = 1 - hands[0]
        if names[other] == target_body_name:
            category = "target"
        elif names[other] == "work_table":
            category = "work_table"
        elif model.body_rootid[pair[other]] == robot_root:
            category = "self_robot"
        else:
            category = "other_external"

        mujoco.mj_contactForce(model, data, ci, f6)
        normal = float(f6[0])
        tangential = float(np.hypot(f6[1], f6[2]))
        buckets = [totals[category]]
        for i in hands:
            if names[i] not in by_body:
                by_body[names[i]] = categories()
            buckets.append(by_body[names[i]][category])
        for bucket in buckets:
            bucket["normal_N"] += normal
            bucket["tangential_N"] += tangential
            bucket["count"] += 1
    return {"totals": totals, "by_body": by_body}


class Revo2HandZmqBridge:
    """Non-blocking background ZMQ REP server for Revo2 hand commands and tactile state."""

    def __init__(self, port: int = 5560, host: str = "127.0.0.1"):
        self.port = port
        self.host = host
        self._lock = RLock()
        self._left_target = np.zeros(6, dtype=np.float64)
        self._right_target = np.zeros(6, dtype=np.float64)
        self._episode_id = 1
        self._sample_seq = 0
        self._command_seq = 0
        self._applied_command_seq = 0
        self._left_applied = np.zeros(6, dtype=np.float64)
        self._right_applied = np.zeros(6, dtype=np.float64)
        self._has_zmq_cmd = False
        self._elastic_band_override: Optional[bool] = None
        self._reset_objects_requested = False
        self._latest_state: Dict[str, Any] = {
            "sim_time": 0.0,
            "episode_id": self._episode_id,
            "sample_seq": self._sample_seq,
            "command_seq": self._command_seq,
            "applied_command_seq": self._applied_command_seq,
            "left_q_requested": self._left_target.tolist(),
            "right_q_requested": self._right_target.tolist(),
            "left_q_applied": self._left_applied.tolist(),
            "right_q_applied": self._right_applied.tolist(),
            "left_dq_active": [0.0] * 6,
            "right_dq_active": [0.0] * 6,
            "active_joint_labels": ["thumb_flex", "thumb_aux", "index", "middle", "ring", "pinky"],
            "upper_limits_rad": REVO2_UPPER_LIMITS.tolist(),
            "left_q_target": [0.0] * 6,
            "right_q_target": [0.0] * 6,
            "left_q_active": [0.0] * 6,
            "right_q_active": [0.0] * 6,
            "left_q_all": {},
            "right_q_all": {},
            "touch_forces_N": {k: 0.0 for k in REVO2_TOUCH_SENSORS},
        }
        self._running = True
        self._ctx: Optional[zmq.Context] = None
        self._thread = Thread(target=self._serve_loop, daemon=True, name="Revo2HandZmqBridge")
        self._thread.start()

    def get_targets(self):
        return self.get_targets_with_seq()[:3]

    def get_targets_with_seq(self):
        with self._lock:
            return self._left_target.copy(), self._right_target.copy(), self._has_zmq_cmd, self._command_seq

    def state_transaction(self):
        """Group reset and sample updates so ZMQ readers see one complete snapshot."""
        return self._lock

    def mark_episode_reset(self):
        """Called by the physics thread once the scene has been restored."""
        with self._lock:
            self._episode_id += 1
            self._latest_state["episode_id"] = self._episode_id

    def pop_elastic_band_override(self) -> Optional[bool]:
        with self._lock:
            val = self._elastic_band_override
            self._elastic_band_override = None
            return val

    def pop_reset_objects_request(self) -> bool:
        with self._lock:
            val = self._reset_objects_requested
            self._reset_objects_requested = False
            return val

    def update_state(
        self,
        sim_time: float,
        left_q_active: np.ndarray,
        right_q_active: np.ndarray,
        left_q_all: Dict[str, float],
        right_q_all: Dict[str, float],
        touch_forces: Dict[str, float],
        external_forces: Optional[Dict[str, float]] = None,
        *,
        left_q_applied=None,
        right_q_applied=None,
        applied_command_seq=None,
        left_dq_active=None,
        right_dq_active=None,
    ):
        with self._lock:
            self._latest_state["sim_time"] = float(sim_time)
            self._sample_seq += 1
            state = self._latest_state
            state["sample_seq"] = self._sample_seq
            state["episode_id"] = self._episode_id
            if left_q_applied is not None:
                self._left_applied[:] = left_q_applied
                state["left_q_target"] = state["left_q_applied"] = self._left_applied.tolist()
            if right_q_applied is not None:
                self._right_applied[:] = right_q_applied
                state["right_q_target"] = state["right_q_applied"] = self._right_applied.tolist()
            if applied_command_seq is not None:
                self._applied_command_seq = int(applied_command_seq)
                state["applied_command_seq"] = self._applied_command_seq
            if left_dq_active is not None:
                state["left_dq_active"] = list(map(float, left_dq_active))
            if right_dq_active is not None:
                state["right_dq_active"] = list(map(float, right_dq_active))
            self._latest_state["left_q_active"] = [float(x) for x in left_q_active]
            self._latest_state["right_q_active"] = [float(x) for x in right_q_active]
            self._latest_state["left_q_all"] = left_q_all
            self._latest_state["right_q_all"] = right_q_all
            self._latest_state["touch_forces_N"] = touch_forces
            self._latest_state["external_touch_forces_N"] = (
                touch_forces if external_forces is None else external_forces
            )

    def _serve_loop(self):
        self._ctx = zmq.Context()
        sock = self._ctx.socket(zmq.REP)
        sock.setsockopt(zmq.RCVTIMEO, 200)
        sock.setsockopt(zmq.LINGER, 0)
        try:
            sock.bind(f"tcp://{self.host}:{self.port}")
            print(f"[Revo2HandZmqBridge] Listening on tcp://{self.host}:{self.port}")
        except zmq.ZMQError as exc:
            print(f"[Revo2HandZmqBridge] Warning: could not bind port {self.port}: {exc}")
            sock.close()
            return

        while self._running:
            try:
                req = sock.recv_json()
            except zmq.Again:
                continue
            except Exception:
                if not self._running:
                    break
                continue

            resp = self._handle_request(req)
            try:
                sock.send_json(resp)
            except Exception:
                pass

        sock.close()

    def _convert_to_rad(self, arr: np.ndarray, unit: str) -> np.ndarray:
        if unit == "norm":
            return np.clip(arr, 0.0, 1.0) * REVO2_UPPER_LIMITS
        if unit in ("stark1000", "1000"):
            return np.clip(arr / 1000.0, 0.0, 1.0) * REVO2_UPPER_LIMITS
        return arr

    def _handle_request(self, req: Dict[str, Any]) -> Dict[str, Any]:
        cmd = req.get("cmd", "get_state")
        unit = req.get("unit", "rad")
        with self._lock:
            if cmd == "set_targets":
                if "left" in req and req["left"] is not None:
                    arr = np.asarray(req["left"], dtype=np.float64)
                    if arr.shape == (6,):
                        self._left_target = np.clip(
                            self._convert_to_rad(arr, unit), 0.0, REVO2_UPPER_LIMITS
                        )
                        self._has_zmq_cmd = True
                if "right" in req and req["right"] is not None:
                    arr = np.asarray(req["right"], dtype=np.float64)
                    if arr.shape == (6,):
                        self._right_target = np.clip(
                            self._convert_to_rad(arr, unit), 0.0, REVO2_UPPER_LIMITS
                        )
                        self._has_zmq_cmd = True
            elif cmd == "reset":
                self._left_target[:] = 0.0
                self._right_target[:] = 0.0
                self._has_zmq_cmd = False
            elif cmd == "set_elastic_band":
                self._elastic_band_override = bool(req.get("enable", False))
            elif cmd == "reset_objects":
                self._reset_objects_requested = True
                return {"ok": True, "reset_requested": True, "episode_id": self._episode_id,
                        "state": dict(self._latest_state)}

            if cmd in ("set_targets", "reset"):
                self._command_seq += 1
                self._latest_state["command_seq"] = self._command_seq
                self._latest_state["left_q_requested"] = self._left_target.tolist()
                self._latest_state["right_q_requested"] = self._right_target.tolist()

            return {"ok": True, "state": dict(self._latest_state)}

    def close(self):
        self._running = False
        if self._thread.is_alive():
            self._thread.join(timeout=0.5)
        if self._ctx is not None:
            try:
                self._ctx.term()
            except Exception:
                pass
            self._ctx = None

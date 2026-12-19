"""MuJoCo simulation backend for BrainCo Revo2 hands (via ZMQ tcp://127.0.0.1:5560)."""

from typing import Any, Dict, Optional
import numpy as np

from g1_edu_u8.revo2_hand.constants import UPPER_LIMITS_RAD, rad_to_stark1000


class SimRevo2Backend:
    """Connects to DefaultEnv's Revo2HandZmqBridge in MuJoCo simulation."""

    def __init__(self, host: str = "127.0.0.1", port: int = 5560, timeout_ms: int = 1500):
        import zmq

        self._zmq = zmq
        self.endpoint = f"tcp://{host}:{port}"
        self.ctx = zmq.Context()
        self.sock = self.ctx.socket(zmq.REQ)
        self.sock.setsockopt(zmq.RCVTIMEO, timeout_ms)
        self.sock.setsockopt(zmq.SNDTIMEO, timeout_ms)
        self.sock.setsockopt(zmq.LINGER, 0)
        self.sock.connect(self.endpoint)

    def _request(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        try:
            self.sock.send_json(payload)
            return self.sock.recv_json()
        except self._zmq.Again as exc:
            raise RuntimeError(
                f"无法连接 MuJoCo Revo2 灵巧手服务 ({self.endpoint})。\n"
                f"请确认已使用 `--wbc-version edu_u8_revo2` 启动 MuJoCo 仿真器！"
            ) from exc

    def _normalize_state(self, raw: Dict[str, Any]) -> Dict[str, Any]:
        lq = np.asarray(raw["left_q_active"], dtype=np.float64)
        rq = np.asarray(raw["right_q_active"], dtype=np.float64)
        lt = np.asarray(raw["left_q_target"], dtype=np.float64)
        rt = np.asarray(raw["right_q_target"], dtype=np.float64)
        return {
            "backend": "sim",
            "timestamp": float(raw.get("sim_time", 0.0)),
            "left_q_rad": lq,
            "right_q_rad": rq,
            "left_target_rad": lt,
            "right_target_rad": rt,
            "left_pos_1000": rad_to_stark1000(lq),
            "right_pos_1000": rad_to_stark1000(rq),
            "left_q_all": raw.get("left_q_all", {}),
            "right_q_all": raw.get("right_q_all", {}),
            "touch_forces": raw.get("touch_forces_N", {}),
            "touch_unit": "N",
        }

    def get_state(self) -> Dict[str, Any]:
        resp = self._request({"cmd": "get_state"})
        return self._normalize_state(resp["state"])

    def set_targets_rad(
        self,
        left_rad: Optional[np.ndarray] = None,
        right_rad: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        req: Dict[str, Any] = {"cmd": "set_targets", "unit": "rad"}
        if left_rad is not None:
            req["left"] = np.clip(np.asarray(left_rad, dtype=float), 0.0, UPPER_LIMITS_RAD).tolist()
        if right_rad is not None:
            req["right"] = np.clip(np.asarray(right_rad, dtype=float), 0.0, UPPER_LIMITS_RAD).tolist()
        resp = self._request(req)
        return self._normalize_state(resp["state"])

    def close(self):
        self.sock.close()
        self.ctx.term()

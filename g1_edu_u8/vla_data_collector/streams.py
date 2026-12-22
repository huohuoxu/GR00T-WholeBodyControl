"""Passive, read-only multi-source telemetry collectors and 30 Hz synchronized episode recorder.

Strict safety guarantee:
  - NEVER sends commands to `g1_deploy_onnx_ref` (only ZMQ SUB on `:5557`).
  - Opens at most ONE MJPEG stream per camera to Orin `:8765`, caching JPEG bytes in RAM
    to fan out to any number of local browser previews with zero extra Orin load.
  - Strictly preserves Orin's `0°` raw wrist orientation in recorded 224x224 RGB frames.
"""

from __future__ import annotations

import base64
from collections import deque
from dataclasses import dataclass, field
import http.client
import json
import threading
import time
from typing import Any, Deque, Dict, List, Optional, Tuple

import cv2
import msgpack
import msgpack_numpy as mnp
import numpy as np
import zmq

from . import (
    DEFAULT_FPS,
    DEFAULT_HAND_BRIDGE_HOST,
    DEFAULT_HAND_BRIDGE_PORT,
    DEFAULT_ORIN_HOST,
    DEFAULT_ORIN_PORT,
    DEFAULT_SONIC_ZMQ_HOST,
    DEFAULT_SONIC_ZMQ_PORT,
)
from .layout_46d import (
    SONIC_DEFAULT_ANGLES_29,
    build_episode_state_action_46d,
    quat_wxyz_to_euler_xyz,
    resize_with_pad_rgb224,
)

CAMERA_SLOTS = ("head", "left_wrist", "right_wrist")
ORIN_CAMERA_PATHS = {
    "head": "/cameras/head.mjpg",
    "left_wrist": "/cameras/left_wrist.mjpg",
    "right_wrist": "/cameras/right_wrist.mjpg",
}


def _make_placeholder_jpeg(label: str, size: Tuple[int, int] = (640, 360)) -> bytes:
    img = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    img[:] = (22, 26, 34)
    cv2.putText(
        img,
        label,
        (24, size[1] // 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (160, 175, 195),
        2,
        cv2.LINE_AA,
    )
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    return buf.tobytes() if ok else b""


class OrinCameraHub:
    """Single-connection-per-camera MJPEG client to Orin `:8765` with local fan-out cache."""

    def __init__(
        self,
        orin_host: str = DEFAULT_ORIN_HOST,
        orin_port: int = DEFAULT_ORIN_PORT,
        jpeg_quality: int = 82,
        target_fps: int = DEFAULT_FPS,
    ) -> None:
        self.orin_host = str(orin_host)
        self.orin_port = int(orin_port)
        self.jpeg_quality = int(jpeg_quality)
        self.target_fps = int(target_fps)

        self._running = False
        self._threads: List[threading.Thread] = []

        self._conds: Dict[str, threading.Condition] = {k: threading.Condition() for k in CAMERA_SLOTS}
        self._jpeg: Dict[str, Optional[bytes]] = {k: None for k in CAMERA_SLOTS}
        self._bgr_cache: Dict[str, Tuple[int, Optional[np.ndarray]]] = {k: (-1, None) for k in CAMERA_SLOTS}
        self._seq: Dict[str, int] = {k: 0 for k in CAMERA_SLOTS}
        self._mono_ts: Dict[str, float] = {k: 0.0 for k in CAMERA_SLOTS}
        self._ts_hist: Dict[str, Deque[float]] = {k: deque(maxlen=45) for k in CAMERA_SLOTS}
        self._shape: Dict[str, Tuple[int, int]] = {k: (0, 0) for k in CAMERA_SLOTS}
        self._last_err: Dict[str, str] = {k: "" for k in CAMERA_SLOTS}
        self._placeholders: Dict[str, bytes] = {
            k: _make_placeholder_jpeg(f"Waiting for Orin {k}...") for k in CAMERA_SLOTS
        }

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        for cam in CAMERA_SLOTS:
            t = threading.Thread(target=self._stream_worker, args=(cam,), name=f"orin-cam-{cam}", daemon=True)
            t.start()
            self._threads.append(t)

    def stop(self) -> None:
        self._running = False
        for cond in self._conds.values():
            with cond:
                cond.notify_all()

    def _stream_worker(self, cam: str) -> None:
        path = ORIN_CAMERA_PATHS[cam]
        while self._running:
            conn: Optional[http.client.HTTPConnection] = None
            try:
                conn = http.client.HTTPConnection(self.orin_host, self.orin_port, timeout=4.0)
                conn.request("GET", path, headers={"Connection": "close", "User-Agent": "G1-VLA-Console/1.0"})
                resp = conn.getresponse()
                if resp.status != 200:
                    raise RuntimeError(f"HTTP {resp.status} on {path}")
                boundary_name = resp.headers.get_boundary() or "frame"
                boundary_line = b"--" + boundary_name.encode("ascii")

                while self._running:
                    line = resp.readline(256)
                    if not line:
                        break
                    if line.strip() != boundary_line:
                        continue
                    part_headers = http.client.parse_headers(resp)
                    cl_str = part_headers.get("Content-Length")
                    if not cl_str:
                        continue
                    length = int(cl_str)
                    if length <= 0 or length > (4 << 20):
                        continue
                    jpg = resp.read(length)
                    if len(jpg) != length:
                        break
                    # Consume trailing CRLF after JPEG payload
                    resp.read(2)
                    if not (jpg.startswith(b"\xff\xd8") and jpg.endswith(b"\xff\xd9")):
                        continue

                    now_m = time.monotonic()
                    cond = self._conds[cam]
                    with cond:
                        self._jpeg[cam] = jpg
                        self._seq[cam] += 1
                        self._mono_ts[cam] = now_m
                        self._ts_hist[cam].append(now_m)
                        self._last_err[cam] = ""
                        cond.notify_all()
            except Exception as exc:
                with self._conds[cam]:
                    self._last_err[cam] = str(exc)
                time.sleep(0.5)
            finally:
                if conn is not None:
                    try:
                        conn.close()
                    except Exception:
                        pass

    def wait_next_jpeg(self, cam: str, after_seq: int = -1, timeout: float = 0.6) -> Tuple[int, bytes]:
        cond = self._conds[cam]
        with cond:
            if self._seq[cam] == after_seq:
                cond.wait(timeout=timeout)
            seq = self._seq[cam]
            jpg = self._jpeg[cam]
            fresh = (time.monotonic() - self._mono_ts[cam]) < 2.5 if self._mono_ts[cam] > 0 else False
        if jpg is None or not fresh:
            return seq, self._placeholders[cam]
        return seq, jpg

    def get_latest_bgr(self, cam: str) -> Tuple[Optional[np.ndarray], float, int]:
        """Decode latest cached JPEG to BGR lazily (decoded at most once per sequence number)."""
        cond = self._conds[cam]
        with cond:
            seq = self._seq[cam]
            jpg = self._jpeg[cam]
            ts = self._mono_ts[cam]
            cached_seq, cached_bgr = self._bgr_cache[cam]
        if jpg is None or seq == 0:
            return None, 0.0, 0
        if cached_seq == seq and cached_bgr is not None:
            return cached_bgr, ts, seq
        arr = np.frombuffer(jpg, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is not None:
            with cond:
                self._bgr_cache[cam] = (seq, bgr)
                self._shape[cam] = (int(bgr.shape[1]), int(bgr.shape[0]))
        return bgr, ts, seq

    def status_dict(self) -> Dict[str, Any]:
        now_m = time.monotonic()
        out: Dict[str, Any] = {}
        for cam in CAMERA_SLOTS:
            with self._conds[cam]:
                ts = self._mono_ts[cam]
                age = (now_m - ts) if ts > 0 else 999.0
                online = age < 1.5
                hist = self._ts_hist[cam]
                if online and len(hist) >= 2 and (hist[-1] - hist[0]) > 1e-3:
                    fps = round((len(hist) - 1) / (hist[-1] - hist[0]), 1)
                else:
                    fps = 0.0
                w, h = self._shape[cam]
                err = self._last_err[cam]
                seq = self._seq[cam]
            out[cam] = {
                "online": online,
                "fps": fps,
                "age_ms": round(age * 1000.0, 1) if ts > 0 else None,
                "width": w,
                "height": h,
                "seq": seq,
                "error": err,
            }
        return out


class SonicDebugSubscriber:
    """Passive ZMQ SUB on `g1_debug` (`:5557`) from `g1_deploy_onnx_ref`."""

    def __init__(
        self,
        host: str = DEFAULT_SONIC_ZMQ_HOST,
        port: int = DEFAULT_SONIC_ZMQ_PORT,
        topic: str = "g1_debug",
    ) -> None:
        self.host = str(host)
        self.port = int(port)
        self.topic = str(topic)
        self._lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None

        self._latest: Optional[Dict[str, Any]] = None
        self._mono_ts: float = 0.0
        self._hz_ema: float = 0.0
        self._msg_count: int = 0
        self._last_err: str = ""

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="sonic-debug-sub", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False

    def _loop(self) -> None:
        mnp.patch()
        ctx = zmq.Context()
        sock = ctx.socket(zmq.SUB)
        sock.setsockopt_string(zmq.SUBSCRIBE, self.topic)
        sock.setsockopt(zmq.CONFLATE, 1)
        sock.setsockopt(zmq.RCVTIMEO, 150)
        sock.setsockopt(zmq.LINGER, 0)
        sock.connect(f"tcp://{self.host}:{self.port}")
        topic_len = len(self.topic.encode("utf-8"))
        prev_m = 0.0
        try:
            while self._running:
                try:
                    raw = sock.recv()
                except zmq.Again:
                    continue
                except Exception as exc:
                    with self._lock:
                        self._last_err = str(exc)
                    time.sleep(0.2)
                    continue
                try:
                    data = msgpack.unpackb(raw[topic_len:], raw=False)
                    if not isinstance(data, dict):
                        continue
                    bq = data.get("body_q", data.get("body_q_measured"))
                    if bq is None or len(bq) != 29:
                        continue
                    bdq = data.get("body_dq", [0.0] * 29)
                    bquat = data.get("base_quat", data.get("base_quat_measured", [1.0, 0.0, 0.0, 0.0]))
                    last_act = data.get("last_action", bq)
                    bq_tgt = data.get("body_q_target", [0.0] * 29)
                    bquat_tgt = data.get("base_quat_target", bquat)
                    parsed = {
                        "body_q": np.asarray(bq, dtype=np.float32),
                        "body_dq": np.asarray(bdq, dtype=np.float32) if len(bdq) == 29 else np.zeros(29, dtype=np.float32),
                        "base_quat": np.asarray(bquat, dtype=np.float64)
                        if len(bquat) == 4
                        else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
                        "last_action": np.asarray(last_act, dtype=np.float32)
                        if len(last_act) == 29
                        else np.asarray(bq, dtype=np.float32),
                        "body_q_target": np.asarray(bq_tgt, dtype=np.float32)
                        if len(bq_tgt) == 29
                        else np.zeros(29, dtype=np.float32),
                        "base_quat_target": np.asarray(bquat_tgt, dtype=np.float64)
                        if len(bquat_tgt) == 4
                        else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
                        "ros_timestamp": float(data.get("ros_timestamp", 0.0)),
                        "index": int(data.get("index", 0)),
                    }
                    now_m = time.monotonic()
                    with self._lock:
                        if prev_m > 0.0:
                            inst = 1.0 / max(now_m - prev_m, 1e-4)
                            self._hz_ema = inst if self._hz_ema <= 0.0 else (0.9 * self._hz_ema + 0.1 * inst)
                        prev_m = now_m
                        self._latest = parsed
                        self._mono_ts = now_m
                        self._msg_count += 1
                        self._last_err = ""
                except Exception as exc:
                    with self._lock:
                        self._last_err = str(exc)
        finally:
            sock.close()
            ctx.term()

    def get_latest(self) -> Tuple[Optional[Dict[str, Any]], float]:
        with self._lock:
            return self._latest, self._mono_ts

    def status_dict(self) -> Dict[str, Any]:
        now_m = time.monotonic()
        with self._lock:
            ts = self._mono_ts
            age = (now_m - ts) if ts > 0 else 999.0
            online = age < 0.8
            latest = self._latest
            hz = round(self._hz_ema, 1) if online else 0.0
            cnt = self._msg_count
            err = self._last_err
        rpy_deg = None
        if latest is not None and online:
            eul = quat_wxyz_to_euler_xyz(latest["base_quat"])
            rpy_deg = [round(float(np.degrees(v)), 1) for v in eul]
        return {
            "online": online,
            "endpoint": f"tcp://{self.host}:{self.port} ({self.topic})",
            "hz": hz,
            "age_ms": round(age * 1000.0, 1) if ts > 0 else None,
            "msg_count": cnt,
            "rpy_deg": rpy_deg,
            "error": err,
        }


class Revo2TelemetryPoller:
    """Passive high-rate HTTP poller for Orin `:8765/hand/state` + optional bridge `:5562/status`."""

    def __init__(
        self,
        orin_host: str = DEFAULT_ORIN_HOST,
        orin_port: int = DEFAULT_ORIN_PORT,
        bridge_host: str = DEFAULT_HAND_BRIDGE_HOST,
        bridge_port: int = DEFAULT_HAND_BRIDGE_PORT,
        poll_hz: float = 40.0,
    ) -> None:
        self.orin_host = str(orin_host)
        self.orin_port = int(orin_port)
        self.bridge_host = str(bridge_host)
        self.bridge_port = int(bridge_port)
        self.poll_hz = float(poll_hz)

        self._lock = threading.Lock()
        self._running = False
        self._orin_thread: Optional[threading.Thread] = None
        self._bridge_thread: Optional[threading.Thread] = None

        self._orin_state: Optional[Dict[str, Any]] = None
        self._orin_ts: float = 0.0
        self._orin_hz: float = 0.0
        self._orin_err: str = ""

        self._bridge_status: Optional[Dict[str, Any]] = None
        self._bridge_ts: float = 0.0

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._orin_thread = threading.Thread(target=self._orin_loop, name="orin-hand-poller", daemon=True)
        self._bridge_thread = threading.Thread(target=self._bridge_loop, name="bridge-hand-poller", daemon=True)
        self._orin_thread.start()
        self._bridge_thread.start()

    def stop(self) -> None:
        self._running = False

    def _orin_loop(self) -> None:
        period = 1.0 / max(5.0, self.poll_hz)
        conn: Optional[http.client.HTTPConnection] = None
        prev_m = 0.0
        while self._running:
            t0 = time.monotonic()
            try:
                if conn is None:
                    conn = http.client.HTTPConnection(self.orin_host, self.orin_port, timeout=0.6)
                conn.request("GET", "/hand/state", headers={"Connection": "keep-alive"})
                resp = conn.getresponse()
                body = resp.read()
                if resp.status == 200:
                    data = json.loads(body.decode("utf-8"))
                    now_m = time.monotonic()
                    with self._lock:
                        if prev_m > 0.0:
                            inst = 1.0 / max(now_m - prev_m, 1e-4)
                            self._orin_hz = inst if self._orin_hz <= 0.0 else (0.85 * self._orin_hz + 0.15 * inst)
                        prev_m = now_m
                        self._orin_state = data
                        self._orin_ts = now_m
                        self._orin_err = ""
                else:
                    with self._lock:
                        self._orin_err = f"HTTP {resp.status}"
                    conn.close()
                    conn = None
            except Exception as exc:
                with self._lock:
                    self._orin_err = str(exc)
                if conn is not None:
                    try:
                        conn.close()
                    except Exception:
                        pass
                    conn = None
                time.sleep(0.4)
                continue
            dt = time.monotonic() - t0
            if dt < period:
                time.sleep(period - dt)

    def _bridge_loop(self) -> None:
        """Poll local `pico_revo2_hand_bridge.py` (`:5562/status`) at ~15 Hz when running."""
        while self._running:
            conn: Optional[http.client.HTTPConnection] = None
            try:
                conn = http.client.HTTPConnection(self.bridge_host, self.bridge_port, timeout=0.35)
                conn.request("GET", "/status")
                resp = conn.getresponse()
                body = resp.read()
                if resp.status == 200:
                    data = json.loads(body.decode("utf-8"))
                    with self._lock:
                        self._bridge_status = data
                        self._bridge_ts = time.monotonic()
                time.sleep(0.065)
            except Exception:
                time.sleep(0.8)
            finally:
                if conn is not None:
                    try:
                        conn.close()
                    except Exception:
                        pass

    def get_latest_sample(self) -> Tuple[Optional[Dict[str, Any]], float]:
        """Return parsed `(hand_state_12, hand_cmd_12, currents_12, tactile_net_10, stage_lr)` + timestamp."""
        now_m = time.monotonic()
        with self._lock:
            st = self._orin_state
            ts = self._orin_ts
            br = self._bridge_status
            br_ts = self._bridge_ts

        if st is None:
            return None, 0.0

        l_pos = np.asarray(st.get("left_pos_1000", [0] * 6), dtype=np.float32) / 1000.0
        r_pos = np.asarray(st.get("right_pos_1000", [0] * 6), dtype=np.float32) / 1000.0
        if l_pos.shape != (6,):
            l_pos = np.zeros(6, dtype=np.float32)
        if r_pos.shape != (6,):
            r_pos = np.zeros(6, dtype=np.float32)
        hand_state_12 = np.clip(np.concatenate([l_pos, r_pos]), 0.0, 1.0).astype(np.float32)

        # Resolve commanded 6-DoF Stark target per side:
        # 1) Active Orin tactile primitive engine (`armed=True`, `stage != DISARMED`) -> `cmd_positions`
        # 2) Active local bridge pure-position fallback (`:5562/status`) -> `left_cmd_pos` / `right_cmd_pos`
        # 3) Fallback -> measured encoder `hand_state_12`
        pstat = st.get("primitive_status") if isinstance(st.get("primitive_status"), dict) else {}
        br_fresh = br is not None and (now_m - br_ts) < 1.0
        br_tel = br.get("telemetry", {}) if (br_fresh and isinstance(br, dict)) else {}

        def _resolve_side_cmd(side: str, meas_6: np.ndarray) -> Tuple[np.ndarray, str, str]:
            sd = pstat.get(side, {}) if isinstance(pstat, dict) else {}
            stage = str(sd.get("stage", "DISARMED"))
            prim = str(sd.get("primitive", "open"))
            armed = bool(sd.get("armed", False))
            cpos = sd.get("cmd_positions")
            if armed and stage != "DISARMED" and isinstance(cpos, list) and len(cpos) == 6:
                return np.clip(np.asarray(cpos, dtype=np.float32) / 1000.0, 0.0, 1.0), stage, prim
            b_key = "left_cmd_pos" if side == "left" else "right_cmd_pos"
            b_pos = br_tel.get(b_key)
            if isinstance(b_pos, list) and len(b_pos) == 6:
                return np.clip(np.asarray(b_pos, dtype=np.float32) / 1000.0, 0.0, 1.0), "POS_BRIDGE", "position"
            return meas_6.copy(), stage, prim

        l_cmd, l_stage, l_prim = _resolve_side_cmd("left", l_pos)
        r_cmd, r_stage, r_prim = _resolve_side_cmd("right", r_pos)
        hand_cmd_12 = np.concatenate([l_cmd, r_cmd]).astype(np.float32)

        l_cur = np.asarray(st.get("left_currents", [0] * 6), dtype=np.float32)
        r_cur = np.asarray(st.get("right_currents", [0] * 6), dtype=np.float32)
        currents_12 = np.concatenate(
            [l_cur if l_cur.shape == (6,) else np.zeros(6, dtype=np.float32),
             r_cur if r_cur.shape == (6,) else np.zeros(6, dtype=np.float32)]
        ).astype(np.float32)

        l_tac = np.asarray(st.get("left_touch_net", [0.0] * 5), dtype=np.float32)
        r_tac = np.asarray(st.get("right_touch_net", [0.0] * 5), dtype=np.float32)
        tactile_net_10 = np.concatenate(
            [l_tac if l_tac.shape == (5,) else np.zeros(5, dtype=np.float32),
             r_tac if r_tac.shape == (5,) else np.zeros(5, dtype=np.float32)]
        ).astype(np.float32)

        return (
            {
                "hand_state_12": hand_state_12,
                "hand_cmd_12": hand_cmd_12,
                "currents_12": currents_12,
                "tactile_net_10": tactile_net_10,
                "left_stage": l_stage,
                "right_stage": r_stage,
                "left_primitive": l_prim,
                "right_primitive": r_prim,
            },
            ts,
        )

    def status_dict(self) -> Dict[str, Any]:
        now_m = time.monotonic()
        with self._lock:
            ts = self._orin_ts
            hz = self._orin_hz
            err = self._orin_err
            br = self._bridge_status
            br_ts = self._bridge_ts
        age = (now_m - ts) if ts > 0 else 999.0
        online = age < 1.5
        sample, _ = self.get_latest_sample()
        br_online = br is not None and (now_m - br_ts) < 2.0
        if sample is not None and online:
            return {
                "online": True,
                "hz": round(hz, 1),
                "age_ms": round(age * 1000.0, 1),
                "bridge_online": br_online,
                "bridge_config": br.get("config") if (br_online and isinstance(br, dict)) else None,
                "left_pos_norm": [round(float(x), 3) for x in sample["hand_state_12"][0:6]],
                "right_pos_norm": [round(float(x), 3) for x in sample["hand_state_12"][6:12]],
                "left_cmd_norm": [round(float(x), 3) for x in sample["hand_cmd_12"][0:6]],
                "right_cmd_norm": [round(float(x), 3) for x in sample["hand_cmd_12"][6:12]],
                "left_stage": sample["left_stage"],
                "right_stage": sample["right_stage"],
                "left_primitive": sample["left_primitive"],
                "right_primitive": sample["right_primitive"],
                "left_touch_max": round(float(np.max(sample["tactile_net_10"][0:5])), 1),
                "right_touch_max": round(float(np.max(sample["tactile_net_10"][5:10])), 1),
                "left_current_max": int(np.max(np.abs(sample["currents_12"][0:6]))),
                "right_current_max": int(np.max(np.abs(sample["currents_12"][6:12]))),
                "error": "",
            }
        return {
            "online": False,
            "hz": 0.0,
            "age_ms": None,
            "bridge_online": br_online,
            "bridge_config": br.get("config") if (br_online and isinstance(br, dict)) else None,
            "error": err,
        }

    def post_bridge_json(self, path: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        conn = http.client.HTTPConnection(self.bridge_host, self.bridge_port, timeout=2.0)
        try:
            body = json.dumps(payload).encode("utf-8")
            conn.request("POST", path, body=body, headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8", errors="replace")
            return json.loads(raw) if raw else {"ok": resp.status == 200}
        finally:
            conn.close()


@dataclass
class RecordedEpisodeBuffer:
    prompt: str
    mask_mode: str
    fps: int
    started_wall_ts: float
    head_rgb: List[np.ndarray] = field(default_factory=list)
    left_wrist_rgb: List[np.ndarray] = field(default_factory=list)
    right_wrist_rgb: List[np.ndarray] = field(default_factory=list)
    body_q: List[np.ndarray] = field(default_factory=list)
    body_dq: List[np.ndarray] = field(default_factory=list)
    base_quat_wxyz: List[np.ndarray] = field(default_factory=list)
    last_action: List[np.ndarray] = field(default_factory=list)
    body_q_target: List[np.ndarray] = field(default_factory=list)
    base_quat_target: List[np.ndarray] = field(default_factory=list)
    hand_state_12: List[np.ndarray] = field(default_factory=list)
    hand_cmd_12: List[np.ndarray] = field(default_factory=list)
    hand_currents_12: List[np.ndarray] = field(default_factory=list)
    tactile_net_10: List[np.ndarray] = field(default_factory=list)
    timestamps_mono: List[float] = field(default_factory=list)
    timestamps_wall: List[float] = field(default_factory=list)
    sonic_valid_count: int = 0
    hand_valid_count: int = 0
    cam_missing_count: int = 0


def _make_triptych_b64(head_rgb: np.ndarray, lw_rgb: np.ndarray, rw_rgb: np.ndarray, size: int = 112) -> str:
    h = cv2.resize(cv2.cvtColor(head_rgb, cv2.COLOR_RGB2BGR), (size, size), interpolation=cv2.INTER_AREA)
    l = cv2.resize(cv2.cvtColor(lw_rgb, cv2.COLOR_RGB2BGR), (size, size), interpolation=cv2.INTER_AREA)
    r = cv2.resize(cv2.cvtColor(rw_rgb, cv2.COLOR_RGB2BGR), (size, size), interpolation=cv2.INTER_AREA)
    strip = np.concatenate([h, l, r], axis=1)
    ok, buf = cv2.imencode(".jpg", strip, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    if not ok:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


class EpisodeRecorder30Hz:
    """State-machine 30 Hz synchronized episode recorder (`IDLE` -> `RECORDING` -> `REVIEW`)."""

    def __init__(
        self,
        cam_hub: OrinCameraHub,
        sonic_sub: SonicDebugSubscriber,
        hand_poller: Revo2TelemetryPoller,
        fps: int = DEFAULT_FPS,
    ) -> None:
        self.cam_hub = cam_hub
        self.sonic_sub = sonic_sub
        self.hand_poller = hand_poller
        self.fps = int(fps)

        self._lock = threading.Lock()
        self._state: str = "IDLE"  # IDLE | RECORDING | REVIEW
        self._stop_event = threading.Event()
        self._rec_thread: Optional[threading.Thread] = None
        self._active_buf: Optional[RecordedEpisodeBuffer] = None
        self._review_payload: Optional[Dict[str, Any]] = None
        self._review_summary: Optional[Dict[str, Any]] = None

    def get_state_dict(self) -> Dict[str, Any]:
        with self._lock:
            st = self._state
            buf = self._active_buf
            review = self._review_summary
        rec_frames = len(buf.head_rgb) if buf is not None else 0
        rec_sec = round(rec_frames / float(self.fps), 2) if buf is not None else 0.0
        return {
            "state": st,
            "recording_frames": rec_frames,
            "recording_duration_s": rec_sec,
            "recording_prompt": buf.prompt if buf is not None else None,
            "recording_mask_mode": buf.mask_mode if buf is not None else None,
            "sonic_valid_frames": buf.sonic_valid_count if buf is not None else 0,
            "hand_valid_frames": buf.hand_valid_count if buf is not None else 0,
            "review": review,
        }

    def start_recording(self, prompt: str, mask_mode: str = "wbt") -> Dict[str, Any]:
        # Pre-check that all 3 cameras have at least 1 recent frame
        cam_stat = self.cam_hub.status_dict()
        missing = [k for k in CAMERA_SLOTS if not cam_stat[k]["online"]]
        if missing:
            raise RuntimeError(f"三路相机未全部在线，缺少: {', '.join(missing)}（请检查 Orin :8765）")

        with self._lock:
            if self._state == "RECORDING":
                raise RuntimeError("当前已在采集中，请先按「停止采集」")
            if self._state == "REVIEW":
                raise RuntimeError("当前有一轮待入库数据，请先按「入库」或「丢弃本轮」")
            self._active_buf = RecordedEpisodeBuffer(
                prompt=str(prompt or "").strip(),
                mask_mode=str(mask_mode or "wbt").strip().lower(),
                fps=self.fps,
                started_wall_ts=time.time(),
            )
            self._review_payload = None
            self._review_summary = None
            self._state = "RECORDING"
            self._stop_event.clear()
            self._rec_thread = threading.Thread(target=self._record_loop, name="episode-rec-30hz", daemon=True)
            self._rec_thread.start()
        return self.get_state_dict()

    def _record_loop(self) -> None:
        period = 1.0 / float(self.fps)
        next_tick = time.monotonic()
        while not self._stop_event.is_set():
            now_m = time.monotonic()
            if now_m < next_tick:
                self._stop_event.wait(min(0.01, next_tick - now_m))
                continue
            next_tick += period
            if now_m - next_tick > period * 3.0:
                next_tick = now_m + period

            head_bgr, h_ts, _ = self.cam_hub.get_latest_bgr("head")
            lw_bgr, l_ts, _ = self.cam_hub.get_latest_bgr("left_wrist")
            rw_bgr, r_ts, _ = self.cam_hub.get_latest_bgr("right_wrist")

            with self._lock:
                buf = self._active_buf
                if buf is None or self._state != "RECORDING":
                    break

            if head_bgr is None or lw_bgr is None or rw_bgr is None:
                with self._lock:
                    if self._active_buf is not None:
                        self._active_buf.cam_missing_count += 1
                continue

            # Strictly 0-degree raw orientation (fingers at top pointing down on wrist cams)!
            head_224 = resize_with_pad_rgb224(head_bgr, is_bgr=True, target_size=224)
            lw_224 = resize_with_pad_rgb224(lw_bgr, is_bgr=True, target_size=224)
            rw_224 = resize_with_pad_rgb224(rw_bgr, is_bgr=True, target_size=224)

            sonic_msg, sonic_ts = self.sonic_sub.get_latest()
            sonic_ok = sonic_msg is not None and (now_m - sonic_ts) < 1.0
            if sonic_ok and sonic_msg is not None:
                bq = sonic_msg["body_q"].copy()
                bdq = sonic_msg["body_dq"].copy()
                bquat = sonic_msg["base_quat"].copy()
                lact = sonic_msg["last_action"].copy()
                bqt = sonic_msg["body_q_target"].copy()
                bquatt = sonic_msg["base_quat_target"].copy()
            else:
                bq = SONIC_DEFAULT_ANGLES_29.copy()
                bdq = np.zeros(29, dtype=np.float32)
                bquat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
                lact = SONIC_DEFAULT_ANGLES_29.copy()
                bqt = np.zeros(29, dtype=np.float32)
                bquatt = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

            hand_msg, hand_ts = self.hand_poller.get_latest_sample()
            hand_ok = hand_msg is not None and (now_m - hand_ts) < 1.5
            if hand_ok and hand_msg is not None:
                hs12 = hand_msg["hand_state_12"].copy()
                hc12 = hand_msg["hand_cmd_12"].copy()
                cur12 = hand_msg["currents_12"].copy()
                tac10 = hand_msg["tactile_net_10"].copy()
            else:
                hs12 = np.zeros(12, dtype=np.float32)
                hc12 = np.zeros(12, dtype=np.float32)
                cur12 = np.zeros(12, dtype=np.float32)
                tac10 = np.zeros(10, dtype=np.float32)

            with self._lock:
                if self._active_buf is None or self._state != "RECORDING":
                    break
                b = self._active_buf
                b.head_rgb.append(head_224)
                b.left_wrist_rgb.append(lw_224)
                b.right_wrist_rgb.append(rw_224)
                b.body_q.append(bq)
                b.body_dq.append(bdq)
                b.base_quat_wxyz.append(bquat)
                b.last_action.append(lact)
                b.body_q_target.append(bqt)
                b.base_quat_target.append(bquatt)
                b.hand_state_12.append(hs12)
                b.hand_cmd_12.append(hc12)
                b.hand_currents_12.append(cur12)
                b.tactile_net_10.append(tac10)
                b.timestamps_mono.append(now_m)
                b.timestamps_wall.append(time.time())
                if sonic_ok:
                    b.sonic_valid_count += 1
                if hand_ok:
                    b.hand_valid_count += 1

    def stop_recording(self) -> Dict[str, Any]:
        with self._lock:
            if self._state != "RECORDING":
                raise RuntimeError("当前未处于采集状态")
            self._stop_event.set()
            rec_thread = self._rec_thread

        if rec_thread is not None and rec_thread.is_alive():
            rec_thread.join(timeout=2.0)

        with self._lock:
            buf = self._active_buf
            if buf is None or len(buf.head_rgb) < 2:
                self._active_buf = None
                self._state = "IDLE"
                raise RuntimeError("采集帧数过少（< 2 帧），已自动作废并回到待命状态")

            head_arr = np.stack(buf.head_rgb, axis=0)
            lw_arr = np.stack(buf.left_wrist_rgb, axis=0)
            rw_arr = np.stack(buf.right_wrist_rgb, axis=0)
            bq_arr = np.stack(buf.body_q, axis=0)
            bdq_arr = np.stack(buf.body_dq, axis=0)
            bquat_arr = np.stack(buf.base_quat_wxyz, axis=0)
            lact_arr = np.stack(buf.last_action, axis=0)
            bqt_arr = np.stack(buf.body_q_target, axis=0)
            bquatt_arr = np.stack(buf.base_quat_target, axis=0)
            hs_arr = np.stack(buf.hand_state_12, axis=0)
            hc_arr = np.stack(buf.hand_cmd_12, axis=0)
            cur_arr = np.stack(buf.hand_currents_12, axis=0)
            tac_arr = np.stack(buf.tactile_net_10, axis=0)
            ts_mono = np.asarray(buf.timestamps_mono, dtype=np.float64)
            ts_wall = np.asarray(buf.timestamps_wall, dtype=np.float64)

            n_t = int(head_arr.shape[0])
            elapsed = max(float(ts_mono[-1] - ts_mono[0]), 1e-3)
            eff_fps = round((n_t - 1) / elapsed, 1)

            state_46, actions_46, mask_46 = build_episode_state_action_46d(
                body_q_seq=bq_arr,
                base_quat_wxyz_seq=bquat_arr,
                hand_state_12_seq=hs_arr,
                hand_cmd_12_seq=hc_arr,
                fps=float(self.fps),
                lookahead=1,
                mask_mode=buf.mask_mode,
            )

            # Quality diagnostics
            warnings: List[str] = []
            errors: List[str] = []
            if not (np.isfinite(state_46).all() and np.isfinite(actions_46).all()):
                errors.append("存在 NaN 或 Inf 数值")
            for cname, carr in (("头部相机", head_arr), ("左腕相机", lw_arr), ("右腕相机", rw_arr)):
                mean_luma = float(carr.mean())
                if mean_luma < 3.0:
                    errors.append(f"{cname}画面疑似全黑 (mean={mean_luma:.1f})")
            sonic_ratio = buf.sonic_valid_count / float(n_t)
            hand_ratio = buf.hand_valid_count / float(n_t)
            if sonic_ratio < 0.9:
                warnings.append(
                    f"SONIC :5557 在线覆盖率 {sonic_ratio * 100:.0f}%（未在线帧已用默认站姿填充；若正在真机遥操请确认 SONIC 已启动）"
                )
            if hand_ratio < 0.9:
                warnings.append(f"Orin 强脑手在线覆盖率 {hand_ratio * 100:.0f}%")
            if eff_fps < self.fps * 0.85:
                warnings.append(f"实际采样帧率偏低 ({eff_fps} Hz < {self.fps} Hz)")
            if n_t < self.fps * 1.0:
                warnings.append(f"轨迹较短 ({n_t} 帧 / {n_t / self.fps:.2f} s)")

            thumbs = [
                _make_triptych_b64(head_arr[0], lw_arr[0], rw_arr[0]),
                _make_triptych_b64(head_arr[n_t // 2], lw_arr[n_t // 2], rw_arr[n_t // 2]),
                _make_triptych_b64(head_arr[-1], lw_arr[-1], rw_arr[-1]),
            ]

            self._review_payload = {
                "head_images_rgb": head_arr,
                "left_wrist_rgb": lw_arr,
                "right_wrist_rgb": rw_arr,
                "state_46": state_46,
                "actions_46": actions_46,
                "action_loss_mask_46": mask_46,
                "prompt": buf.prompt,
                "mask_mode": buf.mask_mode,
                "raw_sidecar": {
                    "body_q_measured": bq_arr,
                    "body_dq_measured": bdq_arr,
                    "base_quat_measured_wxyz": bquat_arr,
                    "last_action_pd": lact_arr,
                    "body_q_target": bqt_arr,
                    "base_quat_target_wxyz": bquatt_arr,
                    "hand_state_12": hs_arr,
                    "hand_cmd_12": hc_arr,
                    "hand_currents_12": cur_arr,
                    "tactile_net_10": tac_arr,
                    "timestamps_mono": ts_mono,
                    "timestamps_wall": ts_wall,
                },
            }
            self._review_summary = {
                "num_frames": n_t,
                "duration_s": round(n_t / float(self.fps), 2),
                "effective_fps": eff_fps,
                "prompt": buf.prompt,
                "mask_mode": buf.mask_mode,
                "sonic_coverage_pct": round(sonic_ratio * 100.0, 1),
                "hand_coverage_pct": round(hand_ratio * 100.0, 1),
                "arm_motion_rad": round(float(np.ptp(bq_arr[:, 15:29])), 3),
                "hand_cmd_max": round(float(np.max(hc_arr)), 3),
                "tactile_peak": round(float(np.max(tac_arr)), 1),
                "warnings": warnings,
                "errors": errors,
                "ok": len(errors) == 0,
                "thumbnails": thumbs,
            }
            self._active_buf = None
            self._state = "REVIEW"

        return self.get_state_dict()

    def pop_review_payload(self) -> Dict[str, Any]:
        with self._lock:
            if self._state != "REVIEW" or self._review_payload is None:
                raise RuntimeError("当前没有待入库的分集，请先完成「开始采集 -> 停止采集」")
            if self._review_summary and not self._review_summary.get("ok", True):
                raise RuntimeError("本轮体检未通过（" + "; ".join(self._review_summary.get("errors", [])) + "），请丢弃重采")
            payload = self._review_payload
            self._review_payload = None
            self._review_summary = None
            self._state = "IDLE"
            return payload

    def discard_review(self) -> Dict[str, Any]:
        with self._lock:
            if self._state == "RECORDING":
                self._stop_event.set()
            self._active_buf = None
            self._review_payload = None
            self._review_summary = None
            self._state = "IDLE"
        return self.get_state_dict()

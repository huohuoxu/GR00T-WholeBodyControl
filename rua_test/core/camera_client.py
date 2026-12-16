"""Unified 3-Camera + Head Metric Depth client & Annotated RUA Panel renderer.

Supports:
- `--mode sim`: Subscribes to MuJoCo ImagePublishProcess ZMQ PUB (`tcp://127.0.0.1:5555`),
  decoding `ego_view`, `left_wrist`, `right_wrist` RGB and lossless 16-bit `ego_depth` (mm).
- `--mode real`: Fetches synchronized frames + 16-bit D435i depth from G1 Orin (`192.168.123.164:8765`).
- `render_annotated_panel(...)`: Produces a single 1280x900 composite image with pixel coordinate
  rulers on `ego_view` & wrist views, depth heatmap, 10-finger tactile bar graphs, and live status!
"""

from __future__ import annotations

import base64
import json
import math
import threading
import time
import urllib.request
from typing import Any, Dict, Optional

import cv2
import msgpack
import numpy as np
import zmq


def _decode_b64_img(b64_str: str, flags: int = cv2.IMREAD_COLOR) -> Optional[np.ndarray]:
    if not b64_str:
        return None
    buf = np.frombuffer(base64.b64decode(b64_str), dtype=np.uint8)
    return cv2.imdecode(buf, flags)


def draw_coordinate_grid(img_bgr: np.ndarray, title: str, step_px: int = 80) -> np.ndarray:
    """Overlay pixel ruler ticks (u, v) and subtle crosshairs so RUA & human can read coordinates."""
    out = img_bgr.copy()
    h, w = out.shape[:2]
    for x in range(step_px, w, step_px):
        col = (0, 210, 210) if x == w // 2 else (75, 95, 95)
        cv2.line(out, (x, 0), (x, h), col, 1)
        cv2.putText(out, str(x), (x + 2, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 240, 240), 1)
    for y in range(step_px, h, step_px):
        col = (0, 210, 210) if y == h // 2 else (75, 95, 95)
        cv2.line(out, (0, y), (w, y), col, 1)
        cv2.putText(out, str(y), (4, y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 240, 240), 1)

    cv2.rectangle(out, (0, 0), (w, 26), (18, 22, 28), -1)
    cv2.putText(out, title, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (0, 255, 180), 1, cv2.LINE_AA)
    return out


class UnifiedCameraClient:
    """Non-blocking latest-frame camera & depth client for Sim and Real."""

    def __init__(
        self,
        mode: str = "sim",
        sim_host: str = "127.0.0.1",
        sim_port: int = 5555,
        real_host: str = "192.168.123.164",
        real_port: int = 8765,
    ):
        self.mode = mode
        self.real_base_url = f"http://{real_host}:{real_port}"
        # Bypass any local HTTP_PROXY for direct 192.168.123.x Ethernet
        self._direct_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self._lock = threading.Lock()
        self._frames: Dict[str, Any] = {
            "ego_view_bgr": None,
            "left_wrist_bgr": None,
            "right_wrist_bgr": None,
            "ego_depth_mm": None,
            "timestamp": 0.0,
        }
        self._running = True
        self._ctx: Optional[zmq.Context] = None
        self._sub: Optional[zmq.Socket] = None

        if self.mode == "sim":
            self._ctx = zmq.Context()
            self._sub = self._ctx.socket(zmq.SUB)
            self._sub.setsockopt(zmq.RCVHWM, 2)
            self._sub.setsockopt(zmq.LINGER, 0)
            self._sub.setsockopt(zmq.SUBSCRIBE, b"")
            self._sub.connect(f"tcp://{sim_host}:{sim_port}")
            self._thread = threading.Thread(target=self._sim_recv_loop, daemon=True)
            self._thread.start()
        else:
            self._thread = threading.Thread(target=self._real_poll_loop, daemon=True)
            self._thread.start()

    def _sim_recv_loop(self) -> None:
        assert self._sub is not None
        poller = zmq.Poller()
        poller.register(self._sub, zmq.POLLIN)
        while self._running:
            try:
                socks = dict(poller.poll(100))
                if self._sub not in socks:
                    continue
                packed = None
                while True:
                    try:
                        packed = self._sub.recv(flags=zmq.NOBLOCK)
                    except zmq.Again:
                        break
                if packed is None:
                    continue
                msg = msgpack.unpackb(packed, raw=False)
                imgs = msg.get("images", {})
                # Note: MuJoCo rendered RGB -> cv2.imencode -> cv2.imdecode gives RGB in channels 0..2!
                ego_rgb = _decode_b64_img(imgs.get("ego_view", ""))
                lw_rgb = _decode_b64_img(imgs.get("left_wrist", ""))
                rw_rgb = _decode_b64_img(imgs.get("right_wrist", ""))
                dep_pack = _decode_b64_img(imgs.get("ego_depth", ""), cv2.IMREAD_UNCHANGED)

                with self._lock:
                    if ego_rgb is not None:
                        self._frames["ego_view_bgr"] = cv2.cvtColor(ego_rgb, cv2.COLOR_RGB2BGR)
                    if lw_rgb is not None:
                        self._frames["left_wrist_bgr"] = cv2.cvtColor(lw_rgb, cv2.COLOR_RGB2BGR)
                    if rw_rgb is not None:
                        self._frames["right_wrist_bgr"] = cv2.cvtColor(rw_rgb, cv2.COLOR_RGB2BGR)
                    if dep_pack is not None and dep_pack.ndim == 3:
                        # Remember cv2.imencode/imdecode preserves array channels as-is:
                        # ch0 = low8, ch1 = high8
                        low8 = dep_pack[:, :, 0].astype(np.uint16)
                        high8 = dep_pack[:, :, 1].astype(np.uint16)
                        self._frames["ego_depth_mm"] = (low8 | (high8 << 8))
                    self._frames["timestamp"] = time.time()
            except Exception:
                time.sleep(0.05)

    def _real_poll_loop(self) -> None:
        url = f"{self.real_base_url}/cameras/snapshot"
        while self._running:
            try:
                with self._direct_opener.open(url, timeout=2.5) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                ego_bgr = _decode_b64_img(data.get("ego_view_jpg_b64", ""))
                lw_bgr = _decode_b64_img(data.get("left_wrist_jpg_b64", ""))
                rw_bgr = _decode_b64_img(data.get("right_wrist_jpg_b64", ""))
                dep_mm = None
                if data.get("ego_depth_png_b64"):
                    dep_mm = _decode_b64_img(data["ego_depth_png_b64"], cv2.IMREAD_UNCHANGED)
                with self._lock:
                    if ego_bgr is not None:
                        self._frames["ego_view_bgr"] = ego_bgr
                    if lw_bgr is not None:
                        self._frames["left_wrist_bgr"] = lw_bgr
                    if rw_bgr is not None:
                        self._frames["right_wrist_bgr"] = rw_bgr
                    if dep_mm is not None:
                        self._frames["ego_depth_mm"] = dep_mm.astype(np.uint16)
                    self._frames["timestamp"] = time.time()
                time.sleep(0.05)
            except Exception:
                time.sleep(0.25)

    def get_latest(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "ego_view_bgr": None if self._frames["ego_view_bgr"] is None else self._frames["ego_view_bgr"].copy(),
                "left_wrist_bgr": None if self._frames["left_wrist_bgr"] is None else self._frames["left_wrist_bgr"].copy(),
                "right_wrist_bgr": None if self._frames["right_wrist_bgr"] is None else self._frames["right_wrist_bgr"].copy(),
                "ego_depth_mm": None if self._frames["ego_depth_mm"] is None else self._frames["ego_depth_mm"].copy(),
                "age_s": round(time.time() - self._frames["timestamp"], 3) if self._frames["timestamp"] > 0 else 999.0,
            }

    @staticmethod
    def render_composite_panel(
        frames: Dict[str, Any],
        robot_info: Dict[str, Any],
        hand_info: Dict[str, Any],
        action_banner: str = "IDLE",
        mark_uv: Optional[tuple] = None,
    ) -> np.ndarray:
        """Build a 1280x1040 multi-camera + depth + 10-finger tactile HUD panel."""
        W, H = 640, 480

        def _placeholder(label: str) -> np.ndarray:
            im = np.zeros((H, W, 3), dtype=np.uint8)
            im[:] = (28, 30, 36)
            cv2.putText(im, f"{label} (waiting...)", (140, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (120, 140, 160), 2)
            return im

        ego = frames.get("ego_view_bgr")
        ego = draw_coordinate_grid(cv2.resize(ego, (W, H)), "HEAD CAMERA RGB (ego_view 640x480)") if ego is not None else _placeholder("HEAD RGB")
        if mark_uv is not None:
            mu, mv = int(mark_uv[0]), int(mark_uv[1])
            cv2.circle(ego, (mu, mv), 10, (0, 255, 255), 2)
            cv2.drawMarker(ego, (mu, mv), (0, 0, 255), cv2.MARKER_CROSS, 18, 2)

        dep_mm = frames.get("ego_depth_mm")
        if dep_mm is not None:
            dep_norm = np.clip((dep_mm.astype(np.float32) - 250.0) / 1600.0, 0.0, 1.0)
            dep_vis = cv2.applyColorMap(((1.0 - dep_norm) * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
            dep_vis[dep_mm == 0] = (20, 20, 20)
            c_mm = int(dep_mm[H // 2, W // 2]) if dep_mm.shape[:2] == (H, W) else 0
            dep_panel = draw_coordinate_grid(cv2.resize(dep_vis, (W, H)), f"HEAD DEPTH Z16 (center={c_mm}mm)")
        else:
            dep_panel = _placeholder("HEAD DEPTH")

        lw = frames.get("left_wrist_bgr")
        lw_panel = draw_coordinate_grid(cv2.resize(lw, (W, H)), "LEFT WRIST RGB (640x480)") if lw is not None else _placeholder("LEFT WRIST")

        rw = frames.get("right_wrist_bgr")
        rw_panel = draw_coordinate_grid(cv2.resize(rw, (W, H)), "RIGHT WRIST RGB (640x480)") if rw is not None else _placeholder("RIGHT WRIST")

        top_grid = np.vstack([np.hstack([ego, dep_panel]), np.hstack([lw_panel, rw_panel])])

        # Bottom telemetry & 10-finger tactile bar strip (1280 x 110)
        bar = np.zeros((110, W * 2, 3), dtype=np.uint8)
        bar[:] = (20, 24, 30)
        fk = robot_info.get("fk", {})
        yaw_deg = math.degrees(float(robot_info.get("yaw_rel_init_rad", 0.0)))
        status_line = (
            f"RUA [{robot_info.get('mode', 'sim').upper()}] | SONIC={'ONLINE' if robot_info.get('sonic_connected') else 'OFFLINE'} "
            f"| Yaw={yaw_deg:+.1f} deg | R_Palm={fk.get('right_palm_xyz', [])} | L_Palm={fk.get('left_palm_xyz', [])}"
        )
        cv2.putText(bar, status_line, (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (235, 240, 245), 1, cv2.LINE_AA)
        cv2.putText(
            bar,
            f"ACTION: {action_banner}   [Safety: press 'o' in SONIC terminal for instant DAMPING E-Stop]",
            (14, 54),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.54,
            (80, 230, 255),
            1,
            cv2.LINE_AA,
        )

        # Draw 10-finger tactile bars
        lt = hand_info.get("left_touch", [0, 0, 0, 0, 0])
        rt = hand_info.get("right_touch", [0, 0, 0, 0, 0])
        unit = hand_info.get("touch_unit", "N")
        scale = 2.0 if unit == "N" else 400.0
        f_short = ["Th", "In", "Mi", "Ri", "Pi"]
        for side_i, (label, vals, x0) in enumerate([("L-Touch", lt, 14), ("R-Touch", rt, 654)]):
            cv2.putText(bar, f"{label} ({unit}):", (x0, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 220, 180), 1)
            for i, val in enumerate(vals[:5]):
                bx = x0 + 115 + i * 98
                ratio = min(1.0, float(val) / scale)
                fill_w = int(60 * ratio)
                col = (0, 230, 120) if val > (0.12 if unit == "N" else 35) else (70, 80, 95)
                cv2.rectangle(bar, (bx, 73), (bx + 60, 93), (55, 60, 70), 1)
                if fill_w > 0:
                    cv2.rectangle(bar, (bx, 73), (bx + fill_w, 93), col, -1)
                txt = f"{f_short[i]}:{val:.2f}" if unit == "N" else f"{f_short[i]}:{int(val)}"
                cv2.putText(bar, txt, (bx, 106), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (210, 215, 220), 1)

        return np.vstack([top_grid, bar])

    def close(self) -> None:
        self._running = False
        if self._sub is not None:
            self._sub.close()
        if self._ctx is not None:
            self._ctx.term()

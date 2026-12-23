"""Unified 3-Camera + Head Metric Depth client & Annotated RUA Panel renderer.

Supports:
- `--mode sim`: Subscribes to MuJoCo ImagePublishProcess ZMQ PUB (`tcp://127.0.0.1:5555`),
  decoding `ego_view`, `left_wrist`, `right_wrist` RGB and lossless 16-bit `ego_depth` (mm).
- `--mode real`: Fetches synchronized frames + aligned Orbbec Gemini 335 depth from G1 Orin (`192.168.123.164:8765`).
- `render_annotated_panel(...)`: Produces a native-resolution composite image with pixel coordinate
  rulers on `ego_view` & wrist views, depth heatmap, 10-finger tactile bar graphs, and live status!
"""

from __future__ import annotations

import base64
from copy import deepcopy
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


def _decode_b64_img(b64_str: Optional[str], flags: int = cv2.IMREAD_COLOR) -> Optional[np.ndarray]:
    if not b64_str:
        return None
    buf = np.frombuffer(base64.b64decode(b64_str), dtype=np.uint8)
    return cv2.imdecode(buf, flags)


def _head_intrinsics(data: Dict[str, Any]) -> Optional[Dict[str, float]]:
    """Normalize the Orin head_K matrix or named intrinsics for this snapshot."""
    intrinsics = data.get("head_intrinsics")
    try:
        if isinstance(intrinsics, dict):
            result = {key: float(intrinsics[key]) for key in ("fx", "fy", "cx", "cy")}
            for key in ("width", "height"):
                if key in intrinsics:
                    result[key] = int(intrinsics[key])
        else:
            K = np.asarray(data.get("head_K"), dtype=float).reshape(3, 3)
            result = dict(fx=float(K[0, 0]), fy=float(K[1, 1]), cx=float(K[0, 2]), cy=float(K[1, 2]))
    except (KeyError, TypeError, ValueError):
        return None
    if not all(map(math.isfinite, result.values())) or min(result["fx"], result["fy"]) <= 0:
        return None
    return result


def _aligned_depth(depth: Optional[np.ndarray], ego: Optional[np.ndarray]) -> Optional[np.ndarray]:
    if depth is None or depth.ndim != 2 or depth.dtype != np.uint16:
        return None
    if ego is not None and depth.shape != ego.shape[:2]:
        return None
    return depth


def _decode_snapshot(data: Dict[str, Any]) -> Dict[str, Any]:
    # A missing/stale stream must clear the corresponding image and calibration.
    frames = {key: value for key, value in data.items() if not key.endswith("_b64")}
    ego = _decode_b64_img(data.get("ego_view_jpg_b64") or data.get("ego_rgb_jpg_b64"))
    depth = _decode_b64_img(data.get("ego_depth_png_b64"), cv2.IMREAD_UNCHANGED)
    if (
        data.get("head_depth_unit", "mm") != "mm"
        or data.get("head_depth_aligned_to", "rectified_color") != "rectified_color"
    ):
        depth = None
    frames.update(
        ego_view_bgr=ego,
        left_wrist_bgr=_decode_b64_img(data.get("left_wrist_jpg_b64")),
        right_wrist_bgr=_decode_b64_img(data.get("right_wrist_jpg_b64")),
        ego_depth_mm=_aligned_depth(depth, ego),
        head_intrinsics=_head_intrinsics(data),
    )
    return frames


def draw_coordinate_grid(img_bgr: np.ndarray, title: str, step_px: int = 80) -> np.ndarray:
    """Overlay pixel ruler ticks (u, v) and subtle crosshairs so RUA & human can read coordinates."""
    out = img_bgr.copy()
    h, w = out.shape[:2]
    if (w // 2) % step_px:
        cv2.line(out, (w // 2, 0), (w // 2, h), (0, 210, 210), 1)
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
        self._received_at = 0.0
        self._frames: Dict[str, Any] = {
            "head_intrinsics": None,
            "ego_view_bgr": None,
            "left_wrist_bgr": None,
            "right_wrist_bgr": None,
            "ego_depth_mm": None,
            "timestamp": 0.0,
            "decode_ms": 0.0,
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
                recv_wall = time.time()
                recv_mono = time.monotonic()
                msg = msgpack.unpackb(packed, raw=False)
                imgs = msg.get("images", {})
                # Note: MuJoCo rendered RGB -> cv2.imencode -> cv2.imdecode gives RGB in channels 0..2!
                ego_rgb = _decode_b64_img(imgs.get("ego_view", ""))
                lw_rgb = _decode_b64_img(imgs.get("left_wrist", ""))
                rw_rgb = _decode_b64_img(imgs.get("right_wrist", ""))
                dep_pack = _decode_b64_img(imgs.get("ego_depth", ""), cv2.IMREAD_UNCHANGED)

                if dep_pack is not None and dep_pack.ndim == 3:
                    # Lossless PNG channels 0 and 1 carry the low and high bytes.
                    dep_pack = dep_pack[:, :, 0].astype(np.uint16) | (dep_pack[:, :, 1].astype(np.uint16) << 8)
                with self._lock:
                    self._frames.update(
                        ego_view_bgr=cv2.cvtColor(ego_rgb, cv2.COLOR_RGB2BGR) if ego_rgb is not None else None,
                        left_wrist_bgr=cv2.cvtColor(lw_rgb, cv2.COLOR_RGB2BGR) if lw_rgb is not None else None,
                        right_wrist_bgr=cv2.cvtColor(rw_rgb, cv2.COLOR_RGB2BGR) if rw_rgb is not None else None,
                        ego_depth_mm=_aligned_depth(dep_pack, ego_rgb),
                        timestamps=msg.get("timestamps", {}),
                        timestamp=recv_wall,
                        decode_ms=round((time.monotonic() - recv_mono) * 1000.0, 3),
                    )
                    self._received_at = recv_mono
            except Exception:
                time.sleep(0.05)

    def _real_poll_loop(self) -> None:
        url = f"{self.real_base_url}/cameras/snapshot"
        while self._running:
            try:
                with self._direct_opener.open(url, timeout=2.5) as resp:
                    payload = resp.read()
                recv_wall = time.time()
                recv_mono = time.monotonic()
                frames = _decode_snapshot(json.loads(payload))
                frames.update(timestamp=recv_wall, decode_ms=round((time.monotonic() - recv_mono) * 1000.0, 3))
                with self._lock:
                    self._frames = frames
                    self._received_at = recv_mono
                time.sleep(0.05)
            except Exception as exc:
                with self._lock:
                    self._frames = _decode_snapshot({"ok": False, "error": str(exc)})
                time.sleep(0.25)

    def get_view(self, view: str) -> Optional[np.ndarray]:
        """Read one native view. Producers replace whole arrays on each update."""
        key = {"head": "ego_view_bgr", "depth": "ego_depth_mm",
               "left_wrist": "left_wrist_bgr", "right_wrist": "right_wrist_bgr"}[view]
        with self._lock:
            frame = self._frames.get(key)
        if frame is None:
            return None
        if view == "depth":
            return self.depth_heatmap(frame)
        image = frame.view()
        image.flags.writeable = False
        return image

    @staticmethod
    def depth_heatmap(depth_mm):
        norm = np.clip((depth_mm.astype(np.float32) - 250.) / 1600., 0., 1.)
        image = cv2.applyColorMap(((1. - norm) * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        image[depth_mm == 0] = (20, 20, 20)
        return image

    def get_latest(self) -> Dict[str, Any]:
        with self._lock:
            frames = deepcopy(self._frames)
            frames["age_s"] = round(time.monotonic() - self._received_at, 3) if self._received_at else 999.0
            return frames

    @staticmethod
    def render_annotated_panel(
        frames: Dict[str, Any],
        robot_info: Dict[str, Any],
        hand_info: Dict[str, Any],
        action_banner: str = "IDLE",
        mark_uv: Optional[tuple] = None,
    ) -> np.ndarray:
        """Keep head pixels at native scale and center wrist images beneath them."""
        ego = frames.get("ego_view_bgr")
        dep_mm = _aligned_depth(frames.get("ego_depth_mm"), ego)
        head = ego if ego is not None else dep_mm
        H, W = head.shape[:2] if head is not None else (480, 848)

        def _placeholder(label: str) -> np.ndarray:
            im = np.full((H, W, 3), (28, 30, 36), dtype=np.uint8)
            cv2.putText(im, f"{label} (waiting...)", (W // 4, H // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (120, 140, 160), 2)
            return im

        def _wrist(image: Optional[np.ndarray], label: str) -> np.ndarray:
            if image is None:
                return _placeholder(label)
            h, w = image.shape[:2]
            panel = draw_coordinate_grid(image, f"{label} RGB ({w}x{h})")
            scale = min(W / w, H / h, 1.0)
            if scale < 1:
                panel = cv2.resize(panel, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
            dy, dx = H - panel.shape[0], W - panel.shape[1]
            return cv2.copyMakeBorder(panel, dy // 2, dy - dy // 2, dx // 2, dx - dx // 2, cv2.BORDER_CONSTANT)

        def _head_panel(image: np.ndarray, title: str) -> np.ndarray:
            panel = draw_coordinate_grid(image, title)
            if mark_uv is not None:
                uv = (round(mark_uv[0]), round(mark_uv[1]))
                cv2.circle(panel, uv, 10, (0, 255, 255), 2)
                cv2.drawMarker(panel, uv, (0, 0, 255), cv2.MARKER_CROSS, 18, 2)
            return panel

        ego = _head_panel(ego, f"HEAD CAMERA RGB (ego_view {W}x{H})") if ego is not None else _placeholder("HEAD RGB")
        if dep_mm is not None:
            dep_vis = UnifiedCameraClient.depth_heatmap(dep_mm)
            c_mm = int(dep_mm[H // 2, W // 2])
            dep_panel = _head_panel(dep_vis, f"HEAD DEPTH Z16 (center={c_mm}mm)")
        else:
            dep_panel = _placeholder("HEAD DEPTH")

        lw_panel = _wrist(frames.get("left_wrist_bgr"), "LEFT WRIST")
        rw_panel = _wrist(frames.get("right_wrist_bgr"), "RIGHT WRIST")

        top_grid = np.vstack([np.hstack([ego, dep_panel]), np.hstack([lw_panel, rw_panel])])

        # Bottom telemetry & 10-finger tactile bar strip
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
        for side_i, (label, vals, x0) in enumerate([("L-Touch", lt, 14), ("R-Touch", rt, W + 14)]):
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

    render_composite_panel = render_annotated_panel

    def close(self) -> None:
        self._running = False
        self._thread.join(timeout=3.0)
        if self._sub is not None:
            self._sub.close()
        if self._ctx is not None:
            self._ctx.term()

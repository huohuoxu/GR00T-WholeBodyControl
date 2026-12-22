#!/usr/bin/env python3
"""Low-latency G1 Tri-View FPV (Head Primary + Dual Wrist Auxiliary) -> PICO 4 Ultra XRoboToolkit Streamer.

Implements the exact XRoboToolkit TCP video protocol (Control :13579 OPEN_CAMERA/CLOSE_CAMERA +
H.264 Annex-B 4-byte-BE length-framed stream to PICO :12345) WITHOUT adb or video_source.yml edits!

Ergonomic VR Tri-View Layouts (`--layout auto|pip|dock|head`):
  - `auto` (default):
      * On 16:9 headset eye (`ZEDMINI` 2560x720 -> 1280x720/eye):
          Full-bleed 1:1 Head FPV (1280x720, 83.3% unobstructed primary focus, 612px wide
          lower-center grasping corridor!) + Bottom-Left L-WRIST (320x240, 4:3, cyan border)
          + Bottom-Right R-WRIST (320x240, 4:3, amber border).
      * On 4:3 headset eye (`PICO4U` 2160x810 -> 1080x810/eye):
          Zero-overlap Cockpit Dock: Top 75% (1080x608, exact 16:9) full-width Head FPV
          + Bottom 25% (202px) docked L-WRIST (260x195, 4:3) | Center Status | R-WRIST (260x195, 4:3).
  - `pip`  : Force full-bleed Head FPV + bottom-corner L/R Wrist PiP overlay.
  - `dock` : Force zero-overlap Top-Head (75%) + Bottom-Wrist Dock (25%).
  - `head` : Pure Head FPV only (no wrist overlays).
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass, fields, is_dataclass
from fractions import Fraction
import http.client
import json
import signal
import socket
import struct
import threading
import time
import urllib.request
from urllib.parse import urlsplit
from typing import Deque, Optional, Tuple

import av
import cv2
import numpy as np


@dataclass
class CameraRequest:
    width: int
    height: int
    fps: int
    bitrate: int
    enable_mv_hevc: int
    render_mode: int
    port: int
    camera: str
    ip: str


def _recv_exact(sock: socket.socket, n: int) -> Optional[bytes]:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def _read_compact_string(data: bytes, offset: int) -> Tuple[str, int]:
    if offset >= len(data):
        raise ValueError("Truncated compact string length")
    slen = data[offset]
    offset += 1
    if offset + slen > len(data):
        raise ValueError("Truncated compact string content")
    s = data[offset : offset + slen].decode("utf-8", errors="replace")
    return s, offset + slen


def deserialize_network_protocol(body: bytes) -> Tuple[str, bytes]:
    """Decode NetworkDataProtocol: [cmd_len:int32 LE][cmd][data_len:int32 LE][data]."""
    if len(body) < 8:
        raise ValueError(f"Protocol body too short: {len(body)}")
    (cmd_len,) = struct.unpack_from("<i", body, 0)
    if cmd_len < 0 or 4 + cmd_len + 4 > len(body):
        raise ValueError(f"Invalid command length: {cmd_len}")
    cmd = body[4 : 4 + cmd_len].decode("utf-8", errors="replace").split("\x00", 1)[0]
    (data_len,) = struct.unpack_from("<i", body, 4 + cmd_len)
    if data_len < 0 or 8 + cmd_len + data_len > len(body):
        raise ValueError(f"Invalid data length: {data_len}")
    payload = body[8 + cmd_len : 8 + cmd_len + data_len]
    return cmd, payload


def serialize_network_protocol(cmd: str, payload: bytes = b"") -> bytes:
    """Encode 4-byte BE length-framed NetworkDataProtocol message."""
    cmd_b = cmd.encode("utf-8")
    body = struct.pack("<i", len(cmd_b)) + cmd_b + struct.pack("<i", len(payload)) + payload
    return struct.pack(">I", len(body)) + body


def deserialize_camera_request(data: bytes) -> CameraRequest:
    """Decode XRoboToolkit CameraRequestSerializer binary format (magic 0xCA 0xFE, v1)."""
    if len(data) < 31:
        raise ValueError(f"CameraRequest payload too short: {len(data)}")
    if data[0] != 0xCA or data[1] != 0xFE:
        raise ValueError(f"Bad CameraRequest magic: {data[:2].hex()}")
    version = data[2]
    if version != 1:
        raise ValueError(f"Unsupported CameraRequest version: {version}")
    width, height, fps, bitrate, enable_mv_hevc, render_mode, port = struct.unpack_from("<7i", data, 3)
    camera, off = _read_compact_string(data, 31)
    ip, _ = _read_compact_string(data, off)
    return CameraRequest(
        width=width,
        height=height,
        fps=fps,
        bitrate=bitrate,
        enable_mv_hevc=enable_mv_hevc,
        render_mode=render_mode,
        port=port,
        camera=camera,
        ip=ip,
    )


def _rotate_image(bgr: np.ndarray, deg: int) -> np.ndarray:
    d = deg % 360
    if d == 90:
        return cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE)
    if d == 180:
        return cv2.rotate(bgr, cv2.ROTATE_180)
    if d == 270:
        return cv2.rotate(bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return bgr


def _fit_into_rect(bgr: np.ndarray, target_w: int, target_h: int, fit: str = "letterbox") -> np.ndarray:
    src_h, src_w = bgr.shape[:2]
    if src_w == target_w and src_h == target_h:
        return bgr.copy()
    if fit == "stretch" or (src_w * target_h == src_h * target_w):
        return cv2.resize(bgr, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    if fit == "crop":
        scale = max(target_w / src_w, target_h / src_h)
        nw, nh = int(round(src_w * scale)), int(round(src_h * scale))
        resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        x0 = max(0, (nw - target_w) // 2)
        y0 = max(0, (nh - target_h) // 2)
        return resized[y0 : y0 + target_h, x0 : x0 + target_w].copy()
    scale = min(target_w / src_w, target_h / src_h)
    nw, nh = max(1, int(round(src_w * scale))), max(1, int(round(src_h * scale)))
    resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    x0 = (target_w - nw) // 2
    y0 = (target_h - nh) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    return canvas


def _draw_wrist_card(
    canvas: np.ndarray,
    wrist_bgr: Optional[np.ndarray],
    x: int,
    y: int,
    w: int,
    h: int,
    label: str,
    border_bgr: Tuple[int, int, int],
    align_right: bool = False,
    compact_if_offline: bool = True,
) -> None:
    """Paste a sharp wrist camera card with crisp color-coded border and compact corner pill."""
    ch, cw = canvas.shape[:2]
    if wrist_bgr is None:
        if compact_if_offline:
            # Tiny unobtrusive badge when offline so it never blocks primary Head FPV
            pw, ph = 136, 26
            px = (x + w - pw) if align_right else x
            py = y + h - ph
            px = max(0, min(cw - pw, px))
            py = max(0, min(ch - ph, py))
            roi = canvas[py : py + ph, px : px + pw]
            roi[:] = (roi.astype(np.uint16) * 35 // 100).astype(np.uint8)
            cv2.rectangle(canvas, (px, py), (px + pw - 1, py + ph - 1), (90, 95, 105), 1)
            cv2.putText(
                canvas,
                f"{label} OFF",
                (px + 10, py + 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (170, 175, 185),
                1,
                cv2.LINE_AA,
            )
        else:
            cv2.rectangle(canvas, (x, y), (x + w - 1, y + h - 1), (18, 20, 24), -1)
            cv2.rectangle(canvas, (x, y), (x + w - 1, y + h - 1), (70, 75, 85), 1)
            cv2.putText(
                canvas,
                f"{label} OFFLINE",
                (x + max(8, w // 2 - 66), y + h // 2 + 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (140, 145, 155),
                1,
                cv2.LINE_AA,
            )
        return

    card = _fit_into_rect(wrist_bgr, w, h, fit="crop")
    # Subtle 3px dark drop-shadow behind PiP for clean depth separation in VR
    sx0, sy0 = max(0, x - 3), max(0, y - 3)
    sx1, sy1 = min(cw, x + w + 3), min(ch, y + h + 3)
    shadow_roi = canvas[sy0:sy1, sx0:sx1]
    shadow_roi[:] = (shadow_roi.astype(np.uint16) * 45 // 100).astype(np.uint8)

    canvas[y : y + h, x : x + w] = card
    cv2.rectangle(canvas, (x, y), (x + w - 1, y + h - 1), border_bgr, 2)

    # Compact semi-transparent label pill at top corner of wrist card (skip when label is empty)
    if label:
        pill_w, pill_h = 84, 22
        px = (x + w - pill_w - 2) if align_right else (x + 2)
        py = y + 2
        pill_roi = canvas[py : py + pill_h, px : px + pill_w]
        pill_roi[:] = (pill_roi.astype(np.uint16) * 35 // 100).astype(np.uint8)
        cv2.putText(
            canvas,
            label,
            (px + 8, py + 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            border_bgr,
            1,
            cv2.LINE_AA,
        )


def format_mono_cockpit_frame(
    head_bgr: np.ndarray,
    out_w: int,
    out_h: int,
    fit: str = "letterbox",
    hud_text: str = "",
    crosshair: bool = False,
    left_wrist_bgr: Optional[np.ndarray] = None,
    right_wrist_bgr: Optional[np.ndarray] = None,
    layout: str = "auto",
    wrist_scale: float = 0.25,
    rotate_left: int = 180,
    rotate_right: int = 180,
    out_buf: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compose a SINGLE unified ergonomic cockpit frame `(out_h, out_w, 3)`: 1 Head + 2 Wrists.

    Matches XRoboToolkit's flat floating 2D screen (`RemoteCameraWindow.RawImage`) so the headset
    shows EXACTLY 1 Head primary view + 1 Left Wrist + 1 Right Wrist (never duplicated 2x!).

    Human-vision ergonomics on ultrawide VR screens (`PICO4U 2160x810` [8:3] or `ZEDMINI 2560x720` [32:9]):
      - `cockpit` (default for `auto` when `out_w/out_h >= 2.1`):
          * CENTER (foveal gaze): 1x huge 16:9 Head FPV (`1344x756` on 2160x810 -> 93% height, 0% occlusion!)
          * LEFT WING  (lower-left natural hand zone):  1x Left Wrist (`384x288` exact 4:3, cyan border)
          * RIGHT WING (lower-right natural hand zone): 1x Right Wrist (`384x288` exact 4:3, amber border)
          * TOP THIN BAR: clean status/FPS readout (never overlaps video!)
      - `pip` (or non-ultrawide screens): full-bleed 1x Head + compact bottom-left/right wrist PiP.
      - `head`: pure centered 1x Head FPV only.
    """
    lw = None if left_wrist_bgr is None else _rotate_image(left_wrist_bgr, rotate_left)
    rw = None if right_wrist_bgr is None else _rotate_image(right_wrist_bgr, rotate_right)

    canvas_ar = out_w / float(max(1, out_h))
    src_ar = head_bgr.shape[1] / float(max(1, head_bgr.shape[0]))
    if layout == "auto":
        eff_layout = "cockpit" if canvas_ar >= 2.1 else "pip"
    elif layout == "dock":
        eff_layout = "cockpit" if canvas_ar >= 2.1 else "pip"
    else:
        eff_layout = layout

    CYAN = (255, 220, 0)    # BGR cyan for Left Wrist
    AMBER = (0, 184, 255)   # BGR amber for Right Wrist
    BG = (12, 15, 20)

    if eff_layout == "head":
        canvas = np.zeros((out_h, out_w, 3), dtype=np.uint8)
        canvas[:, :, 0] = BG[0]
        canvas[:, :, 1] = BG[1]
        canvas[:, :, 2] = BG[2]
        head_img = _fit_into_rect(head_bgr, out_w, out_h, fit=fit)
        canvas[:] = head_img
        head_rect = (0, 0, out_w, out_h)
    elif eff_layout == "cockpit":
        canvas = np.zeros((out_h, out_w, 3), dtype=np.uint8)
        canvas[:, :, 0] = BG[0]
        canvas[:, :, 1] = BG[1]
        canvas[:, :, 2] = BG[2]
        top_bar_h = max(28, int(round(out_h * 0.048)))
        pad_y = 8
        avail_h = max(64, out_h - top_bar_h - pad_y)

        # Center Head FPV: fill full available height while keeping exact 16:9 (or source AR)
        head_ar = max(1.55, min(1.85, src_ar))
        head_h = avail_h - (avail_h % 2)
        head_w = int(round(head_h * head_ar))
        # Ensure each side wing retains at least 18% of total width for comfortable wrist visibility
        max_head_w = int(round(out_w * 0.64))
        if head_w > max_head_w:
            head_w = max_head_w - (max_head_w % 2)
            head_h = int(round(head_w / head_ar))
            head_h -= head_h % 2

        head_x = (out_w - head_w) // 2
        head_y = top_bar_h + max(0, (avail_h - head_h) // 2)
        head_img = _fit_into_rect(head_bgr, head_w, head_h, fit="crop" if abs(src_ar - head_ar) < 0.08 else "letterbox")
        canvas[head_y : head_y + head_h, head_x : head_x + head_w] = head_img
        cv2.rectangle(canvas, (head_x - 1, head_y - 1), (head_x + head_w, head_y + head_h), (68, 78, 92), 1)
        head_rect = (head_x, head_y, head_w, head_h)

        # Left & Right Wings: exact 4:3 wrist views placed in ergonomic lower-outer hand zones
        wing_w = head_x
        margin_x = max(10, int(round(wing_w * 0.035)))
        card_w = max(120, wing_w - 2 * margin_x)
        card_h = int(round(card_w * 0.75))  # Native 4:3 wrist camera aspect ratio
        max_card_h = int(round(head_h * 0.62))
        if card_h > max_card_h:
            card_h = max_card_h
            card_w = int(round(card_h * 4.0 / 3.0))

        # Place wrist cards slightly below vertical center (ergonomic horizontal-downward saccade from center crosshair)
        card_y = head_y + int(round((head_h - card_h) * 0.62))
        lx = (wing_w - card_w) // 2
        rx = head_x + head_w + (wing_w - card_w) // 2

        # Clean headers ABOVE each wrist card (zero obstruction on wrist pixels!)
        hdr_h = 26
        hdr_y = max(top_bar_h + 2, card_y - hdr_h - 4)
        for wx, title, col, is_ok in [
            (lx, "LEFT WRIST", CYAN, lw is not None),
            (rx, "RIGHT WRIST", AMBER, rw is not None),
        ]:
            cv2.rectangle(canvas, (wx, hdr_y), (wx + card_w - 1, hdr_y + hdr_h), (24, 29, 38), -1)
            cv2.rectangle(canvas, (wx, hdr_y), (wx + card_w - 1, hdr_y + hdr_h), col if is_ok else (70, 75, 85), 1)
            dot_col = col if is_ok else (110, 115, 125)
            cv2.circle(canvas, (wx + 14, hdr_y + hdr_h // 2), 5, dot_col, -1, cv2.LINE_AA)
            cv2.putText(
                canvas,
                f"{title}  {'LIVE' if is_ok else 'OFF'}",
                (wx + 26, hdr_y + 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (230, 236, 244) if is_ok else (150, 156, 166),
                1,
                cv2.LINE_AA,
            )

        _draw_wrist_card(canvas, lw, lx, card_y, card_w, card_h, "", CYAN, align_right=False, compact_if_offline=False)
        _draw_wrist_card(canvas, rw, rx, card_y, card_w, card_h, "", AMBER, align_right=True, compact_if_offline=False)

        # Clean top status strip (never overlaps Head or Wrist frames)
        cv2.rectangle(canvas, (0, 0), (out_w, top_bar_h - 1), (18, 22, 30), -1)
        cv2.line(canvas, (0, top_bar_h - 1), (out_w, top_bar_h - 1), (45, 54, 68), 1)
        bar_left = "G1 FIRST-PERSON COCKPIT  (1 HEAD + 2 WRISTS)"
        cv2.putText(canvas, bar_left, (18, top_bar_h - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (0, 245, 175), 1, cv2.LINE_AA)
        if hud_text:
            cv2.putText(
                canvas,
                hud_text,
                (out_w - min(out_w // 2, len(hud_text) * 10 + 28), top_bar_h - 11),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.54,
                (215, 224, 235),
                1,
                cv2.LINE_AA,
            )
    else:
        # Single-screen `pip`: 1x full-bleed Head FPV + compact bottom-left/right wrist PiP
        canvas = _fit_into_rect(head_bgr, out_w, out_h, fit=fit)
        head_rect = (0, 0, out_w, out_h)
        ws = float(np.clip(wrist_scale, 0.16, 0.34))
        card_w = max(160, int(round(out_w * ws)))
        card_h = min(int(round(card_w * 0.75)), int(out_h * 0.38))
        card_w = int(round(card_h * 4.0 / 3.0))
        margin = max(12, int(round(out_w * 0.012)))
        y_pip = out_h - margin - card_h
        _draw_wrist_card(canvas, lw, margin, y_pip, card_w, card_h, "L-WRIST", CYAN, align_right=False, compact_if_offline=True)
        _draw_wrist_card(canvas, rw, out_w - margin - card_w, y_pip, card_w, card_h, "R-WRIST", AMBER, align_right=True, compact_if_offline=True)
        if hud_text:
            tw = min(out_w - 28, len(hud_text) * 10 + 22)
            roi = canvas[12:40, 14 : 14 + tw]
            roi[:] = (roi.astype(np.uint16) * 35 // 100).astype(np.uint8)
            cv2.putText(canvas, hud_text, (22, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (0, 255, 180), 1, cv2.LINE_AA)

    # Subtle aiming crosshair centered strictly inside the Head FPV region
    if crosshair:
        hx, hy, hw, hh = head_rect
        cx, cy = hx + hw // 2, hy + hh // 2
        cv2.line(canvas, (cx - 14, cy), (cx + 14, cy), (0, 255, 160), 1, cv2.LINE_AA)
        cv2.line(canvas, (cx, cy - 14), (cx, cy + 14), (0, 255, 160), 1, cv2.LINE_AA)
        cv2.circle(canvas, (cx, cy), 3, (0, 255, 160), -1, cv2.LINE_AA)

    return np.ascontiguousarray(canvas)


def format_sbs_stereo_frame(
    head_bgr: np.ndarray,
    out_w: int,
    out_h: int,
    fit: str = "letterbox",
    hud_text: str = "",
    crosshair: bool = False,
    left_wrist_bgr: Optional[np.ndarray] = None,
    right_wrist_bgr: Optional[np.ndarray] = None,
    layout: str = "auto",
    wrist_scale: float = 0.25,
    rotate_left: int = 180,
    rotate_right: int = 180,
    out_buf: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compose XRoboToolkit-calibrated SBS stereo frame `(out_h, out_w, 3)` (1 Head + 2 Wrists per eye).

    XRoboToolkit's `SetLERE` + `SampleRT.shader` ALWAYS maps:
      - Left Eye  (`CanvLE`): `u in [0.00, 0.50]` (Left half)
      - Right Eye (`CanvRE`): `u in [0.50, 1.00]` (Right half)
    Therefore BOTH halves MUST carry the identical complete `1 Head + 2 Wrists` layout so the two
    eyes fuse cleanly into ONE crisp image with ZERO center double-vision!

    Shader-calibrated per-eye visual proportions:
      - `dock` (default for PICO4U 2160x810 -> 1080x810/eye, zero overlap, 12px seam guard):
          * Top 74% (1056x594, exact 16:9): Full-width Head FPV, 0% occlusion!
          * Bottom 26% (202px dock): Left Wrist (260x195, cyan) | Status | Right Wrist (260x195, amber)
      - `pip` (default for ZEDMINI 2560x720 -> 1280x720/eye, inset inside SampleRT safe-FOV):
          * Head FPV full-bleed + Left/Right bottom wrist PiP inset inside visible [15%..85%] shader window.
      - `head`: Pure Head FPV only.
    """
    eye_w = max(64, out_w // 2)
    eye_h = max(64, out_h)

    lw = None if left_wrist_bgr is None else _rotate_image(left_wrist_bgr, rotate_left)
    rw = None if right_wrist_bgr is None else _rotate_image(right_wrist_bgr, rotate_right)

    # Resolve automatic layout based on headset eye aspect ratio
    eye_ar = eye_w / float(eye_h)
    src_ar = head_bgr.shape[1] / float(max(1, head_bgr.shape[0]))
    if layout in ("auto", "cockpit"):
        # 4:3 PICO4U eye (ar ~ 1.33) with 16:9 head camera (ar ~ 1.77): zero-overlap bottom dock fills exact gap!
        # 16:9 ZEDMINI eye (ar ~ 1.77): full-bleed Head FPV + shader-safe inset bottom PiP!
        eff_layout = "dock" if (eye_ar < 1.48 and src_ar > 1.55) else "pip"
    else:
        eff_layout = layout

    CYAN = (255, 220, 0)    # BGR cyan for Left Wrist
    AMBER = (0, 184, 255)   # BGR amber for Right Wrist
    # 12px horizontal seam guard prevents SampleRT.shader's 0.004 edge bleed across u=0.5 in PICO4U!
    seam_pad = 12 if eye_w >= 800 else 4

    if eff_layout == "head":
        eye = np.zeros((eye_h, eye_w, 3), dtype=np.uint8)
        usable_w = max(64, eye_w - 2 * seam_pad)
        eye[:, seam_pad : seam_pad + usable_w] = _fit_into_rect(head_bgr, usable_w, eye_h, fit=fit)
        head_rect = (seam_pad, 0, usable_w, eye_h)
    elif eff_layout == "dock":
        # Zero-overlap cockpit dock: Top ~74% Head FPV (exact 16:9), Bottom ~26% Left/Right Wrist Dock
        eye = np.zeros((eye_h, eye_w, 3), dtype=np.uint8)
        eye[:, :, 0], eye[:, :, 1], eye[:, :, 2] = 14, 16, 20
        usable_w = max(64, eye_w - 2 * seam_pad)
        top_h = int(round(usable_w / max(src_ar, 1.55)))
        top_h = min(top_h, int(eye_h * 0.75))
        top_h = max(int(eye_h * 0.68), top_h)
        head_img = _fit_into_rect(head_bgr, usable_w, top_h, fit="crop" if abs(src_ar - (usable_w / float(top_h))) < 0.08 else "letterbox")
        eye[0:top_h, seam_pad : seam_pad + usable_w] = head_img
        head_rect = (seam_pad, 0, usable_w, top_h)

        # Clean 1px separator line
        cv2.line(eye, (seam_pad, top_h), (seam_pad + usable_w, top_h), (55, 62, 74), 1)
        dock_y = top_h + 6
        dock_h = max(48, eye_h - dock_y - 6)
        # Preserve native 4:3 wrist aspect inside dock
        card_h = dock_h
        card_w = min(int(round(card_h * 4.0 / 3.0)), int(usable_w * 0.34))
        pad_x = seam_pad + max(8, int(usable_w * 0.012))

        _draw_wrist_card(eye, lw, pad_x, dock_y, card_w, card_h, "L-WRIST", CYAN, align_right=False, compact_if_offline=False)
        _draw_wrist_card(
            eye, rw, eye_w - pad_x - card_w, dock_y, card_w, card_h, "R-WRIST", AMBER, align_right=True, compact_if_offline=False
        )

        # Center dock status panel
        cx = eye_w // 2
        cy = dock_y + dock_h // 2
        l_st = "L:OK" if lw is not None else "L:--"
        r_st = "R:OK" if rw is not None else "R:--"
        cv2.putText(eye, "G1 TRI-VIEW", (cx - 64, cy - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 245, 175), 2, cv2.LINE_AA)
        if hud_text:
            cv2.putText(eye, hud_text, (cx - min(130, len(hud_text) * 5), cy + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (215, 222, 232), 1, cv2.LINE_AA)
        cv2.putText(eye, f"{l_st}   |   {r_st}", (cx - 58, cy + 38), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (175, 190, 205), 1, cv2.LINE_AA)
    else:
        # `pip` (ZEDMINI 1280x720/eye): inset wrist cards inside SampleRT.shader's visible [15%..85%] X range!
        eye = _fit_into_rect(head_bgr, eye_w, eye_h, fit=fit)
        head_rect = (0, 0, eye_w, eye_h)

        # ZEDMINI shader crops ~14% off outer edges; keep wrist PiP cleanly inside visible FOV!
        safe_x_margin = int(round(eye_w * 0.145)) if (eye_ar > 1.65 and eye_w >= 1000) else max(10, int(round(eye_w * 0.015)))
        ws = float(np.clip(wrist_scale, 0.16, 0.30))
        card_w = max(140, int(round(eye_w * ws)))
        card_h = max(105, int(round(card_w * 0.75)))
        card_h = min(card_h, int(eye_h * 0.34))
        card_w = int(round(card_h * 4.0 / 3.0))
        margin_y = max(12, int(round(eye_h * 0.02)))
        y_pip = eye_h - margin_y - card_h

        _draw_wrist_card(eye, lw, safe_x_margin, y_pip, card_w, card_h, "L-WRIST", CYAN, align_right=False, compact_if_offline=True)
        _draw_wrist_card(
            eye, rw, eye_w - safe_x_margin - card_w, y_pip, card_w, card_h, "R-WRIST", AMBER, align_right=True, compact_if_offline=True
        )

    # Subtle aiming crosshair centered inside the Head FPV region
    if crosshair:
        hx, hy, hw, hh = head_rect
        cx, cy = hx + hw // 2, hy + hh // 2
        cv2.line(eye, (cx - 14, cy), (cx + 14, cy), (0, 255, 160), 1, cv2.LINE_AA)
        cv2.line(eye, (cx, cy - 14), (cx, cy + 14), (0, 255, 160), 1, cv2.LINE_AA)
        cv2.circle(eye, (cx, cy), 3, (0, 255, 160), -1, cv2.LINE_AA)

    # Compact HUD pill (in `dock` mode HUD is already shown cleanly in bottom-center dock)
    if hud_text and eff_layout != "dock":
        hud_x = int(round(eye_w * 0.15)) if (eye_ar > 1.65 and eye_w >= 1000) else 16
        tw = min(eye_w - hud_x - 16, len(hud_text) * 10 + 22)
        roi = eye[12:40, hud_x : hud_x + tw]
        roi[:] = (roi.astype(np.uint16) * 35 // 100).astype(np.uint8)
        cv2.putText(eye, hud_text, (hud_x + 8, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (0, 255, 180), 1, cv2.LINE_AA)

    if out_buf is not None and out_buf.shape == (eye_h, eye_w * 2, 3) and out_buf.dtype == np.uint8:
        out_buf[:, :eye_w] = eye
        out_buf[:, eye_w:] = eye
        return out_buf
    return np.ascontiguousarray(np.hstack((eye, eye)))


def _probe_orin_health(orin_host: str, orin_port: int) -> dict:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        req = urllib.request.Request(f"http://{orin_host}:{orin_port}/health", method="GET")
        with opener.open(req, timeout=1.5) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return {}


class LatestFrameSource:
    """Background multi-camera latest-frame grabber: Head Primary + Left/Right Wrist Auxiliary."""

    def __init__(
        self,
        source: str,
        orin_host: str = "192.168.123.164",
        orin_port: int = 8765,
        sim_host: str = "127.0.0.1",
        sim_port: int = 5555,
        net_iface: str = "enp46s0",
        dds_res: int = 720,
        enable_wrists: bool = True,
    ):
        self.requested_source = source
        self.orin_host = orin_host
        self.orin_port = orin_port
        self.orin_base = f"http://{orin_host}:{orin_port}"
        self.orin_url = f"{self.orin_base}/cameras/head.mjpg"
        self.sim_host = sim_host
        self.sim_port = sim_port
        self.net_iface = net_iface
        self.dds_res = int(dds_res)
        self.enable_wrists = bool(enable_wrists)
        self._direct_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._frame: Optional[np.ndarray] = None
        self._left_wrist: Optional[np.ndarray] = None
        self._right_wrist: Optional[np.ndarray] = None
        self._left_wrist_jpg: Optional[bytes] = None
        self._right_wrist_jpg: Optional[bytes] = None
        self._left_wrist_seq: int = 0
        self._right_wrist_seq: int = 0
        self._left_wrist_decoded_seq: int = -1
        self._right_wrist_decoded_seq: int = -1
        self._left_wrist_ts: float = 0.0
        self._right_wrist_ts: float = 0.0
        self._head_ts_hist: Deque[float] = deque(maxlen=45)
        self._left_ts_hist: Deque[float] = deque(maxlen=45)
        self._right_ts_hist: Deque[float] = deque(maxlen=45)
        self._seq: int = 0
        self._ts: float = 0.0
        self._fps_est: float = 0.0
        self._status: str = "init"
        self._running = True

        if source == "auto":
            use_orin, tag = False, ""
            for _ in range(8):
                info = _probe_orin_health(orin_host, orin_port)
                cams = info.get("cameras", {})
                tag = str(cams.get("head_stream_tag", ""))
                ready = bool(cams.get("head_rgb_ready", False))
                # Gemini warms up/reconnects on Orin; DDS would select the old head camera.
                use_orin = cams.get("head_source") == "gemini335" or (ready and tag.startswith("v4l2:"))
                if use_orin or tag:
                    break
                time.sleep(0.5)
            if use_orin:
                self.source = "orin"
                print(
                    f"[FPV Source] auto 检测：Orin 头部相机 ({tag}) -> 选用 orin 直连！",
                    flush=True,
                )
            else:
                self.source = "dds"
                print(
                    f"[FPV Source] auto 检测：Orin 当前非直采 V4L2 ({tag or '未开相机'}) -> "
                    f"自动选用 PC 直收 DDS rt/frontvideostream ({self.dds_res}p, 零 Orin 二次转码)！",
                    flush=True,
                )
        else:
            self.source = source

        self._thread = threading.Thread(target=self._run, daemon=True, name="FpvHeadSource")
        self._thread.start()

        # Independent non-blocking wrist MJPEG grabbers for real-robot modes (never stall head FPS!)
        if self.enable_wrists and self.source in ("orin", "dds", "videohub"):
            threading.Thread(
                target=self._run_orin_wrist_mjpeg,
                args=("left_wrist", f"{self.orin_base}/cameras/left_wrist.mjpg"),
                daemon=True,
                name="FpvLeftWrist",
            ).start()
            threading.Thread(
                target=self._run_orin_wrist_mjpeg,
                args=("right_wrist", f"{self.orin_base}/cameras/right_wrist.mjpg"),
                daemon=True,
                name="FpvRightWrist",
            ).start()

    @staticmethod
    def _calc_window_fps(hist: Deque[float]) -> float:
        if len(hist) >= 2 and (hist[-1] - hist[0]) > 1e-3:
            return (len(hist) - 1) / (hist[-1] - hist[0])
        return 0.0

    def _publish_head(self, bgr: np.ndarray, status: str) -> None:
        now = time.monotonic()
        with self._cond:
            self._head_ts_hist.append(now)
            self._fps_est = self._calc_window_fps(self._head_ts_hist)
            self._frame = bgr
            self._seq += 1
            self._ts = now
            self._status = status
            self._cond.notify_all()

    def _publish_wrist(self, side: str, bgr: np.ndarray) -> None:
        now = time.monotonic()
        with self._lock:
            if side == "left_wrist":
                self._left_ts_hist.append(now)
                self._left_wrist = bgr
                self._left_wrist_jpg = None
                self._left_wrist_seq += 1
                self._left_wrist_decoded_seq = self._left_wrist_seq
                self._left_wrist_ts = now
            else:
                self._right_ts_hist.append(now)
                self._right_wrist = bgr
                self._right_wrist_jpg = None
                self._right_wrist_seq += 1
                self._right_wrist_decoded_seq = self._right_wrist_seq
                self._right_wrist_ts = now

    def _publish_wrist_jpeg(self, side: str, jpg_bytes: bytes) -> None:
        """Store raw wrist JPEG bytes without decoding eagerly; decoded lazily at 30 Hz compose time."""
        now = time.monotonic()
        with self._lock:
            if side == "left_wrist":
                self._left_ts_hist.append(now)
                self._left_wrist_jpg = jpg_bytes
                self._left_wrist_seq += 1
                self._left_wrist_ts = now
            else:
                self._right_ts_hist.append(now)
                self._right_wrist_jpg = jpg_bytes
                self._right_wrist_seq += 1
                self._right_wrist_ts = now

    def get_wrist_fps(self, wrist_stale_s: float = 3.0) -> Tuple[float, float]:
        now = time.monotonic()
        with self._lock:
            l_alive = (self._left_wrist is not None or self._left_wrist_jpg is not None) and (
                (now - self._left_wrist_ts) <= wrist_stale_s
            )
            r_alive = (self._right_wrist is not None or self._right_wrist_jpg is not None) and (
                (now - self._right_wrist_ts) <= wrist_stale_s
            )
            lfps = self._calc_window_fps(self._left_ts_hist) if l_alive else 0.0
            rfps = self._calc_window_fps(self._right_ts_hist) if r_alive else 0.0
            return lfps, rfps

    def get_latest_triview(
        self, wait_seq: int = -1, timeout: float = 0.25, wrist_stale_s: float = 3.0
    ) -> Tuple[int, Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], float, str]:
        l_jpg_to_decode: Optional[Tuple[int, bytes]] = None
        r_jpg_to_decode: Optional[Tuple[int, bytes]] = None
        with self._cond:
            if wait_seq >= 0 and self._seq == wait_seq:
                self._cond.wait(timeout=timeout)
            now = time.monotonic()
            # Let the existing waiting screen replace a stalled Orin image.
            stalled = self.source == "orin" and now - self._ts > 1.0
            # Arrays are freshly allocated immutable ndarrays per publish -> zero-copy O(1) read.
            head = None if self._frame is None or stalled else self._frame
            l_fresh = (now - self._left_wrist_ts) <= wrist_stale_s
            r_fresh = (now - self._right_wrist_ts) <= wrist_stale_s
            lw = self._left_wrist if l_fresh else None
            rw = self._right_wrist if r_fresh else None
            if l_fresh and self._left_wrist_jpg is not None and self._left_wrist_decoded_seq != self._left_wrist_seq:
                l_jpg_to_decode = (self._left_wrist_seq, self._left_wrist_jpg)
            if r_fresh and self._right_wrist_jpg is not None and self._right_wrist_decoded_seq != self._right_wrist_seq:
                r_jpg_to_decode = (self._right_wrist_seq, self._right_wrist_jpg)
            seq = self._seq
            fps = self._fps_est
            status = self._status

        if l_jpg_to_decode is not None:
            im = cv2.imdecode(np.frombuffer(l_jpg_to_decode[1], dtype=np.uint8), cv2.IMREAD_COLOR)
            if im is not None:
                lw = im
                with self._lock:
                    if self._left_wrist_seq == l_jpg_to_decode[0]:
                        self._left_wrist = im
                        self._left_wrist_decoded_seq = l_jpg_to_decode[0]
        if r_jpg_to_decode is not None:
            im = cv2.imdecode(np.frombuffer(r_jpg_to_decode[1], dtype=np.uint8), cv2.IMREAD_COLOR)
            if im is not None:
                rw = im
                with self._lock:
                    if self._right_wrist_seq == r_jpg_to_decode[0]:
                        self._right_wrist = im
                        self._right_wrist_decoded_seq = r_jpg_to_decode[0]

        return seq, head, lw, rw, fps, status

    def get_latest(self, wait_seq: int = -1, timeout: float = 0.25) -> Tuple[int, Optional[np.ndarray], float, str]:
        seq, head, _, _, fps, status = self.get_latest_triview(wait_seq=wait_seq, timeout=timeout)
        return seq, head, fps, status

    def stop(self) -> None:
        self._running = False
        with self._cond:
            self._cond.notify_all()

    def _run(self) -> None:
        if self.source == "dds":
            self._run_dds_frontvideo()
        elif self.source == "orin":
            self._run_orin_mjpeg()
        elif self.source == "sim":
            self._run_sim_zmq()
        elif self.source == "videohub":
            self._run_videohub()
        else:
            self._run_test_pattern()

    def _stream_mjpeg_loop(
        self,
        url: str,
        on_frame,
        label: str,
        quiet_retry: bool = False,
        raw_jpeg_callback=None,
    ) -> None:
        """Strict Content-Length multipart MJPEG client (zero false SOI/EOI splits & zero proxy overhead)."""
        parsed = urlsplit(url)
        host = parsed.hostname or self.orin_host
        port = parsed.port or self.orin_port
        req_path = parsed.path + (f"?{parsed.query}" if parsed.query else "")
        last_warn = 0.0
        connected_once = False
        while self._running:
            conn: Optional[http.client.HTTPConnection] = None
            try:
                conn = http.client.HTTPConnection(host, port, timeout=4.0)
                conn.request("GET", req_path, headers={"Connection": "close"})
                resp = conn.getresponse()
                if resp.status != 200:
                    raise RuntimeError(f"HTTP {resp.status}")
                if not connected_once:
                    connected_once = True
                    print(f"[FPV Source] ✅ 已连接 {label}: {url}", flush=True)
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
                    jpg_bytes = resp.read(length)
                    if len(jpg_bytes) != length:
                        break
                    resp.read(2)  # trailing CRLF
                    if not (jpg_bytes.startswith(b"\xff\xd8") and jpg_bytes.endswith(b"\xff\xd9")):
                        continue
                    if raw_jpeg_callback is not None:
                        raw_jpeg_callback(jpg_bytes)
                    else:
                        im = cv2.imdecode(np.frombuffer(jpg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
                        if im is not None:
                            on_frame(im)
            except Exception as exc:
                now = time.time()
                if not quiet_retry and (now - last_warn >= 4.0):
                    last_warn = now
                    print(f"[FPV Source] 等待 {label} ({url}): {exc}", flush=True)
                time.sleep(1.2 if quiet_retry else 0.8)
            finally:
                if conn is not None:
                    try:
                        conn.close()
                    except Exception:
                        pass

    def _run_orin_mjpeg(self) -> None:
        self._stream_mjpeg_loop(
            self.orin_url,
            lambda im: self._publish_head(im, f"HEAD-{im.shape[1]}x{im.shape[0]}"),
            label="G1 Orin 头部主视角",
            quiet_retry=False,
        )

    def _run_orin_wrist_mjpeg(self, side: str, url: str) -> None:
        label = "左腕相机 L-WRIST" if side == "left_wrist" else "右腕相机 R-WRIST"
        self._stream_mjpeg_loop(
            url,
            on_frame=None,
            label=label,
            quiet_retry=True,
            raw_jpeg_callback=lambda jpg: self._publish_wrist_jpeg(side, jpg),
        )

    def _run_dds_frontvideo(self) -> None:
        from cyclonedds.builtin import BuiltinDataReader, BuiltinTopicDcpsPublication
        from cyclonedds.core import InstanceState
        from cyclonedds.domain import DomainParticipant
        from cyclonedds.dynamic import get_types_for_typeid
        from cyclonedds.qos import Policy, Qos
        from cyclonedds.sub import DataReader
        from cyclonedds.topic import Topic
        from cyclonedds.util import duration
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize

        ChannelFactoryInitialize(0, self.net_iface)
        dp = DomainParticipant(0)
        pub = BuiltinDataReader(dp, BuiltinTopicDcpsPublication)
        topic_name = "rt/frontvideostream"
        print(
            f"[FPV Source] 监听 G1 直连 DDS {topic_name} ({self.net_iface}, 优先 {self.dds_res}p)...",
            flush=True,
        )

        while self._running:
            ep = None
            deadline = time.monotonic() + 4.0
            while self._running and time.monotonic() < deadline and ep is None:
                while batch := pub.take(128):
                    for e in batch:
                        if (
                            e.sample_info.valid_data
                            and e.sample_info.instance_state == InstanceState.Alive
                            and e.topic_name == topic_name
                        ):
                            ep = e
                if ep is None:
                    time.sleep(0.05)

            if ep is None or ep.type_id is None:
                if self.requested_source == "auto":
                    info = _probe_orin_health(self.orin_host, self.orin_port)
                    cams = info.get("cameras", {})
                    tag = str(cams.get("head_stream_tag", ""))
                    ready = bool(cams.get("head_rgb_ready", False))
                    if cams.get("head_source") == "gemini335" or (ready and tag.startswith("v4l2:")):
                        print(
                            f"[FPV Source] ✅ 检测到 Orin 头部相机已就绪 ({tag}) -> 自动热切换至 orin 直连！",
                            flush=True,
                        )
                        self.source = "orin"
                        self._run_orin_mjpeg()
                        return
                time.sleep(0.5)
                continue

            try:
                model, _ = get_types_for_typeid(dp, ep.type_id, duration(seconds=4))
            except Exception as exc:
                print(f"[FPV Source] DDS 动态类型获取重试: {exc}", flush=True)
                time.sleep(1.0)
                continue

            if not is_dataclass(model):
                time.sleep(1.0)
                continue

            f_names = [f.name for f in fields(model)]
            has_res_layout = f_names == ["time_frame", "resolution", "data"]
            reader = DataReader(
                dp,
                Topic(dp, topic_name, model),
                qos=Qos(
                    Policy.Reliability.BestEffort,
                    Policy.Durability.Volatile,
                    Policy.History.KeepLast(24),
                ),
            )
            dec = av.CodecContext.create("h264", "r")
            dec.thread_type = "SLICE"

            active_res: Optional[int] = None
            seen_res: set[int] = set()
            probe_deadline = time.monotonic() + 0.6
            last_rx_mono = time.monotonic()

            while self._running:
                batch = reader.take(32)
                if not batch:
                    if time.monotonic() - last_rx_mono > 5.0:
                        break
                    time.sleep(0.003)
                    continue

                for msg in batch:
                    if not msg.sample_info.valid_data:
                        continue
                    if has_res_layout:
                        r = int(msg.resolution)
                        payload = bytes(msg.data)
                        if not payload:
                            continue
                        if active_res is None:
                            seen_res.add(r)
                            if r == self.dds_res or time.monotonic() >= probe_deadline:
                                active_res = self.dds_res if self.dds_res in seen_res else max(seen_res)
                                print(
                                    f"[FPV Source] ✅ 已锁定直连 DDS {topic_name} resolution={active_res}p",
                                    flush=True,
                                )
                            else:
                                continue
                        if r != active_res:
                            continue
                    else:
                        payload = b""
                        for layer in ("video720p", "video360p", "video180p"):
                            v = getattr(msg, layer, None)
                            if v:
                                payload = bytes(v)
                                break
                        if not payload:
                            continue

                    last_rx_mono = time.monotonic()
                    try:
                        for frame in dec.decode(av.Packet(payload)):
                            bgr = frame.to_ndarray(format="bgr24")
                            self._publish_head(bgr, f"DDS-{bgr.shape[1]}x{bgr.shape[0]}")
                    except Exception:
                        pass

    def _run_sim_zmq(self) -> None:
        import base64
        import msgpack
        import zmq

        ctx = zmq.Context()
        sub = ctx.socket(zmq.SUB)
        sub.setsockopt(zmq.RCVHWM, 2)
        sub.setsockopt(zmq.LINGER, 0)
        sub.setsockopt(zmq.SUBSCRIBE, b"")
        sub.connect(f"tcp://{self.sim_host}:{self.sim_port}")
        poller = zmq.Poller()
        poller.register(sub, zmq.POLLIN)
        print(f"[FPV Source] 监听 MuJoCo 三摄 ZMQ tcp://{self.sim_host}:{self.sim_port}", flush=True)
        try:
            while self._running:
                if sub not in dict(poller.poll(100)):
                    continue
                packed = None
                while True:
                    try:
                        packed = sub.recv(flags=zmq.NOBLOCK)
                    except zmq.Again:
                        break
                if packed is None:
                    continue
                msg = msgpack.unpackb(packed, raw=False)
                imgs = msg.get("images", {})
                if self.enable_wrists:
                    for key in ("left_wrist", "right_wrist"):
                        b64w = imgs.get(key, "")
                        if b64w:
                            rgbw = cv2.imdecode(np.frombuffer(base64.b64decode(b64w), dtype=np.uint8), cv2.IMREAD_COLOR)
                            if rgbw is not None:
                                self._publish_wrist(key, cv2.cvtColor(rgbw, cv2.COLOR_RGB2BGR))
                b64 = imgs.get("ego_view", "")
                if b64:
                    rgb = cv2.imdecode(np.frombuffer(base64.b64decode(b64), dtype=np.uint8), cv2.IMREAD_COLOR)
                    if rgb is not None:
                        self._publish_head(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), "SIM-EGO")
        finally:
            sub.close()
            ctx.term()

    def _run_videohub(self) -> None:
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize
        from unitree_sdk2py.go2.video.video_client import VideoClient

        ChannelFactoryInitialize(0, self.net_iface)
        vc = VideoClient()
        vc.SetTimeout(2.0)
        vc.Init()
        while self._running:
            try:
                code, data = vc.GetImageSample()
                if code == 0 and data:
                    im = cv2.imdecode(np.frombuffer(bytes(data), dtype=np.uint8), cv2.IMREAD_COLOR)
                    if im is not None:
                        self._publish_head(im, "G1-VIDEOHUB")
            except Exception:
                time.sleep(0.2)
            time.sleep(0.03)

    def _run_test_pattern(self) -> None:
        print("[FPV Source] 启动 30 FPS 三摄模拟测试画面 (HEAD + L-WRIST + R-WRIST)", flush=True)
        w, h = 1280, 720
        base = np.zeros((h, w, 3), dtype=np.uint8)
        base[:, :] = (28, 34, 42)
        for gx in range(0, w, 80):
            cv2.line(base, (gx, 0), (gx, h), (42, 50, 60), 1)
        for gy in range(0, h, 80):
            cv2.line(base, (0, gy), (w, gy), (42, 50, 60), 1)

        frame_idx = 0
        while self._running:
            t0 = time.perf_counter()
            img = base.copy()
            cx = int((w * 0.5) + (w * 0.25) * np.sin(frame_idx * 0.08))
            cy = int((h * 0.42) + (h * 0.16) * np.cos(frame_idx * 0.06))
            cv2.circle(img, (cx, cy), 34, (0, 230, 150), -1)
            cv2.putText(img, "PRIMARY HEAD FPV (1280x720)", (350, 240), cv2.FONT_HERSHEY_SIMPLEX, 1.15, (230, 240, 250), 2, cv2.LINE_AA)
            cv2.putText(
                img,
                f"frame={frame_idx:05d}  t={time.strftime('%H:%M:%S')}",
                (440, 300),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (160, 220, 255),
                2,
                cv2.LINE_AA,
            )

            if self.enable_wrists:
                lw = np.full((240, 320, 3), (45, 36, 22), dtype=np.uint8)
                cv2.circle(lw, (160 + int(60 * np.sin(frame_idx * 0.1)), 120), 22, (255, 220, 0), -1)
                cv2.putText(lw, f"LEFT PALM #{frame_idx%100:02d}", (58, 195), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 235, 130), 2)
                self._publish_wrist("left_wrist", lw)

                rw = np.full((240, 320, 3), (24, 34, 52), dtype=np.uint8)
                cv2.circle(rw, (160 + int(60 * np.cos(frame_idx * 0.1)), 120), 22, (0, 184, 255), -1)
                cv2.putText(rw, f"RIGHT PALM #{frame_idx%100:02d}", (48, 195), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (130, 210, 255), 2)
                self._publish_wrist("right_wrist", rw)

            self._publish_head(img, "TEST-720P")
            frame_idx += 1
            dt = time.perf_counter() - t0
            if dt < 1.0 / 30.0:
                time.sleep(1.0 / 30.0 - dt)


def _create_h264_encoder(
    width: int,
    height: int,
    fps: int,
    bitrate: int,
    encoder_pref: str = "auto",
) -> Tuple[av.CodecContext, str]:
    candidates = (
        ["h264_nvenc", "libx264"]
        if encoder_pref == "auto"
        else (["h264_nvenc"] if encoder_pref == "nvenc" else ["libx264"])
    )
    last_err: Optional[Exception] = None
    for cname in candidates:
        try:
            ctx = av.CodecContext.create(cname, "w")
            ctx.width = width
            ctx.height = height
            ctx.pix_fmt = "yuv420p"
            ctx.time_base = Fraction(1, max(fps, 1))
            ctx.framerate = Fraction(max(fps, 1), 1)
            ctx.bit_rate = int(bitrate)
            ctx.gop_size = max(10, min(fps // 2, 15))
            ctx.max_b_frames = 0
            if cname == "h264_nvenc":
                ctx.options = {
                    "preset": "p1",
                    "tune": "ull",
                    "zerolatency": "1",
                    "delay": "0",
                    "rc-lookahead": "0",
                    "bf": "0",
                    "spatial-aq": "0",
                    "temporal-aq": "0",
                    "rc": "cbr",
                    "repeat_headers": "1",
                    "profile": "baseline",
                }
            else:
                ctx.options = {
                    "preset": "ultrafast",
                    "tune": "zerolatency",
                    "repeat-headers": "1",
                    "profile": "baseline",
                }
            ctx.open()
            return ctx, cname
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"无法初始化 H.264 编码器 ({candidates}): {last_err}")


class PicoFpvSession:
    """Event-driven zero-phase-wait Tri-View H.264 TCP sender to PICO MediaDecoder (default :12345)."""

    def __init__(
        self,
        frame_source: LatestFrameSource,
        req: CameraRequest,
        max_fps: int,
        max_bitrate: int,
        encoder_pref: str,
        fit: str,
        layout: str,
        stereo_mode: str,
        wrist_scale: float,
        rotate_left: int,
        rotate_right: int,
        show_hud: bool,
        crosshair: bool,
        preview: bool,
    ):
        self.frame_source = frame_source
        self.req = req
        self.width = max(64, req.width - (req.width % 2))
        self.height = max(64, req.height - (req.height % 2))
        self.max_fps = max(10, min(req.fps if req.fps > 0 else max_fps, max_fps))
        self.bitrate = max(500_000, min(req.bitrate if req.bitrate > 0 else max_bitrate, max_bitrate))
        self.encoder_pref = encoder_pref
        self.fit = fit
        self.layout = layout
        self.stereo_mode = stereo_mode
        self.wrist_scale = wrist_scale
        self.rotate_left = rotate_left
        self.rotate_right = rotate_right
        self.show_hud = show_hud
        self.crosshair = crosshair
        self.preview = preview
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._stream_loop, daemon=True, name="PicoFpvSender")

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def _connect_pico(self) -> Optional[socket.socket]:
        for attempt in range(1, 9):
            if self._stop.is_set():
                return None
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            # Tight SO_SNDBUF (128 KB) prevents kernel TCP bufferbloat (>300ms stale video buildup) on Wi-Fi.
            try:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 131072)
            except OSError:
                pass
            # DSCP EF (0xB8) / WMM high-priority QoS on 5 GHz Wi-Fi APs.
            try:
                sock.setsockopt(socket.IPPROTO_IP, socket.IP_TOS, 0xB8)
            except OSError:
                pass
            sock.settimeout(2.0)
            try:
                sock.connect((self.req.ip, self.req.port))
                sock.settimeout(3.0)
                print(
                    f"[FPV Stream] ✅ 已连接 PICO 视频接收端 {self.req.ip}:{self.req.port} "
                    f"({self.width}x{self.height}, layout={self.layout}, max {self.max_fps}fps, {self.bitrate/1e6:.1f} Mbps)",
                    flush=True,
                )
                return sock
            except Exception as exc:
                sock.close()
                print(
                    f"[FPV Stream] 连接 PICO {self.req.ip}:{self.req.port} 第 {attempt}/8 次重试: {exc}",
                    flush=True,
                )
                time.sleep(0.35)
        return None

    def _stream_loop(self) -> None:
        sock = self._connect_pico()
        if sock is None:
            print("[FPV Stream] 未能连上 PICO 视频端口，等待下一次 Listen 请求。", flush=True)
            return

        try:
            encoder, enc_name = _create_h264_encoder(
                self.width, self.height, self.max_fps, self.bitrate, self.encoder_pref
            )
            print(f"[FPV Stream] H.264 编码器已启动: {enc_name} (三摄合成事件驱动零等待模式)", flush=True)
        except Exception as exc:
            print(f"[FPV Stream] 编码器初始化失败: {exc}", flush=True)
            sock.close()
            return

        min_dt = 1.0 / self.max_fps
        last_seq = 0
        last_send_t = 0.0
        pts = 0
        sent_frames = 0
        sent_bytes = 0
        proc_ms_sum = 0.0
        t_stat = time.monotonic()
        sbs_buf = np.empty((self.height, (self.width // 2) * 2, 3), dtype=np.uint8) if self.stereo_mode == "sbs" else None
        placeholder = np.zeros((720, 1280, 3), dtype=np.uint8)
        cv2.putText(
            placeholder,
            "Waiting for G1 Head Camera...",
            (320, 370),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.3,
            (0, 220, 255),
            2,
            cv2.LINE_AA,
        )

        try:
            while not self._stop.is_set():
                seq, head_bgr, lw_bgr, rw_bgr, src_fps, src_tag = self.frame_source.get_latest_triview(
                    wait_seq=last_seq, timeout=0.25
                )
                if self._stop.is_set():
                    break

                now_perf = time.perf_counter()
                if head_bgr is None:
                    head_bgr = placeholder
                else:
                    # Only pace if source runs markedly faster than max_fps; never sleep on minor 30Hz jitter!
                    if seq != last_seq and last_send_t > 0.0:
                        elapsed_since_send = now_perf - last_send_t
                        if elapsed_since_send < min_dt * 0.80:
                            time.sleep(min_dt * 0.80 - elapsed_since_send)
                    last_seq = seq

                t0 = time.perf_counter()
                last_send_t = t0
                hud = f"{src_tag} | {src_fps:4.1f} FPS" if self.show_hud else ""
                if self.stereo_mode == "sbs":
                    out_bgr = format_sbs_stereo_frame(
                        head_bgr,
                        self.width,
                        self.height,
                        fit=self.fit,
                        hud_text=hud,
                        crosshair=self.crosshair,
                        left_wrist_bgr=lw_bgr,
                        right_wrist_bgr=rw_bgr,
                        layout=self.layout,
                        wrist_scale=self.wrist_scale,
                        rotate_left=self.rotate_left,
                        rotate_right=self.rotate_right,
                        out_buf=sbs_buf,
                    )
                else:
                    out_bgr = format_mono_cockpit_frame(
                        head_bgr,
                        self.width,
                        self.height,
                        fit=self.fit,
                        hud_text=hud,
                        crosshair=self.crosshair,
                        left_wrist_bgr=lw_bgr,
                        right_wrist_bgr=rw_bgr,
                        layout=self.layout,
                        wrist_scale=self.wrist_scale,
                        rotate_left=self.rotate_left,
                        rotate_right=self.rotate_right,
                    )
                if self.preview:
                    prev_img = out_bgr[:, : self.width // 2] if self.stereo_mode == "sbs" else out_bgr
                    cv2.imshow("G1 Tri-View FPV Preview", prev_img)
                    cv2.waitKey(1)

                # Fast multi-threaded OpenCV SIMD BGR->YUV420P avoids slow single-threaded PyAV swscale (~10ms -> ~1.5ms)
                yuv_i420 = cv2.cvtColor(out_bgr, cv2.COLOR_BGR2YUV_I420)
                vframe = av.VideoFrame.from_ndarray(yuv_i420, format="yuv420p")
                vframe.pts = pts
                pts += 1

                for pkt in encoder.encode(vframe):
                    payload = bytes(pkt)
                    if not payload:
                        continue
                    sock.sendall(struct.pack(">I", len(payload)) + payload)
                    sent_bytes += len(payload)
                    sent_frames += 1

                proc_ms_sum += (time.perf_counter() - t0) * 1000.0

                now_m = time.monotonic()
                if now_m - t_stat >= 3.0:
                    span = now_m - t_stat
                    avg_proc = proc_ms_sum / max(sent_frames, 1)
                    lw_fps, rw_fps = self.frame_source.get_wrist_fps()
                    l_str = f"{lw_fps:.1f}fps" if lw_bgr is not None else "OFF"
                    r_str = f"{rw_fps:.1f}fps" if rw_bgr is not None else "OFF"
                    w_stat = f"L={l_str} R={r_str}"
                    print(
                        f"[FPV Stream] -> {self.req.ip}:{self.req.port} | "
                        f"tx={sent_frames/span:.1f} fps, {(sent_bytes*8/span)/1e6:.2f} Mbps, "
                        f"pc_proc={avg_proc:.1f} ms | src={src_tag} ({src_fps:.1f} fps) | wrists({w_stat})",
                        flush=True,
                    )
                    sent_frames = 0
                    sent_bytes = 0
                    proc_ms_sum = 0.0
                    t_stat = now_m
        except (BrokenPipeError, ConnectionResetError, TimeoutError, OSError) as exc:
            print(f"[FPV Stream] PICO 已关闭接收窗口或连接断开 ({exc})，停止本次推流。", flush=True)
        finally:
            try:
                sock.close()
            except Exception:
                pass
            if self.preview:
                try:
                    cv2.destroyAllWindows()
                except Exception:
                    pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="G1 Tri-View (Head Primary + Dual Wrist Auxiliary) -> PICO 4 Ultra XRoboToolkit Streamer"
    )
    parser.add_argument(
        "--source",
        choices=["auto", "dds", "orin", "sim", "videohub", "test"],
        default="auto",
        help="Head video source: 'auto' (default), 'orin' (30fps V4L2), 'dds' (720p DDS), 'sim', 'videohub', 'test'",
    )
    parser.add_argument(
        "--stereo",
        choices=["sbs", "mono"],
        default="sbs",
        help="Frame packing: 'sbs' (default, REQUIRED for XRoboToolkit SetLERE L/R eye fusion -> 1 Head + 2 Wrists) or 'mono' (unsplit 2D preview only)",
    )
    parser.add_argument(
        "--layout",
        choices=["auto", "cockpit", "pip", "dock", "head"],
        default="auto",
        help=(
            "VR Tri-View layout: 'auto' (default: ergonomic 1-Head Center + Left/Right Wrist Wings cockpit), "
            "'cockpit', 'pip', 'dock', or 'head'"
        ),
    )
    parser.add_argument(
        "--wrist-scale",
        type=float,
        default=0.25,
        help="Wrist PiP width ratio in 'pip' mode (default: 0.25)",
    )
    parser.add_argument("--rotate-left", type=int, choices=[0, 90, 180, 270], default=180, help="Rotate left wrist image (deg, default 180 for upward fingertips)")
    parser.add_argument("--rotate-right", type=int, choices=[0, 90, 180, 270], default=180, help="Rotate right wrist image (deg, default 180 for upward fingertips)")
    parser.add_argument("--dds-res", type=int, default=720, help="Preferred DDS rt/frontvideostream resolution (default: 720)")
    parser.add_argument("--orin-host", type=str, default="192.168.123.164", help="G1 Orin IP (default: 192.168.123.164)")
    parser.add_argument("--orin-port", type=int, default=8765, help="G1 Orin onboard server port (default: 8765)")
    parser.add_argument("--sim-host", type=str, default="127.0.0.1", help="MuJoCo image publish host (default: 127.0.0.1)")
    parser.add_argument("--sim-port", type=int, default=5555, help="MuJoCo image publish ZMQ port (default: 5555)")
    parser.add_argument("--iface", type=str, default="enp46s0", help="Wired interface to G1 for DDS (default: enp46s0)")
    parser.add_argument("--listen-host", type=str, default="0.0.0.0", help="XRoboToolkit control TCP bind IP")
    parser.add_argument("--listen-port", type=int, default=13579, help="XRoboToolkit control TCP port (default: 13579)")
    parser.add_argument("--send-to", type=str, default="", help="Optional direct push 'PICO_IP:12345'")
    parser.add_argument("--width", type=int, default=2560, help="Direct-push width (default 2560 for ZEDMINI)")
    parser.add_argument("--height", type=int, default=720, help="Direct-push height (default 720 for ZEDMINI)")
    parser.add_argument("--fps", type=int, default=30, help="Max streaming FPS cap (default: 30)")
    parser.add_argument("--bitrate", type=int, default=3_500_000, help="Max H.264 bitrate in bps (default: 3500000 for low-latency Wi-Fi)")
    parser.add_argument("--encoder", choices=["auto", "nvenc", "x264"], default="auto", help="H.264 encoder preference")
    parser.add_argument("--fit", choices=["letterbox", "crop", "stretch"], default="letterbox", help="Head aspect fit mode")
    parser.add_argument("--no-hud", action="store_true", help="Disable corner FPS overlay")
    parser.add_argument("--crosshair", action="store_true", help="Show subtle center grasping crosshair")
    parser.add_argument("--preview", action="store_true", help="Also show single-eye Tri-View preview on PC")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    running = True
    session_lock = threading.Lock()
    active_session: list[Optional[PicoFpvSession]] = [None]

    def _stop_session() -> None:
        with session_lock:
            if active_session[0] is not None:
                active_session[0].stop()
                active_session[0] = None

    def _start_session(req: CameraRequest) -> None:
        _stop_session()
        sess = PicoFpvSession(
            frame_source=frame_source,
            req=req,
            max_fps=args.fps,
            max_bitrate=args.bitrate,
            encoder_pref=args.encoder,
            fit=args.fit,
            layout=args.layout,
            stereo_mode=args.stereo,
            wrist_scale=args.wrist_scale,
            rotate_left=args.rotate_left,
            rotate_right=args.rotate_right,
            show_hud=not args.no_hud,
            crosshair=args.crosshair,
            preview=args.preview,
        )
        with session_lock:
            active_session[0] = sess
        sess.start()

    def _on_signal(signum, _frame):
        nonlocal running
        print(f"\n[FPV Server] 收到信号 ({signum})，正在安全停止推流...", flush=True)
        running = False

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    print("=" * 76, flush=True)
    print("  G1 双眼融合第一视角 (1 头部居中 + 2 腕部底栏) -> PICO 4 Ultra 低延迟推流 (v4.1)", flush=True)
    print(f"  视频来源 : {args.source} | 模式: stereo={args.stereo}, layout={args.layout} (rotL={args.rotate_left}, rotR={args.rotate_right})", flush=True)
    print(f"  控制监听 : TCP {args.listen_host}:{args.listen_port} (XRoboToolkit 下拉选 PICO4U -> Listen 输入本机 Wi-Fi IP)", flush=True)
    print(f"  编码配置 : encoder={args.encoder}, 事件驱动零等待, max_fps={args.fps}, max_bitrate={args.bitrate/1e6:.1f} Mbps", flush=True)
    print("=" * 76, flush=True)

    frame_source = LatestFrameSource(
        source=args.source,
        orin_host=args.orin_host,
        orin_port=args.orin_port,
        sim_host=args.sim_host,
        sim_port=args.sim_port,
        net_iface=args.iface,
        dds_res=args.dds_res,
        enable_wrists=(args.layout != "head"),
    )

    if args.send_to:
        host, port_s = args.send_to.rsplit(":", 1)
        _start_session(
            CameraRequest(
                width=args.width,
                height=args.height,
                fps=args.fps,
                bitrate=args.bitrate,
                enable_mv_hevc=0,
                render_mode=2,
                port=int(port_s),
                camera="ZED",
                ip=host.strip(),
            )
        )
        try:
            while running:
                time.sleep(0.2)
        finally:
            _stop_session()
            frame_source.stop()
            print("[FPV Server] 已退出。", flush=True)
        return

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((args.listen_host, args.listen_port))
    srv.listen(4)
    srv.settimeout(0.5)
    print(f"[FPV Server] ✅ 等待 PICO 4 Ultra 在 XRoboToolkit 点击 Listen 接入 (:{args.listen_port})...", flush=True)

    def _handle_control_client(conn: socket.socket, peer: Tuple[str, int]) -> None:
        peer_ip, peer_port = peer
        print(f"[FPV Control] PICO 控制连接已建立: {peer_ip}:{peer_port}", flush=True)
        conn.settimeout(1.0)
        try:
            while running:
                try:
                    hdr = _recv_exact(conn, 4)
                except socket.timeout:
                    continue
                if hdr is None:
                    break
                (body_len,) = struct.unpack(">I", hdr)
                if body_len <= 0 or body_len > 2 * 1024 * 1024:
                    break
                body = _recv_exact(conn, body_len)
                if body is None:
                    break
                try:
                    cmd, payload = deserialize_network_protocol(body)
                except Exception as exc:
                    print(f"[FPV Control] 协议解析失败: {exc}", flush=True)
                    continue

                if cmd == "OPEN_CAMERA":
                    req = deserialize_camera_request(payload)
                    if not req.ip or req.ip == "0.0.0.0":
                        req.ip = peer_ip
                    print(
                        f"[FPV Control] 收到 OPEN_CAMERA: preset={req.camera}, "
                        f"{req.width}x{req.height}@{req.fps}fps, target={req.ip}:{req.port}",
                        flush=True,
                    )
                    _start_session(req)
                elif cmd == "CLOSE_CAMERA":
                    print("[FPV Control] 收到 CLOSE_CAMERA，停止推流。", flush=True)
                    _stop_session()
                elif cmd == "PING":
                    try:
                        conn.sendall(serialize_network_protocol("PONG", payload))
                    except Exception:
                        break
        except Exception as exc:
            print(f"[FPV Control] 控制连接异常 ({peer_ip}): {exc}", flush=True)
        finally:
            try:
                conn.close()
            except Exception:
                pass
            print(f"[FPV Control] PICO 控制连接已断开 ({peer_ip}:{peer_port})。", flush=True)

    try:
        while running:
            try:
                conn, peer = srv.accept()
            except socket.timeout:
                continue
            threading.Thread(target=_handle_control_client, args=(conn, peer), daemon=True).start()
    finally:
        _stop_session()
        frame_source.stop()
        try:
            srv.close()
        except Exception:
            pass
        print("[FPV Server] 已安全退出。", flush=True)


if __name__ == "__main__":
    main()

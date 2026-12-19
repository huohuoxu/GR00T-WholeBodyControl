#!/usr/bin/env python3
"""G1 Onboard Sensor & Revo2 Tactile Hand Bridge (`g1_onboard_server.py`).

Runs directly on G1 Orin NX (`192.168.123.164`) inside the pre-installed `g1-sdk311` Conda env
with ZERO extra dependencies:
  /home/unitree/miniconda3/envs/g1-sdk311/bin/python /home/unitree/g1-bringup/g1_onboard_server.py --port 8765 --iface eth0

Exposes over direct Ethernet (`http://192.168.123.164:8765`):
- `GET  /health`              : Hardware binding & live stream readiness diagnostics
- `GET  /hand/state`          : 12 Revo2 motor positions/currents/states + 10 fingertip normal/tangential/proximity + primitive status
- `GET  /hand/primitives`     : List all 6 staged atomic tactile grasp primitives (P1..P6) & aliases
- `POST /hand/primitive`      : Run Orin 50 Hz staged tactile grasp + hybrid position/current force-hold + slip reflex
- `POST /hand/calibrate_touch`: Hardware tactile zero-drift reset+calibrate (`0x1F`) + software baseline capture
- `POST /hand/command`        : Direct 6-DOF pure-position fallback (disarms primitive engine on commanded side)
- `GET  /cameras/snapshot`    : Synchronized Left Wrist RGB (`HHW001`), Right Wrist RGB (`HHW002`),
                                Head D435i RGB (passive DDS `rt/frontvideostream` H.264 -> GStreamer pipe),
                                and Head D435i 16-bit millimeter Depth (`Z16` in `/dev/shm`, never touching `/dev/video4`!)
"""

from __future__ import annotations

import argparse
import asyncio
import base64
from collections import deque
from dataclasses import fields, is_dataclass
import fcntl
import glob
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import struct
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

# BrainCo Stark SDK path on G1 Orin
STARK_PY_DIR = "/home/unitree/g1-bringup/brainco-hand-sdk/python"
if os.path.isdir(STARK_PY_DIR) and STARK_PY_DIR not in sys.path:
    sys.path.insert(0, STARK_PY_DIR)

BRAINCO_USB_VID = "1a86"
BRAINCO_USB_PID = "55ec"  # Dual RS-485 CH343; strictly skip 1a86:55e7 onboard chip
LEFT_SLAVE_ID = 0x7E
RIGHT_SLAVE_ID = 0x7F

HEAD_RGB_UDEV = "/dev/g1_cam_head_rgb"
LEFT_WRIST_UDEV = "/dev/g1_cam_left_wrist"
RIGHT_WRIST_UDEV = "/dev/g1_cam_right_wrist"
LEFT_WRIST_UVC = "/dev/v4l/by-id/usb-Abham_Abham_Image_HHW001-video-index0"
RIGHT_WRIST_UVC = "/dev/v4l/by-id/usb-Abham_Abham_Image_HHW002-video-index0"
D435I_DEPTH_BIN = "/home/unitree/g1-bringup/g1_d435i_depth"
FRONT_VIDEO_TOPIC = "rt/frontvideostream"


def _encode_jpg_b64(img_bgr: Optional[np.ndarray], quality: int = 82) -> str:
    if img_bgr is None:
        return ""
    ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    return base64.b64encode(buf.tobytes()).decode("ascii") if ok else ""


def _encode_png16_b64(depth_mm: Optional[np.ndarray]) -> str:
    if depth_mm is None:
        return ""
    ok, buf = cv2.imencode(".png", depth_mm.astype(np.uint16))
    return base64.b64encode(buf.tobytes()).decode("ascii") if ok else ""


def discover_realsense_rgb_v4l2() -> Optional[str]:
    """Auto-discover Intel RealSense D435i (`8086:0b3a`) V4L2 RGB Color node (`YUYV`).

    Prioritizes fixed udev symlink `/dev/g1_cam_head_rgb` when installed.
    """
    if os.path.exists(HEAD_RGB_UDEV):
        return os.path.realpath(HEAD_RGB_UDEV)
    vidioc_enum_fmt = 0xC0405602  # 64-bit Linux struct v4l2_fmtdesc
    for sys_v in sorted(glob.glob("/sys/class/video4linux/video*")):
        real_path = os.path.realpath(sys_v)
        parts = real_path.split("/")
        vid, pid = "", ""
        for idx in range(len(parts), 1, -1):
            cand = "/".join(parts[:idx])
            vf, pf = os.path.join(cand, "idVendor"), os.path.join(cand, "idProduct")
            if os.path.isfile(vf) and os.path.isfile(pf):
                try:
                    vid = open(vf, "r", encoding="utf-8").read().strip().lower()
                    pid = open(pf, "r", encoding="utf-8").read().strip().lower()
                except OSError:
                    pass
                break
        if (vid, pid) != ("8086", "0b3a"):
            continue
        dev_node = "/dev/" + os.path.basename(sys_v)
        try:
            fd = os.open(dev_node, os.O_RDONLY | os.O_NONBLOCK)
            try:
                for fmt_idx in range(8):
                    buf = bytearray(struct.pack("=II32sI20s", fmt_idx, 1, b"", 0, b""))
                    try:
                        fcntl.ioctl(fd, vidioc_enum_fmt, buf)
                    except OSError:
                        break
                    _, _, _, _, pixfmt, _ = struct.unpack("=III32sI16s", buf)
                    fourcc = struct.pack("<I", pixfmt).decode("latin1", "replace")
                    if fourcc == "YUYV":
                        return dev_node
            finally:
                os.close(fd)
        except OSError:
            continue
    return None


_DDS_INIT_LOCK = threading.Lock()
_DDS_INITIALIZED = False


def _ensure_dds_channel(net_iface: str) -> None:
    """Initialize CycloneDDS / unitree_sdk2py channel once per process."""
    global _DDS_INITIALIZED
    with _DDS_INIT_LOCK:
        if _DDS_INITIALIZED:
            return
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize

        ChannelFactoryInitialize(0, net_iface)
        _DDS_INITIALIZED = True


def _is_video4_held_by_videohub() -> bool:
    try:
        out = subprocess.check_output(["ps", "-eo", "args"], text=True)
        return any("videohub_pc4" in ln and "/dev/video4" in ln for ln in out.splitlines())
    except Exception:
        return False


def _release_videohub_pc4_via_sdk(net_iface: str) -> bool:
    """Officially stop Unitree `video_hub_pc4` (protect=0) via RobotStateClient.ServiceSwitch.

    Releases `/dev/video4` cleanly for 1280x720@30fps direct V4L2 capture without touching
    `/unitree/etc/` or any motion/safety services. Fully reversible via ServiceSwitch(..., True).
    """
    try:
        _ensure_dds_channel(net_iface)
        from unitree_sdk2py.go2.robot_state.robot_state_client import RobotStateClient

        client = RobotStateClient()
        client.SetTimeout(3.0)
        client.Init()
        code = client.ServiceSwitch("video_hub_pc4", False)
        print(
            f"[Onboard Camera] Official SDK2 ServiceSwitch('video_hub_pc4', False) => code={code}",
            flush=True,
        )
        if code == 0:
            for _ in range(15):
                if not _is_video4_held_by_videohub():
                    return True
                time.sleep(0.15)
        return not _is_video4_held_by_videohub()
    except Exception as exc:
        print(f"[Onboard Camera] SDK2 ServiceSwitch('video_hub_pc4', False) failed: {exc}", flush=True)
        return False


def discover_brainco_rs485_ports() -> List[str]:
    """Return `/dev/ttyCH343USB*` devices matching BrainCo Dual RS-485 (`1a86:55ec`) via sysfs."""
    matched: List[str] = []
    for sys_tty in sorted(glob.glob("/sys/class/tty/ttyCH343USB*")):
        real_path = os.path.realpath(sys_tty)
        parts = real_path.split("/")
        vid, pid = "", ""
        for idx in range(len(parts), 1, -1):
            cand = "/".join(parts[:idx])
            vf = os.path.join(cand, "idVendor")
            pf = os.path.join(cand, "idProduct")
            if os.path.isfile(vf) and os.path.isfile(pf):
                try:
                    vid = open(vf, "r", encoding="utf-8").read().strip().lower()
                    pid = open(pf, "r", encoding="utf-8").read().strip().lower()
                except OSError:
                    pass
                break
        if vid == BRAINCO_USB_VID and pid == BRAINCO_USB_PID:
            dev_node = "/dev/" + os.path.basename(sys_tty)
            if os.path.exists(dev_node):
                matched.append(dev_node)
    return matched


# ---------------------------------------------------------------------------
# Revo2 6-DOF Tactile Grasp Primitives (P1..P6) & 50 Hz Closed-Loop Engine
# ---------------------------------------------------------------------------
# Channel ordering (BrainCo Stark Normalized [0..1000], thumb_flex <= 500):
#   [0] thumb_flex, [1] thumb_aux (opposition), [2] index, [3] middle, [4] ring, [5] pinky
# 5 Capacitive Tactile Sensors (thumb, index, middle, ring, pinky) -> motor channel:
SENSOR_TO_CH: Dict[int, int] = {0: 0, 1: 2, 2: 3, 3: 4, 4: 5}
CH_TO_SENSOR: Dict[int, int] = {0: 0, 2: 1, 3: 2, 4: 3, 5: 4}
HARD_MAX_CURRENT = 620
PROX_SLOW_DELTA = 1500.0
IDLE_POSES_1000: Dict[str, List[int]] = {
    "open": [0, 0, 0, 0, 0, 0],
    "pregrasp": [0, 860, 0, 0, 0, 0],
}

PRIMITIVE_SPECS: Dict[str, Dict[str, Any]] = {
    "open": {
        "code": "P0",
        "label": "自然全张开 (Release/Open)",
        "description": "逆序松手并回到待机姿态（先退拇指再展四指，避免刮倒物体）",
        "preshape_pos": [0, 0, 0, 0, 0, 0],
        "enclose_pos": [0, 0, 0, 0, 0, 0],
        "enclose_speed": 450,
        "thumb_delay_s": 0.0,
        "min_hold_delay_s": 0.0,
        "force_channels": [],
        "pos_lock_channels": [0, 1, 2, 3, 4, 5],
        "contact_thresh": 10.0,
        "min_contact_fingers": 2,
        "base_hold_current": [0, 0, 0, 0, 0, 0],
        "max_hold_current": 0,
        "slip_var_thresh": 9999.0,
        "slip_current_step": 0,
        "enclose_overdrive": 0,
        "adaptive_stiffness": False,
    },
    "cylinder_power": {
        "code": "P1",
        "label": "圆柱防推飞包络抓 (Cylinder Power)",
        "description": "抓水瓶/圆柱防推飞：先四指卷入包络(0.25s)再拇指对掌并扣紧，ThumbAux锁位+五指电流保压+防滑",
        "preshape_pos": [0, 860, 0, 0, 0, 0],
        "enclose_pos": [480, 860, 880, 880, 880, 880],
        "enclose_speed": 420,
        "thumb_delay_s": 0.25,
        "thumb_aux_to_flex_s": 0.17,
        "min_hold_delay_s": 0.46,
        "min_hold_delay_pregrasp_s": 0.28,
        "force_channels": [0, 2, 3, 4, 5],
        "pos_lock_channels": [1],
        "contact_thresh": 12.0,
        "min_contact_fingers": 2,
        "base_hold_current": [340, 0, 340, 340, 340, 340],
        "max_hold_current": 560,
        "slip_var_thresh": 450.0,
        "slip_current_step": 65,
        "enclose_overdrive": 40,
        "adaptive_stiffness": False,
    },
    "spherical_apple": {
        "code": "P2",
        "label": "球形三点对掌抓苹果 (Spherical Apple)",
        "description": "抓苹果/球体：轻扣先张大C虎口(thumb_aux=880)，深扣四指包络+接近减速+拇指滞后0.16s锁球+高敏防滑",
        "preshape_pos": [0, 880, 120, 120, 100, 80],
        "enclose_pos": [490, 880, 860, 860, 780, 700],
        "enclose_speed": 360,
        "thumb_delay_s": 0.16,
        "min_hold_delay_s": 0.22,
        "force_channels": [0, 2, 3, 4, 5],
        "pos_lock_channels": [1],
        "contact_thresh": 10.0,
        "min_contact_fingers": 2,
        "base_hold_current": [370, 0, 360, 360, 330, 300],
        "max_hold_current": 580,
        "slip_var_thresh": 350.0,
        "slip_current_step": 75,
        "enclose_overdrive": 40,
        "adaptive_stiffness": False,
    },
    "precision_tripod": {
        "code": "P3",
        "label": "精密三指指尖捏取 (Precision Tripod)",
        "description": "抓小零件/笔/小块：无名/小指避让锁位，拇指+食指+中指慢速对称捏合并轻接触即锁+柔和保压",
        "preshape_pos": [0, 840, 0, 0, 180, 180],
        "enclose_pos": [460, 840, 740, 740, 180, 180],
        "enclose_speed": 220,
        "thumb_delay_s": 0.06,
        "min_hold_delay_s": 0.14,
        "force_channels": [0, 2, 3],
        "pos_lock_channels": [1, 4, 5],
        "contact_thresh": 10.0,
        "min_contact_fingers": 2,
        "base_hold_current": [180, 0, 170, 170, 0, 0],
        "max_hold_current": 340,
        "slip_var_thresh": 300.0,
        "slip_current_step": 45,
        "enclose_overdrive": 20,
        "adaptive_stiffness": False,
    },
    "lateral_key": {
        "code": "P4",
        "label": "侧捏卡片/钥匙 (Lateral Key)",
        "description": "抓卡片/薄片/钥匙：先四指弯成支撑平台(0.24s)锁位，再仅大拇指向食指侧面下压并单指电流保压",
        "preshape_pos": [0, 260, 780, 820, 840, 840],
        "enclose_pos": [480, 260, 780, 820, 840, 840],
        "enclose_speed": 340,
        "thumb_delay_s": 0.24,
        "min_hold_delay_s": 0.30,
        "force_channels": [0],
        "pos_lock_channels": [1, 2, 3, 4, 5],
        "contact_thresh": 10.0,
        "min_contact_fingers": 1,
        "base_hold_current": [300, 0, 0, 0, 0, 0],
        "max_hold_current": 500,
        "slip_var_thresh": 320.0,
        "slip_current_step": 60,
        "enclose_overdrive": 30,
        "adaptive_stiffness": False,
    },
    "hook_carry": {
        "code": "P5",
        "label": "四指钩提重物/袋子 (Hook Carry)",
        "description": "提塑料袋/提手：大拇指完全让开锁0，四指钩状高电流承重保压+切向滑移增益",
        "preshape_pos": [0, 0, 200, 200, 200, 200],
        "enclose_pos": [0, 0, 680, 680, 680, 680],
        "enclose_speed": 380,
        "thumb_delay_s": 0.0,
        "min_hold_delay_s": 0.16,
        "force_channels": [2, 3, 4, 5],
        "pos_lock_channels": [0, 1],
        "contact_thresh": 12.0,
        "min_contact_fingers": 2,
        "base_hold_current": [0, 0, 420, 420, 420, 420],
        "max_hold_current": 620,
        "slip_var_thresh": 500.0,
        "slip_current_step": 70,
        "enclose_overdrive": 40,
        "adaptive_stiffness": False,
    },
    "soft_adaptive": {
        "code": "P6",
        "label": "自适应轻柔抓纸杯/蛋 (Soft Adaptive)",
        "description": "抓纸杯/鸡蛋/草莓：超低速包络 + 10帧触觉刚度在线分类(soft/medium/hard)自动匹配轻柔/中/硬保压电流",
        "preshape_pos": [0, 860, 0, 0, 0, 0],
        "enclose_pos": [480, 860, 860, 860, 800, 740],
        "enclose_speed": 150,
        "thumb_delay_s": 0.15,
        "min_hold_delay_s": 0.20,
        "force_channels": [0, 2, 3, 4, 5],
        "pos_lock_channels": [1],
        "contact_thresh": 8.0,
        "min_contact_fingers": 2,
        "base_hold_current": [200, 0, 200, 200, 180, 160],
        "max_hold_current": 540,
        "slip_var_thresh": 280.0,
        "slip_current_step": 55,
        "enclose_overdrive": 25,
        "adaptive_stiffness": True,
    },
}

PRIMITIVE_ALIASES: Dict[str, str] = {
    "p0": "open",
    "open": "open",
    "flat_open": "open",
    "release": "open",
    "rest": "open",
    "p1": "cylinder_power",
    "cylinder_power": "cylinder_power",
    "cylinder": "cylinder_power",
    "bottle": "cylinder_power",
    "power": "cylinder_power",
    "fist": "cylinder_power",
    "p2": "spherical_apple",
    "spherical_apple": "spherical_apple",
    "spherical": "spherical_apple",
    "apple": "spherical_apple",
    "sphere": "spherical_apple",
    "ball": "spherical_apple",
    "tripod_sphere": "spherical_apple",
    "p3": "precision_tripod",
    "precision_tripod": "precision_tripod",
    "precision": "precision_tripod",
    "tripod": "precision_tripod",
    "pinch": "precision_tripod",
    "fine": "precision_tripod",
    "p4": "lateral_key",
    "lateral_key": "lateral_key",
    "lateral": "lateral_key",
    "key": "lateral_key",
    "card": "lateral_key",
    "thin": "lateral_key",
    "side_pinch": "lateral_key",
    "p5": "hook_carry",
    "hook_carry": "hook_carry",
    "hook": "hook_carry",
    "carry": "hook_carry",
    "bag": "hook_carry",
    "handle": "hook_carry",
    "p6": "soft_adaptive",
    "soft_adaptive": "soft_adaptive",
    "soft": "soft_adaptive",
    "adaptive": "soft_adaptive",
    "fragile": "soft_adaptive",
    "cup": "soft_adaptive",
    "egg": "soft_adaptive",
    "gentle": "soft_adaptive",
}


def resolve_primitive_name(name: str) -> str:
    key = str(name or "").strip().lower().replace("-", "_")
    if key in PRIMITIVE_ALIASES:
        return PRIMITIVE_ALIASES[key]
    raise ValueError(
        f"Unknown primitive '{name}'. Valid primitives: {list(PRIMITIVE_SPECS.keys())} (or aliases p1..p6)"
    )


def _clamp_6dof(vals: List[int]) -> List[int]:
    out = [int(max(0, min(1000, int(round(v))))) for v in vals]
    out[0] = min(out[0], 500)
    return out


def _clamp_speeds(vals: List[int]) -> List[int]:
    return [int(max(50, min(1000, int(round(v))))) for v in vals]


def _motor_state_name(st: Any) -> str:
    s = str(st)
    if "." in s:
        s = s.rsplit(".", 1)[-1]
    return s


class HandPrimitiveStateMachine:
    """Pure-Python 50 Hz per-hand tactile grasp primitive controller (100% hardware-independent & unit-testable).

    Lifecycle per grasp:
      DISARMED (zero commands) -> IDLE -> PRE_SHAPE -> ENCLOSE -> [PROBE (P6)] -> FORCE_HOLD (+SLIP_REFLEX) -> RELEASE -> IDLE
    """

    def __init__(self, side: str) -> None:
        self.side = side
        self.armed: bool = False
        self.stage: str = "DISARMED"
        self.primitive: str = "open"
        self.progress: float = 0.0
        self.use_force_hold: bool = True
        self.idle_pose: str = "open"
        self.force_scale: float = 1.0

        self.soft_baseline: List[float] = [0.0] * 5
        self.prox_baseline: List[float] = [0.0] * 5
        self.tangential_hist: List[deque] = [deque(maxlen=10) for _ in range(5)]

        self._enclose_start_t: Optional[float] = None
        self._release_start_t: Optional[float] = None
        self._last_active_pos: List[int] = [0, 0, 0, 0, 0, 0]
        self._enclose_lock_pos: Dict[int, int] = {}

        # P6 soft_adaptive stiffness probe state
        self._probe_start_t: Optional[float] = None
        self._probe_ticks: int = 0
        self._probe_start_pos: Dict[int, float] = {}
        self._probe_start_force: Dict[int, float] = {}
        self.stiffness_class: str = "unknown"
        self.stiffness_slope: float = 0.0

        # FORCE_HOLD & tangential slip reflex state
        self._hold_base_currents: Dict[int, int] = {}
        self._hold_max_current: int = HARD_MAX_CURRENT
        self._hold_slip_step: int = 55
        self._slip_boost: Dict[int, int] = {}
        self._last_slip_t: Dict[int, float] = {}
        self._empty_hold_since: Optional[float] = None
        self.slip_events: int = 0

        # Telemetry snapshots
        self.last_net_normal: List[float] = [0.0] * 5
        self.last_tangential_var: List[float] = [0.0] * 5
        self.last_cmd_positions: List[int] = [0, 0, 0, 0, 0, 0]
        self.last_cmd_currents: List[int] = [0, 0, 0, 0, 0, 0]

    def set_baselines(self, normal_base: List[float], prox_base: List[float]) -> None:
        if len(normal_base) >= 5:
            self.soft_baseline = [float(x) for x in normal_base[:5]]
        if len(prox_base) >= 5:
            self.prox_baseline = [float(x) for x in prox_base[:5]]

    def _reset_grasp_state(self) -> None:
        self._enclose_start_t = None
        self._enclose_lock_pos.clear()
        self._probe_start_t = None
        self._probe_ticks = 0
        self._probe_start_pos.clear()
        self._probe_start_force.clear()
        self.stiffness_class = "unknown"
        self.stiffness_slope = 0.0
        self._hold_base_currents.clear()
        self._slip_boost.clear()
        self._last_slip_t.clear()
        self._empty_hold_since = None
        self.last_cmd_currents = [0] * 6

    def disarm(self) -> None:
        self.armed = False
        self.stage = "DISARMED"
        self.progress = 0.0
        self._release_start_t = None
        self._reset_grasp_state()

    def set_command(
        self,
        primitive: str,
        progress: float,
        use_force_hold: bool = True,
        idle_pose: str = "open",
        force_scale: float = 1.0,
    ) -> None:
        canon = resolve_primitive_name(primitive)
        prog = float(max(0.0, min(1.0, float(progress))))
        ipose = "pregrasp" if str(idle_pose).strip().lower() == "pregrasp" else "open"
        fscale = float(max(0.3, min(1.5, float(force_scale))))

        if canon != self.primitive and canon != "open" and prog > 0.02:
            # Switching between two active grasp primitives resets active phase/force-hold cleanly
            self._reset_grasp_state()
            if self.stage in ("FORCE_HOLD", "PROBE", "ENCLOSE"):
                self.stage = "ENCLOSE" if prog > 0.25 else "PRE_SHAPE"

        self.primitive = canon
        self.progress = prog
        self.use_force_hold = bool(use_force_hold)
        self.idle_pose = ipose
        self.force_scale = fscale
        if not self.armed:
            self.armed = True
            self.stage = "IDLE"

    def _idle_target(self) -> List[int]:
        return list(IDLE_POSES_1000.get(self.idle_pose, IDLE_POSES_1000["open"]))

    def _compute_enclose_targets(
        self,
        spec: Dict[str, Any],
        prog: float,
        el: float,
        idle: List[int],
    ) -> Tuple[List[int], List[int]]:
        enclose = list(spec["enclose_pos"])
        preshape = list(spec["preshape_pos"])
        base_spd = int(spec["enclose_speed"])
        pos = list(idle)
        spds = [base_spd] * 6

        close_u = float(max(0.0, min(1.0, (prog - 0.22) / 0.78)))
        if self.primitive == "cylinder_power":
            four_u = float(max(0.0, min(1.0, prog / 0.75)))
            if self.idle_pose == "pregrasp":
                # ThumbAux already opposed at 860 -> wrap 4 fingers FIRST, thumb_flex follows after 0.22s
                pos[1] = 860
                for ch in (2, 3, 4, 5):
                    pos[ch] = int(round(enclose[ch] * four_u))
                flex_gate = float(max(0.0, min(1.0, (el - 0.22) / 0.16)))
                pos[0] = int(round(enclose[0] * min(1.0, prog / 0.85) * flex_gate))
            else:
                # From flat open [0,0,0,0,0,0]:
                # Phase 1 (0..0.25s): ONLY 4 fingers curl in (thumb [0,0] completely clear -> ZERO bottle push!)
                # Phase 2 (0.25..0.42s): thumb_aux swings cleanly to 860, thumb_flex still 0
                # Phase 3 (0.42s+): thumb_flex clamps to 480
                for ch in (2, 3, 4, 5):
                    pos[ch] = int(round(enclose[ch] * four_u))
                d1 = float(spec["thumb_delay_s"])
                d2 = d1 + float(spec.get("thumb_aux_to_flex_s", 0.17))
                thumb_u = float(max(0.0, min(1.0, (prog - 0.30) / 0.70)))
                aux_gate = float(max(0.0, min(1.0, (el - d1) / max(0.08, d2 - d1))))
                flex_gate = float(max(0.0, min(1.0, (el - d2) / 0.16)))
                pos[1] = int(round(enclose[1] * min(1.0, thumb_u * 1.35) * aux_gate))
                pos[0] = int(round(enclose[0] * thumb_u * flex_gate))
        elif self.primitive == "lateral_key":
            # Phase 1 (0..0.24s): 4-finger anvil forms first, thumb_flex stays 0
            # Phase 2 (0.24s+): ONLY thumb_flex presses down onto index side
            for ch in (1, 2, 3, 4, 5):
                pos[ch] = int(enclose[ch])
            spds[1] = max(base_spd, 400)
            flex_gate = float(max(0.0, min(1.0, (el - float(spec["thumb_delay_s"])) / 0.16)))
            pos[0] = int(round(enclose[0] * close_u * flex_gate))
        elif self.primitive == "hook_carry":
            pos[0] = 0
            pos[1] = 0
            for ch in (2, 3, 4, 5):
                pos[ch] = int(round(preshape[ch] + (enclose[ch] - preshape[ch]) * close_u))
        else:
            # spherical_apple, precision_tripod, soft_adaptive:
            # thumb_aux immediately holds opposition; active fingers wrap; thumb_flex lags gently
            pos[1] = int(enclose[1])
            spds[1] = max(base_spd, 480)
            for ch in (2, 3, 4, 5):
                if ch in spec["pos_lock_channels"]:
                    pos[ch] = int(enclose[ch])
                else:
                    pos[ch] = int(round(preshape[ch] + (enclose[ch] - preshape[ch]) * close_u))
            td = float(spec["thumb_delay_s"])
            flex_gate = 1.0 if td <= 0.0 else float(max(0.0, min(1.0, (el - td) / 0.15)))
            pos[0] = int(round(enclose[0] * close_u * flex_gate))

        return _clamp_6dof(pos), _clamp_speeds(spds)

    def _enter_force_hold(
        self,
        spec: Dict[str, Any],
        base_override: Optional[int] = None,
        max_override: Optional[int] = None,
        slip_override: Optional[int] = None,
    ) -> None:
        self.stage = "FORCE_HOLD"
        self._slip_boost.clear()
        self._last_slip_t.clear()
        self._empty_hold_since = None
        self._hold_max_current = min(
            HARD_MAX_CURRENT,
            int(max_override if max_override is not None else spec["max_hold_current"]),
        )
        self._hold_slip_step = int(
            slip_override if slip_override is not None else spec["slip_current_step"]
        )
        self._hold_base_currents = {}
        for ch in spec["force_channels"]:
            if base_override is not None:
                b = int(base_override)
            else:
                b = int(spec["base_hold_current"][ch])
            self._hold_base_currents[ch] = max(0, min(self._hold_max_current, b))

    def step(
        self,
        now_s: float,
        pos_1000: List[int],
        normal_raw: List[float],
        tangential_raw: List[float],
        prox_raw: List[float],
        motor_states: List[Any],
        motor_currents: List[int],
    ) -> Dict[str, Any]:
        # 1. Always update zero-removed tactile & tangential variance telemetry
        net_normal = [
            max(0.0, float(normal_raw[i]) - self.soft_baseline[i]) if i < len(normal_raw) else 0.0
            for i in range(5)
        ]
        net_prox = [
            max(0.0, float(prox_raw[i]) - self.prox_baseline[i]) if i < len(prox_raw) else 0.0
            for i in range(5)
        ]
        t_vars: List[float] = []
        for i in range(5):
            tv = float(tangential_raw[i]) if i < len(tangential_raw) else 0.0
            self.tangential_hist[i].append(tv)
            if len(self.tangential_hist[i]) >= 10:
                arr = list(self.tangential_hist[i])
                mean = sum(arr) / len(arr)
                var = sum((x - mean) ** 2 for x in arr) / len(arr)
                t_vars.append(float(var))
            else:
                t_vars.append(0.0)
        self.last_net_normal = net_normal
        self.last_tangential_var = t_vars

        if not self.armed:
            self.stage = "DISARMED"
            self.last_cmd_currents = [0] * 6
            return {"mode": "none", "stage": "DISARMED"}

        spec = PRIMITIVE_SPECS[self.primitive]
        idle = self._idle_target()

        # 2. Released (progress <= 0.02 or primitive == "open") -> Reverse-Order Release -> IDLE
        if self.primitive == "open" or self.progress <= 0.02:
            was_clamped = (
                self.stage in ("FORCE_HOLD", "PROBE", "ENCLOSE", "RELEASE")
                and (pos_1000[0] > 70 or self._last_active_pos[0] > 70)
                and (max(pos_1000[2:]) > 180 or max(self._last_active_pos[2:]) > 180)
            )
            self._reset_grasp_state()
            if was_clamped:
                if self._release_start_t is None:
                    self._release_start_t = now_s
                if (now_s - self._release_start_t) < 0.12:
                    self.stage = "RELEASE"
                    rel_pos = list(self._last_active_pos)
                    rel_pos[0] = 0
                    rel_pos = _clamp_6dof(rel_pos)
                    rel_spd = [580, 320, 320, 320, 320, 320]
                    self.last_cmd_positions = rel_pos
                    self.last_cmd_currents = [0] * 6
                    return {
                        "mode": "position",
                        "stage": "RELEASE",
                        "positions": rel_pos,
                        "speeds": rel_spd,
                        "currents": {},
                        "pos_lock_channels": [0, 1, 2, 3, 4, 5],
                        "force_channels": [],
                    }
            self._release_start_t = None
            self.stage = "IDLE"
            self._last_active_pos = list(idle)
            self.last_cmd_positions = list(idle)
            self.last_cmd_currents = [0] * 6
            return {
                "mode": "position",
                "stage": "IDLE",
                "positions": list(idle),
                "speeds": [480] * 6,
                "currents": {},
                "pos_lock_channels": [0, 1, 2, 3, 4, 5],
                "force_channels": [],
            }

        self._release_start_t = None

        # 3. Light Press (0.02 < progress <= 0.25) -> PRE_SHAPE
        if self.progress <= 0.25:
            self._reset_grasp_state()
            self.stage = "PRE_SHAPE"
            if self.primitive == "cylinder_power" and self.idle_pose == "open":
                u = float(max(0.0, min(1.0, self.progress / 0.25)))
                c4 = int(round(320.0 * u))
                pre_pos = [0, 0, c4, c4, c4, c4]
            else:
                u = float(max(0.0, min(1.0, self.progress / 0.22)))
                preshape = spec["preshape_pos"]
                pre_pos = [
                    int(round(idle[ch] + (preshape[ch] - idle[ch]) * u))
                    for ch in range(6)
                ]
            pre_pos = _clamp_6dof(pre_pos)
            self._last_active_pos = list(pre_pos)
            self.last_cmd_positions = list(pre_pos)
            self.last_cmd_currents = [0] * 6
            return {
                "mode": "position",
                "stage": "PRE_SHAPE",
                "positions": pre_pos,
                "speeds": [440] * 6,
                "currents": {},
                "pos_lock_channels": [0, 1, 2, 3, 4, 5],
                "force_channels": [],
            }

        # 4. Active FORCE_HOLD (Hybrid Position-Locked + Current-Controlled + Tangential Slip Reflex)
        if self.stage == "FORCE_HOLD":
            if not self.use_force_hold or self.progress < 0.35:
                # Operator backed off or disabled force hold -> cleanly return to position ENCLOSE
                self.stage = "ENCLOSE"
                self._slip_boost.clear()
                self._empty_hold_since = None
                self.last_cmd_currents = [0] * 6
            else:
                force_chs: List[int] = list(spec["force_channels"])
                lock_chs: List[int] = list(spec["pos_lock_channels"])
                contact_th = float(spec["contact_thresh"])
                slip_th = float(spec["slip_var_thresh"])
                prog_scale = float(max(0.65, min(1.0, 0.65 + 0.35 * ((self.progress - 0.45) / 0.55))))

                # Tangential slip reflex (only on fingers currently in normal contact)
                any_slip_ch: List[int] = []
                for ch in force_chs:
                    s_idx = CH_TO_SENSOR.get(ch)
                    if s_idx is None:
                        continue
                    if net_normal[s_idx] >= contact_th * 0.70 and t_vars[s_idx] > slip_th:
                        last_t = self._last_slip_t.get(ch, -1e9)
                        if (now_s - last_t) >= 0.14:
                            self._last_slip_t[ch] = now_s
                            any_slip_ch.append(ch)

                if any_slip_ch:
                    self.slip_events += 1
                    for ch in any_slip_ch:
                        cur_b = self._hold_base_currents.get(ch, 0)
                        max_extra = max(0, self._hold_max_current - cur_b)
                        self._slip_boost[ch] = min(max_extra, self._slip_boost.get(ch, 0) + self._hold_slip_step)
                    # Symmetrically assist opposing clamping fingers slightly (+50% step) so object stays centered
                    half_step = max(15, self._hold_slip_step // 2)
                    for ch in force_chs:
                        if ch not in any_slip_ch:
                            cur_b = self._hold_base_currents.get(ch, 0)
                            max_extra = max(0, self._hold_max_current - cur_b)
                            self._slip_boost[ch] = min(max_extra, self._slip_boost.get(ch, 0) + half_step)

                # Empty-air / dropped-object watchdog inside FORCE_HOLD
                cmd_currents: Dict[int, int] = {}
                all_dropped_to_stop = True
                for ch in force_chs:
                    s_idx = CH_TO_SENSOR.get(ch)
                    nf = net_normal[s_idx] if s_idx is not None else 0.0
                    endstop = 488 if ch == 0 else 930
                    at_endstop = pos_1000[ch] >= endstop
                    if nf >= contact_th * 0.40 or not at_endstop:
                        all_dropped_to_stop = False

                    base_c = self._hold_base_currents.get(ch, 0)
                    boost_c = self._slip_boost.get(ch, 0)
                    c_val = int(round(base_c * self.force_scale * prog_scale)) + boost_c
                    c_val = max(0, min(self._hold_max_current, min(HARD_MAX_CURRENT, c_val)))
                    if nf < contact_th * 0.40 and at_endstop:
                        # Finger slipped into empty air -> throttle current down immediately
                        c_val = min(c_val, 110)
                    cmd_currents[ch] = c_val

                if all_dropped_to_stop and force_chs:
                    if self._empty_hold_since is None:
                        self._empty_hold_since = now_s
                    elif (now_s - self._empty_hold_since) >= 0.25:
                        # Object completely dropped -> fall back cleanly to position ENCLOSE
                        self.stage = "ENCLOSE"
                        self._slip_boost.clear()
                        self._empty_hold_since = None
                        self.last_cmd_currents = [0] * 6
                else:
                    self._empty_hold_since = None

                if self.stage == "FORCE_HOLD":
                    lock_pos = _clamp_6dof(list(spec["enclose_pos"]))
                    lock_spd = [350] * 6
                    cur_vec = [0] * 6
                    for ch, cv in cmd_currents.items():
                        cur_vec[ch] = cv
                    self._last_active_pos = list(pos_1000)
                    self.last_cmd_positions = lock_pos
                    self.last_cmd_currents = cur_vec
                    return {
                        "mode": "hybrid",
                        "stage": "FORCE_HOLD",
                        "positions": lock_pos,
                        "speeds": lock_spd,
                        "currents": cmd_currents,
                        "pos_lock_channels": lock_chs,
                        "force_channels": force_chs,
                    }

        # 5. P6 soft_adaptive Online Stiffness Probe (up to 10 ticks = 0.20s after initial contact)
        if self.stage == "PROBE":
            self._probe_ticks += 1
            force_chs = list(spec["force_channels"])
            probe_pos = list(spec["enclose_pos"])
            probe_spd = [95] * 6
            probe_spd[1] = 400
            for ch in force_chs:
                if ch in self._probe_start_pos:
                    cap = 490 if ch == 0 else 900
                    probe_pos[ch] = min(cap, int(round(self._probe_start_pos[ch] + 55.0)))
                else:
                    # Let any not-yet-contacted clamping finger continue gently approaching object
                    probe_pos[ch] = int(spec["enclose_pos"][ch])
                    probe_spd[ch] = 130
            probe_pos = _clamp_6dof(probe_pos)

            max_nf = max((net_normal[CH_TO_SENSOR[ch]] for ch in force_chs if ch in CH_TO_SENSOR), default=0.0)
            elapsed_probe = now_s - (self._probe_start_t or now_s)
            if self._probe_ticks >= 10 or elapsed_probe >= 0.20 or max_nf >= 48.0:
                slopes: List[float] = []
                for ch, p0 in self._probe_start_pos.items():
                    s_idx = CH_TO_SENSOR.get(ch)
                    if s_idx is None:
                        continue
                    dp = max(10.0, float(pos_1000[ch]) - p0)
                    df = max(0.0, net_normal[s_idx] - self._probe_start_force.get(ch, 0.0))
                    slopes.append(df / dp)
                avg_slope = sum(slopes) / len(slopes) if slopes else 0.5
                self.stiffness_slope = round(avg_slope, 3)
                if avg_slope < 0.35 and max_nf < 30.0:
                    self.stiffness_class = "soft"
                    self._enter_force_hold(spec, base_override=95, max_override=240, slip_override=35)
                elif avg_slope < 1.15 and max_nf < 50.0:
                    self.stiffness_class = "medium"
                    self._enter_force_hold(spec, base_override=270, max_override=420, slip_override=55)
                else:
                    self.stiffness_class = "hard"
                    self._enter_force_hold(spec, base_override=420, max_override=540, slip_override=65)
                # Immediately return the first FORCE_HOLD hybrid action on this tick!
                cmd_currents = {
                    ch: max(0, min(self._hold_max_current, int(round(self._hold_base_currents[ch] * self.force_scale))))
                    for ch in force_chs
                }
                cur_vec = [0] * 6
                for ch, cv in cmd_currents.items():
                    cur_vec[ch] = cv
                self.last_cmd_positions = _clamp_6dof(list(spec["enclose_pos"]))
                self.last_cmd_currents = cur_vec
                return {
                    "mode": "hybrid",
                    "stage": "FORCE_HOLD",
                    "positions": self.last_cmd_positions,
                    "speeds": [350] * 6,
                    "currents": cmd_currents,
                    "pos_lock_channels": list(spec["pos_lock_channels"]),
                    "force_channels": force_chs,
                }

            self._last_active_pos = list(probe_pos)
            self.last_cmd_positions = list(probe_pos)
            self.last_cmd_currents = [0] * 6
            return {
                "mode": "position",
                "stage": "PROBE",
                "positions": probe_pos,
                "speeds": probe_spd,
                "currents": {},
                "pos_lock_channels": [0, 1, 2, 3, 4, 5],
                "force_channels": [],
            }

        # 6. GUARDED ENCLOSE (Time-Staged Position Control + Proximity Deceleration + Tactile Contact Gate)
        self.stage = "ENCLOSE"
        if self._enclose_start_t is None:
            self._enclose_start_t = now_s
        el = now_s - self._enclose_start_t
        pos_tgt, spd_tgt = self._compute_enclose_targets(spec, self.progress, el, idle)

        # 6a. Proximity pre-contact deceleration
        for s_idx, ch in SENSOR_TO_CH.items():
            if net_prox[s_idx] > PROX_SLOW_DELTA:
                spd_tgt[ch] = max(80, int(round(spd_tgt[ch] * 0.55)))

        # 6b. Per-finger early tactile soft-lock during ENCLOSE (prevents first-touching finger pushing object!)
        force_chs = list(spec["force_channels"])
        contact_th = float(spec["contact_thresh"])
        overdrive = int(spec.get("enclose_overdrive", 35))
        contacted_chs: List[int] = []
        stalled_chs: List[int] = []
        max_force_nf = 0.0
        for ch in force_chs:
            s_idx = CH_TO_SENSOR.get(ch)
            nf = net_normal[s_idx] if s_idx is not None else 0.0
            max_force_nf = max(max_force_nf, nf)
            if nf >= contact_th:
                contacted_chs.append(ch)
                cap = 500 if ch == 0 else 1000
                lock_val = min(cap, int(pos_1000[ch]) + overdrive)
                prev_lock = self._enclose_lock_pos.get(ch, 1000)
                self._enclose_lock_pos[ch] = min(prev_lock, lock_val)
                pos_tgt[ch] = min(pos_tgt[ch], self._enclose_lock_pos[ch])
            endstop_guard = 470 if ch == 0 else 860
            if ch < len(motor_states) and _motor_state_name(motor_states[ch]) == "Stall" and pos_1000[ch] < endstop_guard:
                stalled_chs.append(ch)

        # 6c. Transition ENCLOSE -> PROBE (P6) or FORCE_HOLD ONLY when real physical object is confirmed!
        min_hold_delay = float(
            spec.get("min_hold_delay_pregrasp_s", spec["min_hold_delay_s"])
            if self.idle_pose == "pregrasp"
            else spec["min_hold_delay_s"]
        )
        min_contacts = int(spec["min_contact_fingers"])
        has_real_object = (
            len(contacted_chs) >= min_contacts
            or (len(contacted_chs) >= 1 and max_force_nf >= contact_th * 2.2)
            or (len(stalled_chs) >= max(2, min_contacts))
        )

        if self.use_force_hold and force_chs and self.progress >= 0.45 and el >= min_hold_delay and has_real_object:
            if spec.get("adaptive_stiffness"):
                self.stage = "PROBE"
                self._probe_start_t = now_s
                self._probe_ticks = 0
                self._probe_start_pos = {}
                self._probe_start_force = {}
                seed_chs = contacted_chs if contacted_chs else stalled_chs
                for ch in seed_chs:
                    s_idx = CH_TO_SENSOR.get(ch)
                    self._probe_start_pos[ch] = float(pos_1000[ch])
                    self._probe_start_force[ch] = float(net_normal[s_idx]) if s_idx is not None else 0.0
                self._last_active_pos = list(pos_tgt)
                self.last_cmd_positions = list(pos_tgt)
                self.last_cmd_currents = [0] * 6
                return {
                    "mode": "position",
                    "stage": "PROBE",
                    "positions": pos_tgt,
                    "speeds": [95 if ch in force_chs else 350 for ch in range(6)],
                    "currents": {},
                    "pos_lock_channels": [0, 1, 2, 3, 4, 5],
                    "force_channels": [],
                }
            else:
                self._enter_force_hold(spec)
                prog_scale = float(max(0.65, min(1.0, 0.65 + 0.35 * ((self.progress - 0.45) / 0.55))))
                cmd_currents = {
                    ch: max(
                        0,
                        min(
                            self._hold_max_current,
                            int(round(self._hold_base_currents[ch] * self.force_scale * prog_scale)),
                        ),
                    )
                    for ch in force_chs
                }
                cur_vec = [0] * 6
                for ch, cv in cmd_currents.items():
                    cur_vec[ch] = cv
                lock_pos = _clamp_6dof(list(spec["enclose_pos"]))
                self._last_active_pos = list(pos_1000)
                self.last_cmd_positions = lock_pos
                self.last_cmd_currents = cur_vec
                return {
                    "mode": "hybrid",
                    "stage": "FORCE_HOLD",
                    "positions": lock_pos,
                    "speeds": [350] * 6,
                    "currents": cmd_currents,
                    "pos_lock_channels": list(spec["pos_lock_channels"]),
                    "force_channels": force_chs,
                }

        pos_tgt = _clamp_6dof(pos_tgt)
        self._last_active_pos = list(pos_tgt)
        self.last_cmd_positions = list(pos_tgt)
        self.last_cmd_currents = [0] * 6
        return {
            "mode": "position",
            "stage": "ENCLOSE",
            "positions": pos_tgt,
            "speeds": _clamp_speeds(spd_tgt),
            "currents": {},
            "pos_lock_channels": [0, 1, 2, 3, 4, 5],
            "force_channels": [],
        }

    def status_dict(self) -> Dict[str, Any]:
        return {
            "armed": self.armed,
            "primitive": self.primitive,
            "stage": self.stage,
            "progress": round(self.progress, 3),
            "use_force_hold": self.use_force_hold,
            "idle_pose": self.idle_pose,
            "force_scale": round(self.force_scale, 2),
            "stiffness_class": self.stiffness_class,
            "stiffness_slope": self.stiffness_slope,
            "slip_events": self.slip_events,
            "net_normal": [round(x, 1) for x in self.last_net_normal],
            "tangential_var": [round(x, 1) for x in self.last_tangential_var],
            "cmd_currents": list(self.last_cmd_currents),
            "cmd_positions": list(self.last_cmd_positions),
        }


class Revo2HardwareWorker:
    """Dedicated asyncio thread managing dual CH343 RS-485 Modbus clients + 50 Hz tactile closed-loop engine.

    Startup is strictly READ-ONLY (ZERO motor motion): passively captures unloaded tactile zero-drift baseline
    and leaves both primitive state machines DISARMED until explicitly commanded via `/hand/primitive`.
    """

    def __init__(self) -> None:
        from common_imports import libstark, modbus_open

        self._libstark = libstark
        self._modbus_open = modbus_open
        self._finger_ids = [
            libstark.FingerId.Thumb,
            libstark.FingerId.ThumbAux,
            libstark.FingerId.Index,
            libstark.FingerId.Middle,
            libstark.FingerId.Ring,
            libstark.FingerId.Pinky,
        ]
        self._loop = asyncio.new_event_loop()
        self._ready = threading.Event()
        self._init_error: Optional[str] = None
        self._cl = None
        self._cr = None
        self.left_port: str = ""
        self.right_port: str = ""
        self.left_desc: str = ""
        self.right_desc: str = ""
        self.left_touch_mask: int = 0
        self.right_touch_mask: int = 0
        self._async_lock: Optional[asyncio.Lock] = None
        self._wake_event: Optional[asyncio.Event] = None
        self._state_lock = threading.Lock()
        self._latest_state: Optional[Dict[str, Any]] = None
        self._latest_state_mono: float = 0.0
        self._calibrating: bool = False
        self._loop_hz: float = 0.0

        self._sm: Dict[str, HandPrimitiveStateMachine] = {
            "left": HandPrimitiveStateMachine("left"),
            "right": HandPrimitiveStateMachine("right"),
        }
        self._last_applied: Dict[str, Dict[str, Any]] = {"left": {}, "right": {}}

        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()
        self._ready.wait(timeout=15.0)
        if self._init_error:
            raise RuntimeError(f"Revo2 init failed: {self._init_error}")

    def _run_loop(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._async_lock = asyncio.Lock()
        self._wake_event = asyncio.Event()
        try:
            self._loop.run_until_complete(self._init_clients())
        except Exception as exc:
            self._init_error = str(exc)
        finally:
            self._ready.set()
        if not self._init_error:
            self._loop.create_task(self._tactile_loop())
            self._loop.run_forever()

    async def _init_clients(self) -> None:
        ports = discover_brainco_rs485_ports()
        if len(ports) < 2:
            raise RuntimeError(
                f"Expected >=2 BrainCo RS-485 ports ({BRAINCO_USB_VID}:{BRAINCO_USB_PID}), found: {ports}"
            )
        print(f"[Onboard Revo2] Filtered BrainCo 1a86:55ec RS-485 ports: {ports}", flush=True)

        for port in ports:
            protocol, det_port, baudrate, slave_id = await self._libstark.auto_detect_modbus_revo2(port, True)
            if protocol != self._libstark.StarkProtocolType.Modbus:
                continue
            client = await self._modbus_open(det_port, baudrate)
            await client.set_hardware_type(slave_id, self._libstark.StarkHardwareType.Revo2Basic)
            info = await client.get_device_info(slave_id)

            # Ensure Normalized [0..1000] / [-1000..1000] unit mode (no motor motion)
            try:
                umode = await client.get_finger_unit_mode(slave_id)
                if umode != self._libstark.FingerUnitMode.Normalized:
                    await client.set_finger_unit_mode(slave_id, self._libstark.FingerUnitMode.Normalized)
            except Exception:
                pass

            touch_mask = 0
            if info.uses_revo2_touch_api():
                touch_mask = int(await client.get_touch_sensor_enabled(slave_id)) & 0x1F
                if touch_mask != 0x1F:
                    await client.touch_sensor_setup(slave_id, 0x1F)
                    await asyncio.sleep(1.0)
                    touch_mask = int(await client.get_touch_sensor_enabled(slave_id)) & 0x1F

            if int(slave_id) == LEFT_SLAVE_ID:
                self._cl = client
                self.left_port = det_port
                self.left_desc = str(info.description)
                self.left_touch_mask = touch_mask
            elif int(slave_id) == RIGHT_SLAVE_ID:
                self._cr = client
                self.right_port = det_port
                self.right_desc = str(info.description)
                self.right_touch_mask = touch_mask
            else:
                print(f"[Onboard Revo2] Ignoring unexpected slave_id=0x{int(slave_id):02X} on {det_port}", flush=True)

        if self._cl is None or self._cr is None:
            raise RuntimeError(
                f"Incomplete hand binding: left(0x7E)={self.left_port or 'MISSING'}, "
                f"right(0x7F)={self.right_port or 'MISSING'}"
            )

        # Read-only startup baseline capture (ZERO motor motion! Only captures if fingers are already open)
        await self._capture_software_baselines(require_open=True)
        await self._poll_once_unlocked()

        print(
            f"[Onboard Revo2] Ready (READ-ONLY INIT, ZERO MOTOR MOTION, 50Hz tactile engine standby): "
            f"Left 0x7E@{self.left_port} (touch=0b{self.left_touch_mask:05b}, base={[round(x, 1) for x in self._sm['left'].soft_baseline]}), "
            f"Right 0x7F@{self.right_port} (touch=0b{self.right_touch_mask:05b}, base={[round(x, 1) for x in self._sm['right'].soft_baseline]})",
            flush=True,
        )

    async def _capture_software_baselines(self, require_open: bool = False, samples: int = 5) -> None:
        """Passively sample 5 frames to estimate resting tactile normal/proximity zero-drift baseline."""
        l_norms: List[List[float]] = []
        r_norms: List[List[float]] = []
        l_proxs: List[List[float]] = []
        r_proxs: List[List[float]] = []
        l_open_ok = True
        r_open_ok = True
        for idx in range(max(1, samples)):
            ml, mr, tl, tr = await asyncio.gather(
                self._cl.get_motor_status(LEFT_SLAVE_ID),
                self._cr.get_motor_status(RIGHT_SLAVE_ID),
                self._cl.get_touch_sensor_status(LEFT_SLAVE_ID),
                self._cr.get_touch_sensor_status(RIGHT_SLAVE_ID),
            )
            if require_open:
                if max(int(x) for x in ml.positions[2:]) >= 100:
                    l_open_ok = False
                if max(int(x) for x in mr.positions[2:]) >= 100:
                    r_open_ok = False
            l_norms.append([float(x.normal_force1) for x in tl])
            r_norms.append([float(x.normal_force1) for x in tr])
            l_proxs.append([float(x.self_proximity1) for x in tl])
            r_proxs.append([float(x.self_proximity1) for x in tr])
            if idx + 1 < samples:
                await asyncio.sleep(0.03)
        if l_open_ok and l_norms:
            self._sm["left"].set_baselines(
                np.median(np.asarray(l_norms), axis=0).tolist(),
                np.median(np.asarray(l_proxs), axis=0).tolist(),
            )
        if r_open_ok and r_norms:
            self._sm["right"].set_baselines(
                np.median(np.asarray(r_norms), axis=0).tolist(),
                np.median(np.asarray(r_proxs), axis=0).tolist(),
            )

    def _build_state_dict(self, ml: Any, mr: Any, tl: Any, tr: Any) -> Dict[str, Any]:
        l_raw = [int(x.normal_force1) for x in tl]
        r_raw = [int(x.normal_force1) for x in tr]
        l_net = [round(max(0.0, l_raw[i] - self._sm["left"].soft_baseline[i]), 1) for i in range(min(5, len(l_raw)))]
        r_net = [round(max(0.0, r_raw[i] - self._sm["right"].soft_baseline[i]), 1) for i in range(min(5, len(r_raw)))]
        return {
            "mode": "real",
            "touch_unit": "raw",
            "left_port": self.left_port,
            "right_port": self.right_port,
            "left_touch_enabled": f"0b{self.left_touch_mask:05b}",
            "right_touch_enabled": f"0b{self.right_touch_mask:05b}",
            "left_pos_1000": [int(x) for x in ml.positions],
            "right_pos_1000": [int(x) for x in mr.positions],
            "left_currents": [int(x) for x in ml.currents],
            "right_currents": [int(x) for x in mr.currents],
            "left_states": [_motor_state_name(x) for x in ml.states],
            "right_states": [_motor_state_name(x) for x in mr.states],
            "left_touch": l_raw,
            "right_touch": r_raw,
            "left_touch_net": l_net,
            "right_touch_net": r_net,
            "left_tangential": [int(x.tangential_force1) for x in tl],
            "right_tangential": [int(x.tangential_force1) for x in tr],
            "left_proximity": [int(x.self_proximity1) for x in tl],
            "right_proximity": [int(x.self_proximity1) for x in tr],
            "left_baseline": [round(x, 1) for x in self._sm["left"].soft_baseline],
            "right_baseline": [round(x, 1) for x in self._sm["right"].soft_baseline],
            "tactile_loop_hz": round(self._loop_hz, 1),
            "primitive_status": {
                "left": self._sm["left"].status_dict(),
                "right": self._sm["right"].status_dict(),
            },
        }

    async def _poll_once_unlocked(self) -> Tuple[Any, Any, Any, Any, Dict[str, Any]]:
        ml, mr, tl, tr = await asyncio.gather(
            self._cl.get_motor_status(LEFT_SLAVE_ID),
            self._cr.get_motor_status(RIGHT_SLAVE_ID),
            self._cl.get_touch_sensor_status(LEFT_SLAVE_ID),
            self._cr.get_touch_sensor_status(RIGHT_SLAVE_ID),
        )
        st = self._build_state_dict(ml, mr, tl, tr)
        with self._state_lock:
            self._latest_state = st
            self._latest_state_mono = time.monotonic()
        return ml, mr, tl, tr, st

    async def _apply_one_side(self, side: str, action: Dict[str, Any], now_s: float) -> None:
        mode = action.get("mode", "none")
        if mode == "none":
            return
        client = self._cl if side == "left" else self._cr
        sid = LEFT_SLAVE_ID if side == "left" else RIGHT_SLAVE_ID
        prev = self._last_applied[side]
        stage = action["stage"]
        prev_mode = prev.get("mode")
        prev_stage = prev.get("stage")
        prev_ts = float(prev.get("ts", 0.0))

        if mode == "position":
            pos = self._sanitize_6dof(action["positions"])
            spd = _clamp_speeds(action["speeds"])
            prev_pos = prev.get("positions")
            pos_delta = 9999 if prev_pos is None else max(abs(pos[i] - prev_pos[i]) for i in range(6))
            snap_zero = (pos == [0, 0, 0, 0, 0, 0] and prev_pos != pos)
            keepalive = (stage in ("ENCLOSE", "PROBE", "RELEASE") and (now_s - prev_ts) >= 0.35)
            if prev_mode != "position" or prev_stage != stage or pos_delta >= 8 or snap_zero or keepalive:
                await client.set_finger_positions_and_speeds(sid, pos, spd)
                self._last_applied[side] = {
                    "mode": "position",
                    "stage": stage,
                    "positions": pos,
                    "currents": {},
                    "ts": now_s,
                }
        elif mode == "hybrid":
            pos = self._sanitize_6dof(action["positions"])
            spd = _clamp_speeds(action["speeds"])
            currents: Dict[int, int] = action.get("currents", {})
            lock_chs: List[int] = action.get("pos_lock_channels", [])
            prev_pos = prev.get("positions")
            prev_cur: Dict[int, int] = prev.get("currents", {})
            entered_hybrid = (prev_mode != "hybrid" or prev_stage != stage)
            keepalive = (now_s - prev_ts) >= 0.35

            wrote = False
            # 1) Keep passive/opposition channels (e.g. ThumbAux) rigidly position-locked
            for ch in lock_chs:
                if entered_hybrid or prev_pos is None or abs(pos[ch] - prev_pos[ch]) >= 8:
                    await client.set_finger_position_with_speed(sid, self._finger_ids[ch], pos[ch], spd[ch])
                    wrote = True
            # 2) Drive clamping channels with compliant per-finger current hold (+ slip reflex boost)
            for ch, c_val in currents.items():
                c_safe = int(max(-HARD_MAX_CURRENT, min(HARD_MAX_CURRENT, int(c_val))))
                if entered_hybrid or abs(c_safe - int(prev_cur.get(ch, -9999))) >= 10 or keepalive:
                    await client.set_finger_current(sid, self._finger_ids[ch], c_safe)
                    wrote = True
            if wrote:
                self._last_applied[side] = {
                    "mode": "hybrid",
                    "stage": stage,
                    "positions": pos,
                    "currents": {ch: int(max(-HARD_MAX_CURRENT, min(HARD_MAX_CURRENT, int(v)))) for ch, v in currents.items()},
                    "ts": now_s,
                }

    async def _tactile_loop(self) -> None:
        """Adaptive 50 Hz (active) / 10 Hz (idle) local RS-485 tactile closed-loop worker."""
        assert self._async_lock is not None
        tick_ema = 0.1
        last_t = time.monotonic()
        while True:
            t0 = time.monotonic()
            dt_obs = max(1e-3, t0 - last_t)
            last_t = t0
            tick_ema = 0.85 * tick_ema + 0.15 * dt_obs
            self._loop_hz = 1.0 / max(tick_ema, 1e-3)

            is_active = any(
                sm.armed and (sm.progress > 0.02 or sm.stage not in ("DISARMED", "IDLE"))
                for sm in self._sm.values()
            )
            target_dt = 0.02 if is_active else 0.10

            if not self._calibrating:
                try:
                    async with self._async_lock:
                        if not self._calibrating:
                            ml, mr, tl, tr, _ = await self._poll_once_unlocked()
                            now_s = time.monotonic()
                            act_l = self._sm["left"].step(
                                now_s=now_s,
                                pos_1000=[int(x) for x in ml.positions],
                                normal_raw=[float(x.normal_force1) for x in tl],
                                tangential_raw=[float(x.tangential_force1) for x in tl],
                                prox_raw=[float(x.self_proximity1) for x in tl],
                                motor_states=list(ml.states),
                                motor_currents=[int(x) for x in ml.currents],
                            )
                            act_r = self._sm["right"].step(
                                now_s=now_s,
                                pos_1000=[int(x) for x in mr.positions],
                                normal_raw=[float(x.normal_force1) for x in tr],
                                tangential_raw=[float(x.tangential_force1) for x in tr],
                                prox_raw=[float(x.self_proximity1) for x in tr],
                                motor_states=list(mr.states),
                                motor_currents=[int(x) for x in mr.currents],
                            )
                            # Refresh cached state with latest state-machine telemetry
                            st = self._build_state_dict(ml, mr, tl, tr)
                            with self._state_lock:
                                self._latest_state = st
                                self._latest_state_mono = now_s
                            # Apply left & right commands in parallel over independent RS-485 ports
                            if act_l["mode"] != "none" or act_r["mode"] != "none":
                                await asyncio.gather(
                                    self._apply_one_side("left", act_l, now_s),
                                    self._apply_one_side("right", act_r, now_s),
                                )
                except Exception as exc:
                    print(f"[Onboard Revo2] 50Hz tactile loop warning: {exc}", flush=True)
                    await asyncio.sleep(0.1)

            elapsed = time.monotonic() - t0
            sleep_s = max(0.002, target_dt - elapsed)
            if self._wake_event is not None:
                self._wake_event.clear()
                try:
                    await asyncio.wait_for(self._wake_event.wait(), timeout=sleep_s)
                except asyncio.TimeoutError:
                    pass
            else:
                await asyncio.sleep(sleep_s)

    async def _async_get_state(self) -> Dict[str, Any]:
        with self._state_lock:
            if self._latest_state is not None and (time.monotonic() - self._latest_state_mono) < 0.25:
                return dict(self._latest_state)
        assert self._async_lock is not None
        async with self._async_lock:
            _, _, _, _, st = await self._poll_once_unlocked()
            return st

    @staticmethod
    def _sanitize_6dof(vals: list) -> List[int]:
        if len(vals) != 6:
            raise ValueError(f"Expected 6 finger values, got {len(vals)}")
        clamped = [int(np.clip(int(v), 0, 1000)) for v in vals]
        # Official BrainCo hardware rule: Revo2 Thumb has 2 linked joints; clamp channel 0 <= 500
        clamped[0] = min(clamped[0], 500)
        return clamped

    async def _async_command(
        self, left_1000: Optional[list], right_1000: Optional[list], speed: int
    ) -> Dict[str, Any]:
        assert self._async_lock is not None
        spd = [int(np.clip(speed, 50, 1000))] * 6
        async with self._async_lock:
            tasks = []
            if left_1000 is not None:
                self._sm["left"].disarm()
                self._last_applied["left"] = {}
                tasks.append(
                    self._cl.set_finger_positions_and_speeds(
                        LEFT_SLAVE_ID, self._sanitize_6dof(left_1000), spd
                    )
                )
            if right_1000 is not None:
                self._sm["right"].disarm()
                self._last_applied["right"] = {}
                tasks.append(
                    self._cr.set_finger_positions_and_speeds(
                        RIGHT_SLAVE_ID, self._sanitize_6dof(right_1000), spd
                    )
                )
            if tasks:
                await asyncio.gather(*tasks)
            _, _, _, _, st = await self._poll_once_unlocked()
            return st

    async def _async_set_primitive(
        self,
        side: str,
        primitive: str,
        progress: float,
        use_force_hold: bool = True,
        idle_pose: str = "open",
        force_scale: float = 1.0,
    ) -> Dict[str, Any]:
        canon = resolve_primitive_name(primitive)
        sides = ["left", "right"] if side == "both" else [side]
        for s in sides:
            if s not in ("left", "right"):
                raise ValueError(f"Invalid side '{side}', expected left|right|both")
            self._sm[s].set_command(
                primitive=canon,
                progress=progress,
                use_force_hold=use_force_hold,
                idle_pose=idle_pose,
                force_scale=force_scale,
            )
        if self._wake_event is not None:
            self._wake_event.set()
        st = await self._async_get_state()
        return {
            "ok": True,
            "side": side,
            "primitive": canon,
            "progress": round(float(max(0.0, min(1.0, progress))), 3),
            "use_force_hold": bool(use_force_hold),
            "primitive_status": st["primitive_status"],
            "left_touch_net": st["left_touch_net"],
            "right_touch_net": st["right_touch_net"],
            "left_pos_1000": st["left_pos_1000"],
            "right_pos_1000": st["right_pos_1000"],
            "left_currents": st["left_currents"],
            "right_currents": st["right_currents"],
        }

    async def _async_calibrate_touch(self, side: str = "both", open_first: bool = True) -> Dict[str, Any]:
        assert self._async_lock is not None
        if side not in ("left", "right", "both"):
            raise ValueError(f"Invalid side '{side}', expected left|right|both")
        self._calibrating = True
        try:
            async with self._async_lock:
                # Snapshot raw readings BEFORE calibration
                _, _, tl0, tr0, _ = await self._poll_once_unlocked()
                before = {
                    "left_touch_raw": [int(x.normal_force1) for x in tl0],
                    "right_touch_raw": [int(x.normal_force1) for x in tr0],
                    "left_proximity": [int(x.self_proximity1) for x in tl0],
                    "right_proximity": [int(x.self_proximity1) for x in tr0],
                }

                # Disarm any active grasp so fingers remain 100% unloaded during calibration
                sides = ["left", "right"] if side == "both" else [side]
                for s in sides:
                    self._sm[s].disarm()
                    self._last_applied[s] = {}

                if open_first:
                    open_tasks = []
                    if "left" in sides:
                        open_tasks.append(
                            self._cl.set_finger_positions_and_speeds(LEFT_SLAVE_ID, [0] * 6, [350] * 6)
                        )
                    if "right" in sides:
                        open_tasks.append(
                            self._cr.set_finger_positions_and_speeds(RIGHT_SLAVE_ID, [0] * 6, [350] * 6)
                        )
                    if open_tasks:
                        await asyncio.gather(*open_tasks)
                    await asyncio.sleep(0.70)

                # Step 1: Official BrainCo touch_sensor_reset (channel param adjustment, clears bit0/bit1)
                reset_tasks = []
                if "left" in sides:
                    reset_tasks.append(self._cl.touch_sensor_reset(LEFT_SLAVE_ID, 0x1F))
                if "right" in sides:
                    reset_tasks.append(self._cr.touch_sensor_reset(RIGHT_SLAVE_ID, 0x1F))
                await asyncio.gather(*reset_tasks)
                await asyncio.sleep(0.65)

                # Step 2: Official BrainCo touch_sensor_calibrate (hardware zero-drift baseline reset)
                cal_tasks = []
                if "left" in sides:
                    cal_tasks.append(self._cl.touch_sensor_calibrate(LEFT_SLAVE_ID, 0x1F))
                if "right" in sides:
                    cal_tasks.append(self._cr.touch_sensor_calibrate(RIGHT_SLAVE_ID, 0x1F))
                await asyncio.gather(*cal_tasks)
                await asyncio.sleep(1.10)

                # Step 3: Re-capture fresh 5-frame software baseline after hardware zeroing
                await self._capture_software_baselines(require_open=False, samples=5)
                _, _, tl1, tr1, st1 = await self._poll_once_unlocked()
                after = {
                    "left_touch_raw": [int(x.normal_force1) for x in tl1],
                    "right_touch_raw": [int(x.normal_force1) for x in tr1],
                    "left_touch_net": st1["left_touch_net"],
                    "right_touch_net": st1["right_touch_net"],
                    "left_proximity": [int(x.self_proximity1) for x in tl1],
                    "right_proximity": [int(x.self_proximity1) for x in tr1],
                    "left_baseline": st1["left_baseline"],
                    "right_baseline": st1["right_baseline"],
                }
                print(
                    f"[Onboard Revo2] ✅ Hardware tactile zero-drift calibration complete (side={side}): "
                    f"L raw {before['left_touch_raw']} -> {after['left_touch_raw']}, "
                    f"R raw {before['right_touch_raw']} -> {after['right_touch_raw']}",
                    flush=True,
                )
                return {
                    "ok": True,
                    "side": side,
                    "open_first": bool(open_first),
                    "before": before,
                    "after": after,
                }
        finally:
            self._calibrating = False

    def get_state(self) -> Dict[str, Any]:
        fut = asyncio.run_coroutine_threadsafe(self._async_get_state(), self._loop)
        return fut.result(timeout=3.0)

    def command(
        self, left_1000: Optional[list], right_1000: Optional[list], speed: int = 350
    ) -> Dict[str, Any]:
        fut = asyncio.run_coroutine_threadsafe(
            self._async_command(left_1000, right_1000, speed), self._loop
        )
        return fut.result(timeout=3.5)

    def set_primitive(
        self,
        side: str = "both",
        primitive: str = "open",
        progress: float = 0.0,
        use_force_hold: bool = True,
        idle_pose: str = "open",
        force_scale: float = 1.0,
    ) -> Dict[str, Any]:
        fut = asyncio.run_coroutine_threadsafe(
            self._async_set_primitive(
                side=side,
                primitive=primitive,
                progress=progress,
                use_force_hold=use_force_hold,
                idle_pose=idle_pose,
                force_scale=force_scale,
            ),
            self._loop,
        )
        return fut.result(timeout=3.0)

    def calibrate_touch(self, side: str = "both", open_first: bool = True) -> Dict[str, Any]:
        fut = asyncio.run_coroutine_threadsafe(
            self._async_calibrate_touch(side=side, open_first=open_first), self._loop
        )
        return fut.result(timeout=8.0)

    @staticmethod
    def list_primitives() -> Dict[str, Any]:
        return {
            "ok": True,
            "primitives": {
                k: {
                    "code": v["code"],
                    "label": v["label"],
                    "description": v["description"],
                    "preshape_pos": v["preshape_pos"],
                    "enclose_pos": v["enclose_pos"],
                    "force_channels": v["force_channels"],
                    "pos_lock_channels": v["pos_lock_channels"],
                    "base_hold_current": v["base_hold_current"],
                    "max_hold_current": v["max_hold_current"],
                    "adaptive_stiffness": v["adaptive_stiffness"],
                }
                for k, v in PRIMITIVE_SPECS.items()
            },
            "aliases": PRIMITIVE_ALIASES,
        }


class OnboardCameraHub:
    """Continuously captures dual wrist UVC MJPG streams + Head D435i RGB (& optional Z16 depth)."""

    def __init__(
        self,
        net_iface: str = "eth0",
        head_rgb_only: bool = False,
        enable_depth: bool = True,
        auto_release_videohub: bool = True,
        head_width: int = 848,
        head_height: int = 480,
    ) -> None:
        self._lock = threading.Lock()
        self._head_cond = threading.Condition(self._lock)
        self._left_cond = threading.Condition(self._lock)
        self._right_cond = threading.Condition(self._lock)
        self._running = True
        self._head_rgb_only = bool(head_rgb_only)
        self._enable_depth = bool(enable_depth) and not self._head_rgb_only
        self._auto_release_videohub = bool(auto_release_videohub)
        self._head_req_w = int(head_width)
        self._head_req_h = int(head_height)
        self._left_bgr: Optional[np.ndarray] = None
        self._right_bgr: Optional[np.ndarray] = None
        self._head_bgr: Optional[np.ndarray] = None
        self._head_seq: int = 0
        self._left_seq: int = 0
        self._right_seq: int = 0
        self._head_depth_mm: Optional[np.ndarray] = None
        self._ts: Dict[str, float] = {
            "left_wrist": 0.0,
            "right_wrist": 0.0,
            "head_rgb": 0.0,
            "head_depth": 0.0,
        }
        self._head_stream_tag: str = ""
        self._wrist_tags: Dict[str, str] = {"left_wrist": "", "right_wrist": ""}

        threading.Thread(target=self._head_rgb_loop, args=(net_iface,), daemon=True).start()
        if not self._head_rgb_only:
            threading.Thread(
                target=self._uvc_loop, args=((LEFT_WRIST_UDEV, LEFT_WRIST_UVC), "left_wrist"), daemon=True
            ).start()
            threading.Thread(
                target=self._uvc_loop, args=((RIGHT_WRIST_UDEV, RIGHT_WRIST_UVC), "right_wrist"), daemon=True
            ).start()
            if self._enable_depth:
                threading.Thread(target=self._head_depth_loop, daemon=True).start()

    def _update_head_frame(self, frame: np.ndarray) -> None:
        with self._head_cond:
            self._head_bgr = frame
            self._head_seq += 1
            self._ts["head_rgb"] = time.time()
            self._head_cond.notify_all()

    def _update_wrist_frame(self, key: str, frame: np.ndarray) -> None:
        cond = self._left_cond if key == "left_wrist" else self._right_cond
        with cond:
            if key == "left_wrist":
                self._left_bgr = frame
                self._left_seq += 1
            else:
                self._right_bgr = frame
                self._right_seq += 1
            self._ts[key] = time.time()
            cond.notify_all()

    def get_camera_jpeg(
        self,
        cam_key: str,
        quality: int = 78,
        after_seq: int = -1,
        timeout: float = 1.0,
        resize_wh: Optional[tuple[int, int]] = None,
    ) -> tuple[int, Optional[bytes]]:
        """Wait for a frame newer than `after_seq` on `head_rgb|left_wrist|right_wrist` and encode JPEG."""
        if cam_key == "head_rgb":
            cond = self._head_cond
        elif cam_key == "left_wrist":
            cond = self._left_cond
        else:
            cond = self._right_cond

        with cond:
            def _cur_seq() -> int:
                if cam_key == "head_rgb":
                    return self._head_seq
                return self._left_seq if cam_key == "left_wrist" else self._right_seq

            if after_seq >= 0 and _cur_seq() == after_seq:
                cond.wait(timeout=timeout)
            seq = _cur_seq()
            src = (
                self._head_bgr
                if cam_key == "head_rgb"
                else (self._left_bgr if cam_key == "left_wrist" else self._right_bgr)
            )
            if src is None:
                return seq, None
            frame = src.copy()

        if resize_wh is not None and (frame.shape[1] != resize_wh[0] or frame.shape[0] != resize_wh[1]):
            frame = cv2.resize(frame, resize_wh, interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(np.clip(quality, 30, 95))])
        return seq, (buf.tobytes() if ok else None)

    def get_head_jpeg(
        self, quality: int = 80, after_seq: int = -1, timeout: float = 1.0
    ) -> tuple[int, Optional[bytes]]:
        return self.get_camera_jpeg("head_rgb", quality=quality, after_seq=after_seq, timeout=timeout)

    @staticmethod
    def _kick_uvc_auto_exposure(real_dev: str, key: str, reason: str = "init") -> None:
        """Ensure Sonix/Abham (1c45:6200) UVC camera is in TRUE Auto Mode (menu=0; fallback 3).

        Note: Abham 1c45:6200 uses V4L2_CID_EXPOSURE_AUTO menu:
          0 = Auto Mode (default), 1 = Manual Mode, 2 = Shutter Priority Mode (3 is EINVAL!).
        Toggling 2 -> 0 wakes stuck auto-exposure WITHOUT ever stranding the camera in Manual Mode (1).
        """
        VIDIOC_S_CTRL = 0xC008561C
        V4L2_CID_EXPOSURE_AUTO = 0x009A0901          # Abham: 0=Auto, 1=Manual, 2=ShutterPriority; standard UVC: 3=AperturePriority
        V4L2_CID_EXPOSURE_AUTO_PRIORITY = 0x009A0903 # 1=allow dynamic framerate in low light
        V4L2_CID_BRIGHTNESS = 0x00980900
        V4L2_CID_GAIN = 0x00980913
        applied = 0
        try:
            fd = os.open(real_dev, os.O_RDWR | os.O_NONBLOCK)
            try:
                # Reset brightness/gain to clean defaults & wake auto-exposure via ShutterPriority(2) -> Auto(0)
                for cid, val in [
                    (V4L2_CID_BRIGHTNESS, 0),
                    (V4L2_CID_GAIN, 0),
                    (V4L2_CID_EXPOSURE_AUTO_PRIORITY, 1),
                    (V4L2_CID_EXPOSURE_AUTO, 2),
                ]:
                    try:
                        fcntl.ioctl(fd, VIDIOC_S_CTRL, bytearray(struct.pack("=Ii", cid, val)))
                        applied += 1
                    except OSError:
                        pass
                # Prefer Auto Mode (0 for Abham 1c45:6200), fallback to Aperture Priority Auto (3) on standard UVC
                for auto_val in (0, 3):
                    try:
                        fcntl.ioctl(fd, VIDIOC_S_CTRL, bytearray(struct.pack("=Ii", V4L2_CID_EXPOSURE_AUTO, auto_val)))
                        applied += 1
                        break
                    except OSError:
                        pass
            finally:
                os.close(fd)
        except OSError as exc:
            print(f"[Onboard Camera] {key} ({real_dev}) V4L2 ioctl open failed: {exc}", flush=True)
            return
        print(f"[Onboard Camera] {key} ({real_dev}) V4L2 auto-exposure set Auto(0/3) ({reason}, applied={applied})", flush=True)

    def _uvc_loop(self, dev_candidates: tuple[str, ...], key: str) -> None:
        last_busy_log = 0.0
        while self._running:
            dev_path = next((p for p in dev_candidates if os.path.exists(p)), "")
            if not dev_path:
                time.sleep(1.0)
                continue
            real_dev = os.path.realpath(dev_path)
            if real_dev == "/dev/video4" and _is_video4_held_by_videohub():
                self._wrist_tags[key] = f"busy:{real_dev}(videohub)"
                now = time.time()
                if now - last_busy_log >= 10.0:
                    last_busy_log = now
                    print(
                        f"[Onboard Camera] {key} ({real_dev}) is currently held by videohub_pc4; retrying...",
                        flush=True,
                    )
                time.sleep(1.5)
                continue

            cap = None
            try:
                cap = cv2.VideoCapture(real_dev, cv2.CAP_V4L2)
                if not cap.isOpened():
                    time.sleep(1.0)
                    continue
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                cap.set(cv2.CAP_PROP_FPS, 30)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                self._kick_uvc_auto_exposure(real_dev, key, reason="open")
                self._wrist_tags[key] = f"uvc:{real_dev}:640x480@30fps"
                print(f"[Onboard Camera] Opened {key} UVC ({real_dev} 640x480 MJPG)", flush=True)

                last_frame_mono = [time.monotonic()]
                cap_done = threading.Event()

                def _wrist_guard(c=cap, dev=real_dev, name=key) -> None:
                    while not cap_done.wait(1.0):
                        if time.monotonic() - last_frame_mono[0] > 3.5:
                            print(f"[Onboard Camera] {name} ({dev}) stalled >3.5s, reopening...", flush=True)
                            try:
                                c.release()
                            except Exception:
                                pass
                            return

                threading.Thread(target=_wrist_guard, daemon=True).start()
                dark_since = 0.0
                last_ae_kick = time.monotonic()
                frame_idx = 0
                try:
                    while self._running and cap.isOpened():
                        ok, frame = cap.read()
                        if not ok or frame is None:
                            break
                        now_m = time.monotonic()
                        last_frame_mono[0] = now_m
                        frame_idx += 1
                        # Check brightness every 15 frames (~1s); auto-kick Sonix UVC if stuck pitch-black!
                        if frame_idx % 15 == 0:
                            luma = float(frame[::8, ::8].mean())
                            if luma < 6.0:
                                if dark_since == 0.0:
                                    dark_since = now_m
                                elif (now_m - dark_since >= 3.0) and (now_m - last_ae_kick >= 15.0):
                                    last_ae_kick = now_m
                                    self._kick_uvc_auto_exposure(real_dev, key, reason=f"dark_mean={luma:.1f}")
                            else:
                                dark_since = 0.0
                        self._update_wrist_frame(key, frame)
                finally:
                    cap_done.set()
            except Exception as exc:
                print(f"[Onboard Camera] {key} error ({real_dev}): {exc}; retrying...", flush=True)
            finally:
                if cap is not None:
                    try:
                        cap.release()
                    except Exception:
                        pass
            time.sleep(0.8)

    def _pipe_bgr_reader(self, r_fd: int) -> None:
        frame_bytes = 640 * 480 * 3
        buf = bytearray()
        try:
            while self._running:
                chunk = os.read(r_fd, 65536)
                if not chunk:
                    break
                buf.extend(chunk)
                while len(buf) >= frame_bytes:
                    raw = bytes(buf[:frame_bytes])
                    del buf[:frame_bytes]
                    frame = np.frombuffer(raw, dtype=np.uint8).reshape((480, 640, 3)).copy()
                    self._update_head_frame(frame)
        except OSError:
            pass
        finally:
            try:
                os.close(r_fd)
            except OSError:
                pass

    def _head_rgb_loop(self, net_iface: str) -> None:
        """Auto-select Head D435i RGB source with full boot & USB hotplug self-healing:
        - Continuously checks for a free RealSense `YUYV` V4L2 node (`/dev/g1_cam_head_rgb` or
          `8086:0b3a` scan) not held by `videohub_pc4`; opens directly at 1280x720@30fps.
        - If D435i is not enumerated yet (cold boot / USB reset), keeps polling V4L2 every 2s
          so it comes online automatically the instant USB enumerates (NEVER permanently stuck!).
        - If D435i is on `/dev/video4` held by `videohub_pc4`, passively decodes DDS
          `rt/frontvideostream` and periodically re-checks V4L2 if DDS stalls or finishes.
        """
        dds_ready = False
        dds_failed = False
        dp = None
        pub = None
        InstanceState = None
        get_types_for_typeid = None
        Policy = None
        Qos = None
        DataReader = None
        Topic = None
        duration = None
        last_wait_log = 0.0
        last_release_attempt = 0.0

        while self._running:
            rgb_dev = discover_realsense_rgb_v4l2()
            if (
                rgb_dev == "/dev/video4"
                and self._auto_release_videohub
                and _is_video4_held_by_videohub()
                and (time.monotonic() - last_release_attempt >= 20.0)
            ):
                last_release_attempt = time.monotonic()
                if _release_videohub_pc4_via_sdk(net_iface):
                    time.sleep(0.3)

            if rgb_dev and not (rgb_dev == "/dev/video4" and _is_video4_held_by_videohub()):
                cap = None
                try:
                    # Plain CAP_V4L2 open (OpenCV's cap_v4l rejects extra timeout params on Jetson/Ubuntu!)
                    cap = cv2.VideoCapture(rgb_dev, cv2.CAP_V4L2)
                    if not cap.isOpened():
                        print(f"[Onboard Camera] Failed to open {rgb_dev}; retrying in 0.8s...", flush=True)
                        time.sleep(0.8)
                        continue

                    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"YUYV"))
                    # Default 848x480@30fps (16:9, ~195 Mbps vs 442 Mbps at 720p) cuts USB3 link resets dramatically!
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._head_req_w)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._head_req_h)
                    cap.set(cv2.CAP_PROP_FPS, 30)
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    act_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    act_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    act_fps = float(cap.get(cv2.CAP_PROP_FPS))
                    if act_w < 640 or act_fps < 20.0:
                        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                        cap.set(cv2.CAP_PROP_FPS, 30)
                        act_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                        act_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                        act_fps = float(cap.get(cv2.CAP_PROP_FPS))
                    self._head_stream_tag = f"v4l2:{rgb_dev}:{act_w}x{act_h}@{act_fps:.0f}fps"
                    print(
                        f"[Onboard Camera] Direct V4L2 Head D435i active: {self._head_stream_tag}",
                        flush=True,
                    )

                    # Fast watchdog: if cap.read() stalls > 1.5s (USB reset), release immediately for ~2s recovery.
                    last_frame_mono = [time.monotonic()]
                    cap_done = threading.Event()

                    def _stall_guard(c=cap, dev=rgb_dev) -> None:
                        while not cap_done.wait(0.4):
                            if time.monotonic() - last_frame_mono[0] > 1.5:
                                print(
                                    f"[Onboard Camera] V4L2 {dev} stalled >1.5s (USB reset?), fast reopening...",
                                    flush=True,
                                )
                                try:
                                    c.release()
                                except Exception:
                                    pass
                                return

                    threading.Thread(target=_stall_guard, daemon=True).start()
                    try:
                        while self._running and cap.isOpened():
                            ok, frame = cap.read()
                            if not ok or frame is None:
                                print(f"[Onboard Camera] V4L2 {rgb_dev} EOF/timeout; fast re-scanning...", flush=True)
                                break
                            last_frame_mono[0] = time.monotonic()
                            self._update_head_frame(frame)
                    finally:
                        cap_done.set()
                except Exception as exc:
                    print(f"[Onboard Camera] V4L2 error on {rgb_dev}: {exc}; retrying...", flush=True)
                finally:
                    if cap is not None:
                        try:
                            cap.release()
                        except Exception:
                            pass
                time.sleep(0.25)
                continue

            # If D435i is momentarily absent (mid-USB-reset / re-enumerating), fast-poll V4L2 every 0.25s
            # instead of wasting 3+ seconds probing CycloneDDS!
            now = time.time()
            if rgb_dev is None:
                self._head_stream_tag = "reconnecting:d435i_usb"
                if now - last_wait_log >= 5.0:
                    last_wait_log = now
                    print(
                        "[Onboard Camera] Head D435i V4L2 temporarily absent (USB re-enumerating?); fast polling...",
                        flush=True,
                    )
                time.sleep(0.25)
                continue

            self._head_stream_tag = f"busy:{rgb_dev}(videohub)->dds"

            # Lazy-init CycloneDDS once for fallback when videohub_pc4 owns /dev/video4
            if not dds_ready and not dds_failed:
                try:
                    from cyclonedds.builtin import BuiltinDataReader, BuiltinTopicDcpsPublication
                    from cyclonedds.core import InstanceState as _InstanceState
                    from cyclonedds.domain import DomainParticipant
                    from cyclonedds.dynamic import get_types_for_typeid as _get_types
                    from cyclonedds.qos import Policy as _Policy, Qos as _Qos
                    from cyclonedds.sub import DataReader as _DataReader
                    from cyclonedds.topic import Topic as _Topic
                    from cyclonedds.util import duration as _duration

                    _ensure_dds_channel(net_iface)
                    dp = DomainParticipant(0)
                    pub = BuiltinDataReader(dp, BuiltinTopicDcpsPublication)
                    InstanceState = _InstanceState
                    get_types_for_typeid = _get_types
                    Policy = _Policy
                    Qos = _Qos
                    DataReader = _DataReader
                    Topic = _Topic
                    duration = _duration
                    dds_ready = True
                except Exception as exc:
                    dds_failed = True
                    print(f"[Onboard Camera] CycloneDDS fallback unavailable ({exc}); will keep polling V4L2.", flush=True)

            if not dds_ready or pub is None or dp is None:
                time.sleep(2.0)
                continue

            # Brief 2.0s DDS discovery probe; if no publisher exists, loop RIGHT BACK to re-check V4L2!
            writers: Dict[Any, Any] = {}
            deadline = time.monotonic() + 2.0
            while self._running and time.monotonic() < deadline and not writers:
                while batch := pub.take(128):
                    for ep in batch:
                        if not ep.sample_info.valid_data:
                            continue
                        if ep.sample_info.instance_state != InstanceState.Alive:
                            writers.pop(ep.key, None)
                        elif ep.topic_name == FRONT_VIDEO_TOPIC:
                            writers[ep.key] = ep
                if not writers:
                    time.sleep(0.1)

            if not writers:
                time.sleep(1.0)
                continue

            w = next(iter(writers.values()))
            if w.type_id is None:
                time.sleep(1.0)
                continue

            try:
                model, _ = get_types_for_typeid(dp, w.type_id, duration(seconds=3))
            except Exception as exc:
                print(f"[Onboard Camera] Dynamic type lookup failed ({exc}); re-checking V4L2...", flush=True)
                time.sleep(1.0)
                continue

            if not is_dataclass(model):
                time.sleep(1.0)
                continue

            f_names = [f.name for f in fields(model)]
            print(f"[Onboard Camera] Matched {FRONT_VIDEO_TOPIC} dynamic layout={f_names}", flush=True)

            reader = DataReader(
                dp,
                Topic(dp, FRONT_VIDEO_TOPIC, model),
                qos=Qos(
                    Policy.Reliability.BestEffort,
                    Policy.Durability.Volatile,
                    Policy.History.KeepLast(24),
                ),
            )

            r_fd, w_fd = os.pipe()
            gst_cmd = [
                "gst-launch-1.0",
                "-q",
                "fdsrc",
                "fd=0",
                "!",
                "h264parse",
                "!",
                "avdec_h264",
                "!",
                "videoconvert",
                "!",
                "videoscale",
                "!",
                "video/x-raw,format=BGR,width=640,height=480",
                "!",
                "fdsink",
                f"fd={w_fd}",
            ]
            proc = subprocess.Popen(
                gst_cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                pass_fds=(w_fd,),
                bufsize=0,
            )
            os.close(w_fd)
            threading.Thread(target=self._pipe_bgr_reader, args=(r_fd,), daemon=True).start()

            active_res: Optional[int] = None
            has_res_layout = f_names == ["time_frame", "resolution", "data"]
            res_probe_deadline = time.monotonic() + 0.5
            seen_res: set[int] = set()
            last_dds_rx = time.monotonic()
            last_v4l2_recheck = time.monotonic()

            try:
                while self._running and proc.poll() is None:
                    now_m = time.monotonic()
                    # Periodically check if a free Direct V4L2 node appeared (upgrade from 15fps DDS to 30fps 720p!)
                    if now_m - last_v4l2_recheck >= 5.0:
                        last_v4l2_recheck = now_m
                        cand = discover_realsense_rgb_v4l2()
                        if cand and not (cand == "/dev/video4" and _is_video4_held_by_videohub()):
                            print(f"[Onboard Camera] Free Direct V4L2 node detected ({cand}); upgrading from DDS...", flush=True)
                            break
                    batch = reader.take(16)
                    if not batch:
                        if now_m - last_dds_rx >= 6.0:
                            print("[Onboard Camera] DDS rt/frontvideostream idle >6s; re-checking V4L2...", flush=True)
                            break
                        time.sleep(0.01)
                        continue
                    last_dds_rx = now_m
                    for msg in batch:
                        if not msg.sample_info.valid_data:
                            continue
                        if has_res_layout:
                            res_tag = int(msg.resolution)
                            payload = bytes(msg.data)
                            if not payload:
                                continue
                            if active_res is None:
                                seen_res.add(res_tag)
                                # Prefer 720p whenever available instead of blindly locking onto 360p
                                if res_tag >= 720 or time.monotonic() >= res_probe_deadline:
                                    active_res = max(seen_res)
                                    self._head_stream_tag = f"resolution-{active_res}"
                                    print(
                                        f"[Onboard Camera] Streaming {FRONT_VIDEO_TOPIC} ({self._head_stream_tag}, seen={sorted(seen_res)}) -> GStreamer BGR 640x480",
                                        flush=True,
                                    )
                                else:
                                    continue
                            if res_tag != active_res:
                                continue
                        else:
                            payload = b""
                            for layer in ("video360p", "video720p", "video180p"):
                                val = getattr(msg, layer, None)
                                if val:
                                    payload = bytes(val)
                                    if not self._head_stream_tag:
                                        self._head_stream_tag = layer
                                    break
                            if not payload:
                                continue

                        if payload.startswith((b"\xff\xd8\xff", b"\x89PNG\r\n\x1a\n")):
                            im = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
                            if im is not None:
                                self._update_head_frame(cv2.resize(im, (640, 480)))
                        elif proc.stdin is not None:
                            proc.stdin.write(payload)
                            proc.stdin.flush()
            except (BrokenPipeError, OSError) as exc:
                print(f"[Onboard Camera] GStreamer pipe reset ({exc}); restarting...", flush=True)
            finally:
                try:
                    if proc.stdin:
                        proc.stdin.close()
                except OSError:
                    pass
                try:
                    proc.terminate()
                    proc.wait(timeout=1.5)
                except Exception:
                    proc.kill()
            time.sleep(0.5)

    def _head_depth_loop(self) -> None:
        """Continuously sample 640x480 Z16 depth (mm) via `g1_d435i_depth` inside `/dev/shm` tmpfs."""
        if not os.path.isfile(D435I_DEPTH_BIN):
            print(f"[Onboard Camera] {D435I_DEPTH_BIN} not found; depth disabled.", flush=True)
            return
        shm_root = "/dev/shm" if os.path.isdir("/dev/shm") else None
        printed = False
        while self._running:
            try:
                with tempfile.TemporaryDirectory(prefix="rua-d435-", dir=shm_root) as td:
                    res = subprocess.run(
                        [D435I_DEPTH_BIN], cwd=td, capture_output=True, text=True, timeout=4.0
                    )
                    if res.returncode == 0:
                        for sub in os.listdir(td):
                            pgm = os.path.join(td, sub, "depth16.pgm")
                            if os.path.isfile(pgm):
                                dep = cv2.imread(pgm, cv2.IMREAD_UNCHANGED)
                                if dep is not None and dep.size > 0:
                                    dep16 = dep.astype(np.uint16)
                                    if dep16.shape[:2] != (480, 640):
                                        dep16 = cv2.resize(dep16, (640, 480), interpolation=cv2.INTER_NEAREST)
                                    with self._lock:
                                        self._head_depth_mm = dep16
                                        self._ts["head_depth"] = time.time()
                                    if not printed:
                                        printed = True
                                        print(
                                            "[Onboard Camera] Head D435i Z16 16-bit depth active (640x480 mm in /dev/shm).",
                                            flush=True,
                                        )
                                break
            except Exception:
                pass
            time.sleep(0.25)

    def health_info(self) -> Dict[str, Any]:
        now = time.time()
        with self._lock:
            return {
                "head_stream_tag": self._head_stream_tag,
                "left_wrist_tag": self._wrist_tags["left_wrist"],
                "right_wrist_tag": self._wrist_tags["right_wrist"],
                "head_rgb_ready": self._head_bgr is not None,
                "head_depth_ready": self._head_depth_mm is not None,
                "left_wrist_ready": self._left_bgr is not None,
                "right_wrist_ready": self._right_bgr is not None,
                "ages_sec": {
                    k: round(now - v, 3) if v > 0 else None for k, v in self._ts.items()
                },
            }

    def snapshot_payload(self) -> Dict[str, Any]:
        with self._lock:
            ego = None if self._head_bgr is None else self._head_bgr.copy()
            lw = None if self._left_bgr is None else self._left_bgr.copy()
            rw = None if self._right_bgr is None else self._right_bgr.copy()
            dep = None if self._head_depth_mm is None else self._head_depth_mm.copy()
        return {
            "ok": True,
            "timestamp": time.time(),
            "ego_view_jpg_b64": _encode_jpg_b64(ego),
            "left_wrist_jpg_b64": _encode_jpg_b64(lw),
            "right_wrist_jpg_b64": _encode_jpg_b64(rw),
            "ego_depth_png_b64": _encode_png16_b64(dep),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="G1 EDU U8 Onboard RUA Bridge")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--iface", type=str, default="eth0")
    parser.add_argument(
        "--hands-only",
        action="store_true",
        help="Lightweight mode for PICO teleop: only start dual Revo2 RS-485 hand bridge (skip camera threads)",
    )
    parser.add_argument(
        "--head-camera",
        action="store_true",
        help="With --hands-only, also start lightweight Head D435i RGB capture (1280x720@30fps) for PICO FPV",
    )
    parser.add_argument(
        "--tri-cameras",
        action="store_true",
        help="With --hands-only, start Head D435i RGB + Left/Right Wrist UVC RGB (skips depth binary) for PICO Tri-View",
    )
    parser.add_argument(
        "--keep-videohub",
        action="store_true",
        help="Do not call official SDK2 ServiceSwitch('video_hub_pc4', False) when D435i lands on /dev/video4",
    )
    parser.add_argument(
        "--head-width",
        type=int,
        default=848,
        help="Head D435i V4L2 capture width (default: 848 for rock-solid 16:9 848x480@30fps; use 1280 for 720p)",
    )
    parser.add_argument(
        "--head-height",
        type=int,
        default=480,
        help="Head D435i V4L2 capture height (default: 480; use 720 for 720p)",
    )
    args = parser.parse_args()

    hands = Revo2HardwareWorker()
    auto_rel = not bool(args.keep_videohub)
    if args.hands_only and args.tri_cameras:
        cams: Optional[OnboardCameraHub] = OnboardCameraHub(
            net_iface=args.iface,
            head_rgb_only=False,
            enable_depth=False,
            auto_release_videohub=auto_rel,
            head_width=args.head_width,
            head_height=args.head_height,
        )
    elif args.hands_only and args.head_camera:
        cams = OnboardCameraHub(
            net_iface=args.iface,
            head_rgb_only=True,
            enable_depth=False,
            auto_release_videohub=auto_rel,
            head_width=args.head_width,
            head_height=args.head_height,
        )
    elif args.hands_only:
        cams = None
    else:
        cams = OnboardCameraHub(
            net_iface=args.iface,
            head_rgb_only=False,
            enable_depth=True,
            auto_release_videohub=auto_rel,
            head_width=args.head_width,
            head_height=args.head_height,
        )

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *a: Any) -> None:
            pass

        def _reply(self, obj: Dict[str, Any], code: int = 200) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _serve_single_jpg(self, cam_key: str, resize_wh: Optional[tuple[int, int]] = None) -> None:
            if cams is None:
                self._reply({"ok": False, "error": "Camera disabled (--hands-only)"}, 503)
                return
            _, jpg = cams.get_camera_jpeg(cam_key, quality=80, after_seq=-1, timeout=1.0, resize_wh=resize_wh)
            if jpg is None:
                self._reply({"ok": False, "error": f"{cam_key} warming up (no frame yet)"}, 503)
                return
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(jpg)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(jpg)

        def _serve_mjpeg(
            self, cam_key: str, quality: int = 78, resize_wh: Optional[tuple[int, int]] = None
        ) -> None:
            if cams is None:
                self._reply({"ok": False, "error": "Camera disabled (--hands-only)"}, 503)
                return
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            last_seq = -1
            try:
                while True:
                    seq, jpg = cams.get_camera_jpeg(
                        cam_key, quality=quality, after_seq=last_seq, timeout=1.5, resize_wh=resize_wh
                    )
                    if jpg is None:
                        continue
                    last_seq = seq
                    header = (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        + f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii")
                    )
                    self.wfile.write(header)
                    self.wfile.write(jpg)
                    self.wfile.write(b"\r\n")
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass

        def do_GET(self) -> None:
            try:
                path = self.path.split("?", 1)[0]
                if path == "/health":
                    self._reply(
                        {
                            "ok": True,
                            "hands_only": bool(args.hands_only),
                            "hands": {
                                "left_port": hands.left_port,
                                "right_port": hands.right_port,
                                "left_touch_enabled": f"0b{hands.left_touch_mask:05b}",
                                "right_touch_enabled": f"0b{hands.right_touch_mask:05b}",
                            },
                            "cameras": cams.health_info() if cams is not None else {"disabled": True},
                        }
                    )
                elif path == "/hand/state":
                    self._reply(hands.get_state())
                elif path == "/hand/primitives":
                    self._reply(hands.list_primitives())
                elif path == "/cameras/snapshot":
                    if cams is None:
                        self._reply({"ok": False, "error": "Server started with --hands-only"}, 503)
                    else:
                        self._reply(cams.snapshot_payload())
                elif path == "/cameras/head.jpg":
                    self._serve_single_jpg("head_rgb")
                elif path == "/cameras/head.mjpg":
                    self._serve_mjpeg("head_rgb", quality=78)
                elif path == "/cameras/left_wrist.jpg":
                    self._serve_single_jpg("left_wrist", resize_wh=(320, 240))
                elif path == "/cameras/left_wrist.mjpg":
                    self._serve_mjpeg("left_wrist", quality=74, resize_wh=(320, 240))
                elif path == "/cameras/right_wrist.jpg":
                    self._serve_single_jpg("right_wrist", resize_wh=(320, 240))
                elif path == "/cameras/right_wrist.mjpg":
                    self._serve_mjpeg("right_wrist", quality=74, resize_wh=(320, 240))
                else:
                    self._reply({"ok": False, "error": "Not found"}, 404)
            except Exception as exc:
                self._reply({"ok": False, "error": str(exc)}, 500)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
            path = self.path.split("?", 1)[0]
            try:
                if path == "/hand/command":
                    self._reply(
                        hands.command(
                            left_1000=body.get("left_1000"),
                            right_1000=body.get("right_1000"),
                            speed=int(body.get("speed", 350)),
                        )
                    )
                elif path == "/hand/primitive":
                    # Support single-hand payload OR batched {"left": {...}, "right": {...}} payload!
                    if "left" in body or "right" in body:
                        resp_l = None
                        resp_r = None
                        if isinstance(body.get("left"), dict):
                            lb = body["left"]
                            resp_l = hands.set_primitive(
                                side="left",
                                primitive=str(lb.get("primitive", "open")),
                                progress=float(lb.get("progress", 0.0)),
                                use_force_hold=bool(lb.get("use_force_hold", body.get("use_force_hold", True))),
                                idle_pose=str(lb.get("idle_pose", body.get("idle_pose", "open"))),
                                force_scale=float(lb.get("force_scale", body.get("force_scale", 1.0))),
                            )
                        if isinstance(body.get("right"), dict):
                            rb = body["right"]
                            resp_r = hands.set_primitive(
                                side="right",
                                primitive=str(rb.get("primitive", "open")),
                                progress=float(rb.get("progress", 0.0)),
                                use_force_hold=bool(rb.get("use_force_hold", body.get("use_force_hold", True))),
                                idle_pose=str(rb.get("idle_pose", body.get("idle_pose", "open"))),
                                force_scale=float(rb.get("force_scale", body.get("force_scale", 1.0))),
                            )
                        st = hands.get_state()
                        self._reply(
                            {
                                "ok": True,
                                "left": resp_l,
                                "right": resp_r,
                                "primitive_status": st["primitive_status"],
                                "left_touch_net": st["left_touch_net"],
                                "right_touch_net": st["right_touch_net"],
                                "left_pos_1000": st["left_pos_1000"],
                                "right_pos_1000": st["right_pos_1000"],
                                "left_currents": st["left_currents"],
                                "right_currents": st["right_currents"],
                            }
                        )
                    else:
                        self._reply(
                            hands.set_primitive(
                                side=str(body.get("side", "both")),
                                primitive=str(body.get("primitive", "open")),
                                progress=float(body.get("progress", 0.0)),
                                use_force_hold=bool(body.get("use_force_hold", True)),
                                idle_pose=str(body.get("idle_pose", "open")),
                                force_scale=float(body.get("force_scale", 1.0)),
                            )
                        )
                elif path == "/hand/calibrate_touch":
                    self._reply(
                        hands.calibrate_touch(
                            side=str(body.get("side", "both")),
                            open_first=bool(body.get("open_first", True)),
                        )
                    )
                else:
                    self._reply({"ok": False, "error": "Not found"}, 404)
            except ValueError as exc:
                self._reply({"ok": False, "error": str(exc)}, 400)
            except Exception as exc:
                self._reply({"ok": False, "error": str(exc)}, 500)

    ThreadingHTTPServer.allow_reuse_address = True
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"[G1 Onboard RUA Server] Listening on http://{args.host}:{args.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""G1 Onboard Sensor & Revo2 Tactile Hand Bridge (`g1_onboard_server.py`).

Runs directly on G1 Orin NX (`192.168.123.164`) inside the pre-installed `g1-sdk311` Conda env
with ZERO extra dependencies:
  /home/unitree/miniconda3/envs/g1-sdk311/bin/python /home/unitree/g1-bringup/g1_onboard_server.py --port 8765 --iface eth0

Exposes over direct Ethernet (`http://192.168.123.164:8765`):
- `GET  /health`           : Hardware binding & live stream readiness diagnostics
- `GET  /hand/state`       : 12 Revo2 motor positions [0..1000] + 10 capacitive fingertip forces (read-only)
- `POST /hand/command`     : Command left/right 6-DOF positions [0..1000] + speed (thumb clamped <= 500)
- `GET  /cameras/snapshot` : Synchronized Left Wrist RGB (`HHW001`), Right Wrist RGB (`HHW002`),
                             Head D435i RGB (passive DDS `rt/frontvideostream` H.264 -> GStreamer pipe),
                             and Head D435i 16-bit millimeter Depth (`Z16` in `/dev/shm`, never touching `/dev/video4`!)
"""

from __future__ import annotations

import argparse
import asyncio
import base64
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
from typing import Any, Dict, List, Optional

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
    """Auto-discover Intel RealSense D435i (`8086:0b3a`) V4L2 RGB Color node (`YUYV`)."""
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


def _is_video4_held_by_videohub() -> bool:
    try:
        out = subprocess.check_output(["ps", "-eo", "args"], text=True)
        return any("videohub_pc4" in ln and "/dev/video4" in ln for ln in out.splitlines())
    except Exception:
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


class Revo2HardwareWorker:
    """Dedicated asyncio thread managing dual CH343 RS-485 Modbus clients (zero motor movement on init)."""

    def __init__(self) -> None:
        from common_imports import libstark, modbus_open

        self._libstark = libstark
        self._modbus_open = modbus_open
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

        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()
        self._ready.wait(timeout=12.0)
        if self._init_error:
            raise RuntimeError(f"Revo2 init failed: {self._init_error}")

    def _run_loop(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._async_lock = asyncio.Lock()
        try:
            self._loop.run_until_complete(self._init_clients())
        except Exception as exc:
            self._init_error = str(exc)
        finally:
            self._ready.set()
        if not self._init_error:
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
        print(
            f"[Onboard Revo2] Ready (READ-ONLY INIT, ZERO MOTOR MOTION): "
            f"Left 0x7E@{self.left_port} (touch=0b{self.left_touch_mask:05b}), "
            f"Right 0x7F@{self.right_port} (touch=0b{self.right_touch_mask:05b})",
            flush=True,
        )

    async def _async_get_state(self) -> Dict[str, Any]:
        assert self._async_lock is not None
        async with self._async_lock:
            ml, mr = await asyncio.gather(
                self._cl.get_motor_status(LEFT_SLAVE_ID),
                self._cr.get_motor_status(RIGHT_SLAVE_ID),
            )
            tl, tr = await asyncio.gather(
                self._cl.get_touch_sensor_status(LEFT_SLAVE_ID),
                self._cr.get_touch_sensor_status(RIGHT_SLAVE_ID),
            )
            return {
                "mode": "real",
                "touch_unit": "raw",
                "left_port": self.left_port,
                "right_port": self.right_port,
                "left_touch_enabled": f"0b{self.left_touch_mask:05b}",
                "right_touch_enabled": f"0b{self.right_touch_mask:05b}",
                "left_pos_1000": [int(x) for x in ml.positions],
                "right_pos_1000": [int(x) for x in mr.positions],
                "left_touch": [int(x.normal_force1) for x in tl],
                "right_touch": [int(x.normal_force1) for x in tr],
                "left_proximity": [int(x.self_proximity1) for x in tl],
                "right_proximity": [int(x.self_proximity1) for x in tr],
            }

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
                tasks.append(
                    self._cl.set_finger_positions_and_speeds(
                        LEFT_SLAVE_ID, self._sanitize_6dof(left_1000), spd
                    )
                )
            if right_1000 is not None:
                tasks.append(
                    self._cr.set_finger_positions_and_speeds(
                        RIGHT_SLAVE_ID, self._sanitize_6dof(right_1000), spd
                    )
                )
            if tasks:
                await asyncio.gather(*tasks)
        return await self._async_get_state()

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


class OnboardCameraHub:
    """Continuously captures dual wrist UVC MJPG streams + passive Head DDS RGB & non-conflicting Z16 depth."""

    def __init__(self, net_iface: str = "eth0") -> None:
        self._lock = threading.Lock()
        self._running = True
        self._left_bgr: Optional[np.ndarray] = None
        self._right_bgr: Optional[np.ndarray] = None
        self._head_bgr: Optional[np.ndarray] = None
        self._head_depth_mm: Optional[np.ndarray] = None
        self._ts: Dict[str, float] = {
            "left_wrist": 0.0,
            "right_wrist": 0.0,
            "head_rgb": 0.0,
            "head_depth": 0.0,
        }
        self._head_stream_tag: str = ""

        threading.Thread(target=self._uvc_loop, args=(LEFT_WRIST_UVC, "left_wrist"), daemon=True).start()
        threading.Thread(target=self._uvc_loop, args=(RIGHT_WRIST_UVC, "right_wrist"), daemon=True).start()
        threading.Thread(target=self._head_rgb_loop, args=(net_iface,), daemon=True).start()
        threading.Thread(target=self._head_depth_loop, daemon=True).start()

    def _uvc_loop(self, dev_path: str, key: str) -> None:
        while self._running:
            if not os.path.exists(dev_path):
                time.sleep(1.0)
                continue
            real_dev = os.path.realpath(dev_path)
            cap = cv2.VideoCapture(real_dev, cv2.CAP_V4L2)
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_FPS, 30)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            print(f"[Onboard Camera] Opened {key} UVC ({real_dev} 640x480 MJPG)", flush=True)
            while self._running and cap.isOpened():
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                with self._lock:
                    if key == "left_wrist":
                        self._left_bgr = frame
                    else:
                        self._right_bgr = frame
                    self._ts[key] = time.time()
            cap.release()
            time.sleep(0.5)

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
                    with self._lock:
                        self._head_bgr = frame
                        self._ts["head_rgb"] = time.time()
        except OSError:
            pass
        finally:
            try:
                os.close(r_fd)
            except OSError:
                pass

    def _head_rgb_loop(self, net_iface: str) -> None:
        """Auto-select Head D435i RGB source without ever conflicting with `videohub_pc4`:
        - If RealSense `YUYV` enumerated onto a non-`/dev/video4` node (e.g. `/dev/video5` when
          dual wrist UVC cameras shift V4L2 numbering), open it directly via V4L2 640x480@30fps!
        - Otherwise (`/dev/video4` owned by `videohub_pc4`), passively decode `rt/frontvideostream` DDS.
        """
        rgb_dev = discover_realsense_rgb_v4l2()
        if rgb_dev and not (rgb_dev == "/dev/video4" and _is_video4_held_by_videohub()):
            print(
                f"[Onboard Camera] Auto-discovered free RealSense D435i YUYV RGB node: {rgb_dev} (640x480@30fps V4L2)",
                flush=True,
            )
            while self._running:
                cur_dev = discover_realsense_rgb_v4l2()
                if not cur_dev or (cur_dev == "/dev/video4" and _is_video4_held_by_videohub()):
                    break
                cap = cv2.VideoCapture(cur_dev, cv2.CAP_V4L2)
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"YUYV"))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                cap.set(cv2.CAP_PROP_FPS, 30)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                self._head_stream_tag = f"v4l2:{cur_dev}"
                while self._running and cap.isOpened():
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        break
                    with self._lock:
                        self._head_bgr = frame
                        self._ts["head_rgb"] = time.time()
                cap.release()
                time.sleep(0.5)

        try:
            from cyclonedds.builtin import BuiltinDataReader, BuiltinTopicDcpsPublication
            from cyclonedds.core import InstanceState
            from cyclonedds.domain import DomainParticipant
            from cyclonedds.dynamic import get_types_for_typeid
            from cyclonedds.qos import Policy, Qos
            from cyclonedds.sub import DataReader
            from cyclonedds.topic import Topic
            from cyclonedds.util import duration
            from unitree_sdk2py.core.channel import ChannelFactoryInitialize

            ChannelFactoryInitialize(0, net_iface)
            dp = DomainParticipant(0)
            pub = BuiltinDataReader(dp, BuiltinTopicDcpsPublication)
        except Exception as exc:
            print(f"[Onboard Camera] CycloneDDS init failed for Head RGB: {exc}", flush=True)
            return

        while self._running:
            writers: Dict[Any, Any] = {}
            deadline = time.monotonic() + 5.0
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
                print("[Onboard Camera] rt/frontvideostream writer missing type_id; retrying...", flush=True)
                time.sleep(1.5)
                continue

            try:
                model, _ = get_types_for_typeid(dp, w.type_id, duration(seconds=4))
            except Exception as exc:
                print(f"[Onboard Camera] Dynamic type lookup failed ({exc}); retrying...", flush=True)
                time.sleep(1.5)
                continue

            if not is_dataclass(model):
                time.sleep(1.5)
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

            try:
                while self._running and proc.poll() is None:
                    batch = reader.take(16)
                    if not batch:
                        time.sleep(0.01)
                        continue
                    for msg in batch:
                        if not msg.sample_info.valid_data:
                            continue
                        if has_res_layout:
                            res_tag = int(msg.resolution)
                            payload = bytes(msg.data)
                            if not payload:
                                continue
                            if active_res is None:
                                active_res = res_tag
                                self._head_stream_tag = f"resolution-{active_res}"
                                print(
                                    f"[Onboard Camera] Streaming {FRONT_VIDEO_TOPIC} ({self._head_stream_tag}) -> GStreamer BGR 640x480",
                                    flush=True,
                                )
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
                                with self._lock:
                                    self._head_bgr = cv2.resize(im, (640, 480))
                                    self._ts["head_rgb"] = time.time()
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
    args = parser.parse_args()

    hands = Revo2HardwareWorker()
    cams = OnboardCameraHub(net_iface=args.iface)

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

        def do_GET(self) -> None:
            try:
                if self.path == "/health":
                    self._reply(
                        {
                            "ok": True,
                            "hands": {
                                "left_port": hands.left_port,
                                "right_port": hands.right_port,
                                "left_touch_enabled": f"0b{hands.left_touch_mask:05b}",
                                "right_touch_enabled": f"0b{hands.right_touch_mask:05b}",
                            },
                            "cameras": cams.health_info(),
                        }
                    )
                elif self.path == "/hand/state":
                    self._reply(hands.get_state())
                elif self.path == "/cameras/snapshot":
                    self._reply(cams.snapshot_payload())
                else:
                    self._reply({"ok": False, "error": "Not found"}, 404)
            except Exception as exc:
                self._reply({"ok": False, "error": str(exc)}, 500)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
            try:
                if self.path == "/hand/command":
                    self._reply(
                        hands.command(
                            left_1000=body.get("left_1000"),
                            right_1000=body.get("right_1000"),
                            speed=int(body.get("speed", 350)),
                        )
                    )
                else:
                    self._reply({"ok": False, "error": "Not found"}, 404)
            except Exception as exc:
                self._reply({"ok": False, "error": str(exc)}, 500)

    ThreadingHTTPServer.allow_reuse_address = True
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"[G1 Onboard RUA Server] Listening on http://{args.host}:{args.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Local Web Console for G1 EDU U8 + BrainCo Revo2 Real-Robot VLA Teleoperation Data Collection.

Runs a zero-external-CDN ThreadingHTTPServer (default http://127.0.0.1:8088) providing:
  - Live 3-camera MJPEG streaming (Head Gemini 335 + Left/Right Wrist UVC) with single-connection Orin hub
  - Real-time SONIC (:5557), Orin Revo2 (:8765), and Hand Bridge (:5562) telemetry HUD
  - Start / Stop / Discard / Ingest episode workflow writing LeRobot v2.1 directly (<1s/ep)
  - Background dual-hop SFTP upload to .150 (`/data/nvme/LLM1/xuyan/G1_OpenHLM/datasets/lerobot/...`)
"""

from __future__ import annotations

import argparse
import gc
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import signal
import sys
import threading
import time
from typing import Any, Dict, Optional
from urllib.parse import urlparse

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from g1_edu_u8.vla_data_collector import (  # noqa: E402
    DEFAULT_CONSOLE_HOST,
    DEFAULT_CONSOLE_PORT,
    DEFAULT_FPS,
    DEFAULT_HAND_BRIDGE_HOST,
    DEFAULT_HAND_BRIDGE_PORT,
    DEFAULT_JUMP_HOST,
    DEFAULT_JUMP_USER,
    DEFAULT_ORIN_HOST,
    DEFAULT_ORIN_PORT,
    DEFAULT_REMOTE_HOST,
    DEFAULT_REMOTE_LEROBOT_HOME,
    DEFAULT_REMOTE_RAW_ROOT,
    DEFAULT_REMOTE_USER,
    DEFAULT_REPO_ID,
    DEFAULT_SONIC_ZMQ_HOST,
    DEFAULT_SONIC_ZMQ_PORT,
    DEFAULT_TASK_PROMPT,
)
from g1_edu_u8.vla_data_collector.lerobot_v21_writer import IncrementalLeRobotV21Writer  # noqa: E402
from g1_edu_u8.vla_data_collector.remote_uploader import RemoteDatasetUploader, RemoteTargetConfig  # noqa: E402
from g1_edu_u8.vla_data_collector.streams import (  # noqa: E402
    CAMERA_SLOTS,
    EpisodeRecorder30Hz,
    OrinCameraHub,
    Revo2TelemetryPoller,
    SonicDebugSubscriber,
)

STATIC_INDEX_HTML = Path(__file__).resolve().parent / "static" / "index.html"


class DataCollectionController:
    """Thread-safe coordinator binding live streams, LeRobot v2.1 writer, and .150 uploader."""

    def __init__(
        self,
        *,
        local_data_root: Path,
        orin_host: str = DEFAULT_ORIN_HOST,
        orin_port: int = DEFAULT_ORIN_PORT,
        sonic_host: str = DEFAULT_SONIC_ZMQ_HOST,
        sonic_port: int = DEFAULT_SONIC_ZMQ_PORT,
        bridge_host: str = DEFAULT_HAND_BRIDGE_HOST,
        bridge_port: int = DEFAULT_HAND_BRIDGE_PORT,
        remote_cfg: Optional[RemoteTargetConfig] = None,
        task_prompt: str = DEFAULT_TASK_PROMPT,
        mask_mode: str = "wbt",
        fps: int = DEFAULT_FPS,
    ) -> None:
        self._lock = threading.Lock()
        self.local_data_root = Path(local_data_root).expanduser().resolve()
        self.local_lerobot_home = self.local_data_root / "lerobot"
        self.local_raw_root = self.local_data_root / "raw"
        self.local_sync_state = self.local_data_root / ".sync_state"
        self.fps = int(fps)

        self.task_prompt = str(task_prompt)
        self.mask_mode = str(mask_mode).strip().lower() if mask_mode in ("wbt", "tabletop") else "wbt"

        self.cam_hub = OrinCameraHub(orin_host=orin_host, orin_port=orin_port, target_fps=self.fps)
        self.sonic_sub = SonicDebugSubscriber(host=sonic_host, port=sonic_port)
        self.hand_poller = Revo2TelemetryPoller(
            orin_host=orin_host,
            orin_port=orin_port,
            bridge_host=bridge_host,
            bridge_port=bridge_port,
        )
        self.recorder = EpisodeRecorder30Hz(
            cam_hub=self.cam_hub,
            sonic_sub=self.sonic_sub,
            hand_poller=self.hand_poller,
            fps=self.fps,
        )
        self.uploader = RemoteDatasetUploader(
            local_state_dir=self.local_sync_state,
            initial_cfg=remote_cfg if remote_cfg is not None else RemoteTargetConfig(),
        )
        self._writers: Dict[str, IncrementalLeRobotV21Writer] = {}
        self._last_ingest_info: Optional[Dict[str, Any]] = None

    def start(self) -> None:
        self.cam_hub.start()
        self.sonic_sub.start()
        self.hand_poller.start()
        self.uploader.start()

    def stop(self) -> None:
        self.recorder.discard_review()
        self.uploader.stop()
        self.hand_poller.stop()
        self.sonic_sub.stop()
        self.cam_hub.stop()

    def _get_writer(self, repo_id: str, raw_dataset_name: Optional[str] = None) -> IncrementalLeRobotV21Writer:
        key = f"{repo_id}::{raw_dataset_name or ''}"
        with self._lock:
            w = self._writers.get(key)
            if w is None:
                w = IncrementalLeRobotV21Writer(
                    local_lerobot_home=self.local_lerobot_home,
                    repo_id=repo_id,
                    local_raw_root=self.local_raw_root,
                    raw_dataset_name=raw_dataset_name or None,
                    fps=self.fps,
                )
                self._writers[key] = w
            return w

    def update_config(self, patch: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            if "task_prompt" in patch and patch["task_prompt"] is not None:
                self.task_prompt = str(patch["task_prompt"]).strip()
            if "mask_mode" in patch and patch["mask_mode"] is not None:
                mm = str(patch["mask_mode"]).strip().lower()
                if mm not in ("wbt", "tabletop"):
                    raise ValueError(f"Unsupported mask_mode: {mm}")
                self.mask_mode = mm
        remote_public = self.uploader.update_config(patch)
        # Ensure writer exists for new repo_id
        self._get_writer(remote_public["repo_id"], remote_public["raw_dataset_name"])
        return self.status_dict()

    def start_recording(self, prompt_override: Optional[str] = None, mask_override: Optional[str] = None) -> Dict[str, Any]:
        with self._lock:
            if prompt_override is not None and str(prompt_override).strip():
                self.task_prompt = str(prompt_override).strip()
            if mask_override is not None and str(mask_override).strip().lower() in ("wbt", "tabletop"):
                self.mask_mode = str(mask_override).strip().lower()
            prompt = self.task_prompt
            mask_mode = self.mask_mode
        self.recorder.start_recording(prompt=prompt, mask_mode=mask_mode)
        return self.status_dict()

    def stop_recording(self) -> Dict[str, Any]:
        self.recorder.stop_recording()
        return self.status_dict()

    def discard_recording(self) -> Dict[str, Any]:
        self.recorder.discard_review()
        return self.status_dict()

    def ingest_reviewed_episode(self) -> Dict[str, Any]:
        payload = self.recorder.pop_review_payload()
        cfg = self.uploader.get_config()
        writer = self._get_writer(cfg.repo_id, cfg.resolved_raw_name())

        t0 = time.monotonic()
        ep_info = writer.append_episode(
            head_images_rgb=payload["head_images_rgb"],
            left_wrist_rgb=payload["left_wrist_rgb"],
            right_wrist_rgb=payload["right_wrist_rgb"],
            state_46=payload["state_46"],
            actions_46=payload["actions_46"],
            action_loss_mask_46=payload["action_loss_mask_46"],
            prompt=payload["prompt"],
            mask_mode=payload["mask_mode"],
            raw_sidecar=payload["raw_sidecar"],
        )
        write_s = round(time.monotonic() - t0, 2)
        del payload
        gc.collect()
        self.uploader.enqueue_episode(ep_info, writer.dataset_dir)
        with self._lock:
            self._last_ingest_info = {
                "episode_index": ep_info.episode_index,
                "num_frames": ep_info.num_frames,
                "duration_s": ep_info.duration_s,
                "write_s": write_s,
                "parquet_kb": round(ep_info.parquet_bytes / 1024.0, 1),
                "raw_npz_kb": round(ep_info.raw_npz_bytes / 1024.0, 1),
                "repo_id": ep_info.repo_id,
                "auto_upload": cfg.auto_upload,
                "remote_target": cfg.full_remote_lerobot_dir(),
            }
        return {"ok": True, "ingested": self._last_ingest_info, "status": self.status_dict()}

    def test_remote_connection(self) -> Dict[str, Any]:
        probe = self.uploader.test_connection()
        return {"ok": bool(probe.get("connected")), "probe": probe, "status": self.status_dict()}

    def sync_pending(self, *, unlimited_speed: bool = False) -> Dict[str, Any]:
        cfg = self.uploader.get_config()
        writer = self._get_writer(cfg.repo_id, cfg.resolved_raw_name())
        n = self.uploader.sync_all_pending(cfg.repo_id, writer.dataset_dir, unlimited_speed=unlimited_speed)
        return {"ok": True, "queued": n, "unlimited_speed": unlimited_speed, "status": self.status_dict()}

    def pull_remote_meta(self) -> Dict[str, Any]:
        cfg = self.uploader.get_config()
        writer = self._get_writer(cfg.repo_id, cfg.resolved_raw_name())
        res = self.uploader.pull_remote_meta_to_local(writer.dataset_dir)
        return {"ok": bool(res.get("ok")), "pull": res, "status": self.status_dict()}

    def cleanup_synced_local(self) -> Dict[str, Any]:
        cfg = self.uploader.get_config()
        res = self.uploader.cleanup_synced_local_files(cfg.repo_id)
        return {"ok": bool(res.get("ok")), "cleanup": res, "status": self.status_dict()}

    def status_dict(self) -> Dict[str, Any]:
        cfg = self.uploader.get_config()
        writer = self._get_writer(cfg.repo_id, cfg.resolved_raw_name())
        with self._lock:
            prompt = self.task_prompt
            mask_mode = self.mask_mode
            last_ingest = dict(self._last_ingest_info) if self._last_ingest_info else None
        return {
            "ok": True,
            "server_time": time.strftime("%H:%M:%S"),
            "task_prompt": prompt,
            "mask_mode": mask_mode,
            "fps": self.fps,
            "cameras": self.cam_hub.status_dict(),
            "sonic": self.sonic_sub.status_dict(),
            "hand": self.hand_poller.status_dict(),
            "recorder": self.recorder.get_state_dict(),
            "dataset": writer.summary(),
            "remote": self.uploader.status_dict(cfg.repo_id),
            "last_ingest": last_ingest,
        }


def make_http_server(
    controller: DataCollectionController,
    host: str = DEFAULT_CONSOLE_HOST,
    port: int = DEFAULT_CONSOLE_PORT,
) -> ThreadingHTTPServer:
    class _Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def _send_json(self, obj: Dict[str, Any], code: int = 200) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json_body(self) -> Dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length <= 0:
                return {}
            raw = self.rfile.read(length)
            if not raw:
                return {}
            return json.loads(raw.decode("utf-8"))

        def _serve_mjpeg(self, cam: str) -> None:
            boundary = b"frame"
            self.send_response(HTTPStatus.OK)
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
            self.send_header("Pragma", "no-cache")
            self.send_header("Connection", "close")
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            last_seq = -1
            try:
                while True:
                    seq, jpg = controller.cam_hub.wait_next_jpeg(cam, after_seq=last_seq, timeout=0.6)
                    last_seq = seq
                    if not jpg:
                        time.sleep(0.05)
                        continue
                    header = (
                        b"--" + boundary + b"\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        b"Content-Length: " + str(len(jpg)).encode("ascii") + b"\r\n\r\n"
                    )
                    self.wfile.write(header)
                    self.wfile.write(jpg)
                    self.wfile.write(b"\r\n")
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                return

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path
            if path in ("/", "/index.html"):
                html = STATIC_INDEX_HTML.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
                return
            if path == "/api/status":
                self._send_json(controller.status_dict())
                return
            if path.startswith("/stream/") and path.endswith(".mjpeg"):
                cam = path[len("/stream/") : -len(".mjpeg")]
                if cam in CAMERA_SLOTS:
                    self._serve_mjpeg(cam)
                    return
            self._send_json({"ok": False, "error": f"Not found: {path}"}, code=404)

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path
            try:
                body = self._read_json_body()
                if path == "/api/config":
                    self._send_json(controller.update_config(body))
                    return
                if path == "/api/record/start":
                    self._send_json(
                        controller.start_recording(
                            prompt_override=body.get("task_prompt"),
                            mask_override=body.get("mask_mode"),
                        )
                    )
                    return
                if path == "/api/record/stop":
                    self._send_json(controller.stop_recording())
                    return
                if path == "/api/record/discard":
                    self._send_json(controller.discard_recording())
                    return
                if path == "/api/record/ingest":
                    self._send_json(controller.ingest_reviewed_episode())
                    return
                if path == "/api/remote/test":
                    if body:
                        controller.uploader.update_config(body)
                    self._send_json(controller.test_remote_connection())
                    return
                if path == "/api/remote/sync_pending":
                    if body:
                        controller.uploader.update_config(body)
                    self._send_json(
                        controller.sync_pending(unlimited_speed=bool(body.get("unlimited_speed", False)))
                    )
                    return
                if path == "/api/remote/pull_meta":
                    if body:
                        controller.uploader.update_config(body)
                    self._send_json(controller.pull_remote_meta())
                    return
                if path == "/api/remote/cleanup_synced":
                    if body:
                        controller.uploader.update_config(body)
                    self._send_json(controller.cleanup_synced_local())
                    return
                if path == "/api/hand/config":
                    res = controller.hand_poller.post_bridge_json("/config", body)
                    self._send_json({"ok": True, "bridge": res})
                    return
                if path == "/api/hand/calibrate_touch":
                    res = controller.hand_poller.post_bridge_json(
                        "/calibrate_touch", body or {"side": "both", "open_first": True}
                    )
                    self._send_json({"ok": True, "bridge": res})
                    return
                self._send_json({"ok": False, "error": f"Not found: {path}"}, code=404)
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, code=400)

    ThreadingHTTPServer.allow_reuse_address = True
    return ThreadingHTTPServer((host, int(port)), _Handler)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="G1 EDU U8 + Revo2 Real-Robot VLA Data Collection Web Console")
    p.add_argument("--host", default=DEFAULT_CONSOLE_HOST)
    p.add_argument("--port", type=int, default=DEFAULT_CONSOLE_PORT)
    p.add_argument("--orin-host", default=DEFAULT_ORIN_HOST)
    p.add_argument("--orin-port", type=int, default=DEFAULT_ORIN_PORT)
    p.add_argument("--sonic-host", default=DEFAULT_SONIC_ZMQ_HOST)
    p.add_argument("--sonic-port", type=int, default=DEFAULT_SONIC_ZMQ_PORT)
    p.add_argument("--bridge-host", default=DEFAULT_HAND_BRIDGE_HOST)
    p.add_argument("--bridge-port", type=int, default=DEFAULT_HAND_BRIDGE_PORT)
    p.add_argument("--local-data-root", default=str(REPO_ROOT / "vla_datasets"))
    p.add_argument("--remote-host", default=DEFAULT_REMOTE_HOST)
    p.add_argument("--remote-user", default=DEFAULT_REMOTE_USER)
    p.add_argument("--jump-host", default=DEFAULT_JUMP_HOST)
    p.add_argument("--jump-user", default=DEFAULT_JUMP_USER)
    p.add_argument("--remote-lerobot-home", default=DEFAULT_REMOTE_LEROBOT_HOME)
    p.add_argument("--remote-raw-root", default=DEFAULT_REMOTE_RAW_ROOT)
    p.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    p.add_argument("--prompt", default=DEFAULT_TASK_PROMPT)
    p.add_argument("--fps", type=int, default=DEFAULT_FPS)
    p.add_argument(
        "--auto-upload",
        action="store_true",
        help="Auto-upload immediately after each ingest (default: off to keep PICO Wi-Fi congestion-free)",
    )
    p.add_argument(
        "--max-upload-mbs",
        type=float,
        default=1.5,
        help="Background SFTP bandwidth cap in MB/s (0=unlimited, default: 1.5 MB/s)",
    )
    p.add_argument(
        "--cleanup-local-after-sync",
        action="store_true",
        help="Auto-delete local .parquet/.npz (keeping meta/) after verified upload to .150",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    remote_cfg = RemoteTargetConfig(
        remote_host=args.remote_host,
        remote_user=args.remote_user,
        jump_host=args.jump_host,
        jump_user=args.jump_user,
        remote_lerobot_home=args.remote_lerobot_home,
        remote_raw_root=args.remote_raw_root,
        repo_id=args.repo_id,
        auto_upload=bool(args.auto_upload),
        max_upload_mbs=float(args.max_upload_mbs),
        cleanup_local_after_sync=bool(args.cleanup_local_after_sync),
    )
    controller = DataCollectionController(
        local_data_root=Path(args.local_data_root),
        orin_host=args.orin_host,
        orin_port=args.orin_port,
        sonic_host=args.sonic_host,
        sonic_port=args.sonic_port,
        bridge_host=args.bridge_host,
        bridge_port=args.bridge_port,
        remote_cfg=remote_cfg,
        task_prompt=args.prompt,
        fps=args.fps,
    )
    controller.start()
    server = make_http_server(controller, host=args.host, port=args.port)

    def _shutdown(signum: int, _frame: Any) -> None:
        print(f"\n[VLA Console] 收到信号 {signum}，正在安全关闭采集控制台...", flush=True)
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    print("=" * 78, flush=True)
    print(f"  G1 EDU U8 + Revo2 真机遥操 VLA 数据采集控制台已启动", flush=True)
    print(f"  本地控制台地址 : http://{args.host}:{args.port}", flush=True)
    print(f"  Orin 机载三摄  : http://{args.orin_host}:{args.orin_port}", flush=True)
    print(f"  SONIC 只读订阅 : tcp://{args.sonic_host}:{args.sonic_port} (g1_debug)", flush=True)
    print(f"  本地缓存目录   : {Path(args.local_data_root).resolve()}", flush=True)
    print(f"  默认 .150 目标 : {remote_cfg.remote_user}@{remote_cfg.remote_host}:{remote_cfg.full_remote_lerobot_dir()}", flush=True)
    print(f"  默认原始归档   : {remote_cfg.remote_user}@{remote_cfg.remote_host}:{remote_cfg.full_remote_raw_npz_dir()}", flush=True)
    print("=" * 78, flush=True)

    try:
        server.serve_forever()
    finally:
        server.server_close()
        controller.stop()
        print("[VLA Console] ✅ 控制台已安全退出（未触碰任何运控进程）。", flush=True)


if __name__ == "__main__":
    main()

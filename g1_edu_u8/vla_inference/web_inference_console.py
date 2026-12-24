#!/usr/bin/env python3
"""Local 3-Camera Visual Web Console for Real-Robot OpenHLM Dual-Action-Expert VLA Inference.

Serves http://127.0.0.1:8090 (zero external CDN):
  - Live 3-camera MJPEG feed (Head Gemini 335 + Left Wrist + Right Wrist)
  - 4-state safe execution bar: Dry-Run Probe | ① PLANNER Stand | ② Start VLA | ③ Pause to Stand | ④ Open Hands
  - Live `.150` VLA latency, chunk progress, 12D Revo2 target vs measured bars, tactile force, & checkpoint switcher
"""

from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import signal
import sys
import threading
import time
from typing import Any, Dict
from urllib.parse import urlparse

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from g1_edu_u8.vla_data_collector.streams import CAMERA_SLOTS  # noqa: E402
from g1_edu_u8.vla_inference import (  # noqa: E402
    DEFAULT_INFER_CONSOLE_HOST,
    DEFAULT_INFER_CONSOLE_PORT,
    DEFAULT_JUMP_HOST,
    DEFAULT_JUMP_USER,
    DEFAULT_ORIN_HOST,
    DEFAULT_ORIN_PORT,
    DEFAULT_REMOTE_USER,
    DEFAULT_SONIC_CMD_PORT,
    DEFAULT_SONIC_DEBUG_HOST,
    DEFAULT_SONIC_DEBUG_PORT,
    DEFAULT_TASK_PROMPT,
    DEFAULT_VLA_HOST,
    DEFAULT_VLA_PORT,
)
from g1_edu_u8.vla_inference.openpi_client import VLAServerEndpointConfig  # noqa: E402
from g1_edu_u8.vla_inference.sonic_revo2_bridge import RealRobotVLAClosedLoopBridge  # noqa: E402

STATIC_HTML = Path(__file__).resolve().parent / "static" / "index.html"


def make_inference_http_server(
    bridge: RealRobotVLAClosedLoopBridge,
    host: str = DEFAULT_INFER_CONSOLE_HOST,
    port: int = DEFAULT_INFER_CONSOLE_PORT,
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

        def _read_json(self) -> Dict[str, Any]:
            n = int(self.headers.get("Content-Length", "0") or "0")
            if n <= 0:
                return {}
            raw = self.rfile.read(n)
            return json.loads(raw.decode("utf-8")) if raw else {}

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
                    seq, jpg = bridge.cam_hub.wait_next_jpeg(cam, after_seq=last_seq, timeout=0.6)
                    last_seq = seq
                    if not jpg:
                        time.sleep(0.05)
                        continue
                    hdr = (
                        b"--" + boundary + b"\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        b"Content-Length: " + str(len(jpg)).encode("ascii") + b"\r\n\r\n"
                    )
                    self.wfile.write(hdr)
                    self.wfile.write(jpg)
                    self.wfile.write(b"\r\n")
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                return

        def do_GET(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                html = STATIC_HTML.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
                return
            if path == "/api/status":
                self._send_json(bridge.status_dict())
                return
            if path.startswith("/stream/") and path.endswith(".mjpeg"):
                cam = path[len("/stream/") : -len(".mjpeg")]
                if cam in CAMERA_SLOTS:
                    self._serve_mjpeg(cam)
                    return
            self._send_json({"ok": False, "error": f"Not found: {path}"}, code=404)

        def do_POST(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            try:
                body = self._read_json()
                if path == "/api/config":
                    self._send_json(bridge.update_runtime_params(body))
                    return
                if path == "/api/vla/connect":
                    if body:
                        bridge.update_runtime_params(body)
                    bridge.vla_client.test_connect()
                    self._send_json(bridge.status_dict())
                    return
                if path == "/api/vla/dry_once":
                    if body:
                        bridge.update_runtime_params(body)
                    bridge.run_single_inference_step(require_sonic=False)
                    self._send_json(bridge.status_dict())
                    return
                if path == "/api/vla/browse_models":
                    if body:
                        bridge.vla_client.update_config(body)
                    root_dir = str(body.get("root_dir", "") or "").strip() or None
                    self._send_json(bridge.vla_client.browse_remote_models(root_dir=root_dir))
                    return
                if path == "/api/vla/list_checkpoints":
                    if body:
                        bridge.vla_client.update_config(body)
                    base_dir = str(body.get("base_dir", "") or "").strip() or None
                    self._send_json(bridge.vla_client.list_remote_checkpoints(base_dir=base_dir))
                    return
                if path == "/api/vla/stop_server":
                    if body:
                        bridge.vla_client.update_config(body)
                    if bridge._mode == "VLA_ACTIVE":
                        bridge.pause_to_stand()
                    elif bridge._mode == "DRY_RUN":
                        bridge.set_disarmed()
                    res = bridge.vla_client.stop_remote_server()
                    self._send_json({**res, "bridge_status": bridge.status_dict()})
                    return
                if path == "/api/vla/switch_checkpoint":
                    if body:
                        bridge.vla_client.update_config(body)
                    step = str(body.get("checkpoint", "5000"))
                    pcfg = str(body.get("policy_config", "brainco_dual_s3_real_teleop"))
                    if bridge._mode == "VLA_ACTIVE":
                        bridge.pause_to_stand()
                    res = bridge.vla_client.switch_remote_checkpoint(step, policy_config=pcfg)
                    self._send_json({**res, "bridge_status": bridge.status_dict()})
                    return
                if path == "/api/mode/disarm":
                    self._send_json(bridge.set_disarmed())
                    return
                if path == "/api/mode/dry_run":
                    self._send_json(bridge.set_dry_run(bool(body.get("enabled", True))))
                    return
                if path == "/api/mode/stand":
                    self._send_json(bridge.enter_planner_stand(open_hands=bool(body.get("open_hands", True))))
                    return
                if path == "/api/mode/vla_start":
                    if body:
                        bridge.update_runtime_params(body)
                    self._send_json(bridge.start_vla_active())
                    return
                if path == "/api/mode/pause":
                    self._send_json(bridge.pause_to_stand())
                    return
                if path == "/api/hand/open":
                    self._send_json(bridge.command_open_hands())
                    return
                self._send_json({"ok": False, "error": f"Not found: {path}"}, code=404)
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, code=400)

    ThreadingHTTPServer.allow_reuse_address = True
    return ThreadingHTTPServer((host, int(port)), _Handler)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="G1 EDU U8 + Revo2 Real-Robot VLA Closed-Loop Inference Console")
    p.add_argument("--host", default=DEFAULT_INFER_CONSOLE_HOST)
    p.add_argument("--port", type=int, default=DEFAULT_INFER_CONSOLE_PORT)
    p.add_argument("--vla-host", default=DEFAULT_VLA_HOST)
    p.add_argument("--vla-port", type=int, default=DEFAULT_VLA_PORT)
    p.add_argument("--tunnel-mode", default="auto", choices=["auto", "direct", "tunnel"])
    p.add_argument("--remote-user", default=DEFAULT_REMOTE_USER)
    p.add_argument("--jump-host", default=DEFAULT_JUMP_HOST)
    p.add_argument("--jump-user", default=DEFAULT_JUMP_USER)
    p.add_argument("--orin-host", default=DEFAULT_ORIN_HOST)
    p.add_argument("--orin-port", type=int, default=DEFAULT_ORIN_PORT)
    p.add_argument("--sonic-cmd-port", type=int, default=DEFAULT_SONIC_CMD_PORT)
    p.add_argument("--sonic-debug-host", default=DEFAULT_SONIC_DEBUG_HOST)
    p.add_argument("--sonic-debug-port", type=int, default=DEFAULT_SONIC_DEBUG_PORT)
    p.add_argument("--prompt", default=DEFAULT_TASK_PROMPT)
    p.add_argument("--no-bind-sonic", action="store_true", help="Dry-run mode without binding ZMQ :5556")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    vla_cfg = VLAServerEndpointConfig(
        vla_host=args.vla_host,
        vla_port=args.vla_port,
        use_ssh_tunnel=args.tunnel_mode,
        remote_user=args.remote_user,
        jump_host=args.jump_host,
        jump_user=args.jump_user,
    )
    bridge = RealRobotVLAClosedLoopBridge(
        orin_host=args.orin_host,
        orin_port=args.orin_port,
        sonic_cmd_port=args.sonic_cmd_port,
        sonic_debug_host=args.sonic_debug_host,
        sonic_debug_port=args.sonic_debug_port,
        vla_cfg=vla_cfg,
        task_prompt=args.prompt,
        bind_sonic_zmq=not bool(args.no_bind_sonic),
    )
    bridge.start()
    server = make_inference_http_server(bridge, host=args.host, port=args.port)

    def _shutdown(signum: int, _frame: Any) -> None:
        print(f"\n[VLA Inference] 收到信号 {signum}，正在安全关闭本机 VLA 桥接控制台...", flush=True)
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    print("=" * 80, flush=True)
    print("  G1 EDU U8 + Revo2 真机双 Action Expert VLA 闭环上机控制台已启动", flush=True)
    print(f"  本地可视化控制台 : http://{args.host}:{args.port}", flush=True)
    print(f"  远端 VLA 服务    : ws://{args.vla_host}:{args.vla_port} (tunnel={args.tunnel_mode})", flush=True)
    print(f"  本机 SONIC 桥接  : PUB tcp://*:{args.sonic_cmd_port} | SUB tcp://{args.sonic_debug_host}:{args.sonic_debug_port}", flush=True)
    print(f"  真机 Orin 三摄+手: http://{args.orin_host}:{args.orin_port}", flush=True)
    print("  ⚠️  初始状态固定为 DISARMED（零电机输出），请在网页按步骤：①站立就绪 -> ②启动 VLA", flush=True)
    print("=" * 80, flush=True)

    try:
        server.serve_forever()
    finally:
        server.server_close()
        bridge.stop()
        print("[VLA Inference] ✅ 已安全退出。", flush=True)


if __name__ == "__main__":
    main()

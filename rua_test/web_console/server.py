"""Offline RUA console and low-latency MJPEG proxy."""
import argparse
from http.client import HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import time
from urllib.error import HTTPError
from urllib.request import ProxyHandler, build_opener

import cv2
import numpy as np

from rua_test.agent_api import G1RuaRobot, dispatch_tool_call
from rua_test.agent_api.client import failure

INDEX = Path(__file__).with_name("static") / "index.html"
STREAMS = {f"/stream/{v}.mjpg": f"/cam/{v}.jpg" for v in ("head", "left_wrist", "right_wrist", "depth")}


def _offline_frame(width):
    frame = np.full((480, width, 3), (26, 19, 13), np.uint8)
    cv2.putText(frame, "Waiting for camera", (width // 2 - 145, 250),
                cv2.FONT_HERSHEY_SIMPLEX, .9, (198, 180, 162), 2, cv2.LINE_AA)
    return cv2.imencode(".jpg", frame)[1].tobytes()


def make_server(host="127.0.0.1", port=18800, daemon_url="http://127.0.0.1:18765"):
    robot = G1RuaRobot(daemon_url)
    telemetry = G1RuaRobot(daemon_url, timeout_s=1.)
    http = build_opener(ProxyHandler({}))
    offline = {width: _offline_frame(width) for width in (640, 848)}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _headers(self, mime, length=None, status=200):
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Frame-Options", "DENY")
            if length is not None:
                self.send_header("Content-Length", str(length))
            self.end_headers()

        def _json(self, obj, status=200):
            raw = json.dumps(obj, allow_nan=False).encode()
            self._headers("application/json", len(raw), status)
            self.wfile.write(raw)

        def _stream(self, path):
            # Pull only after the last write. Slow browsers skip frames instead of queuing them.
            self.connection.settimeout(2.)
            self._headers("multipart/x-mixed-replace; boundary=frame")
            while True:
                start = time.monotonic()
                jpeg = b""
                period = 1/24
                try:
                    with http.open(robot.daemon_url + path, timeout=1.) as response:
                        jpeg = response.read()
                except HTTPError as exc:
                    exc.close()
                except (OSError, HTTPException):
                    pass
                if not jpeg.startswith(b"\xff\xd8"):
                    # Replace the last image while reconnecting so it cannot look live.
                    jpeg = offline[640 if "wrist" in path else 848]
                    period = .5
                try:
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n"
                                     % len(jpeg) + jpeg + b"\r\n")
                except OSError:
                    return
                time.sleep(max(0., start + period - time.monotonic()))

        def do_GET(self):
            path = self.path.partition("?")[0]
            if path == "/":
                data = INDEX.read_bytes()
                self._headers("text/html; charset=utf-8", len(data))
                self.wfile.write(data)
            elif path in STREAMS:
                self._stream(STREAMS[path])
            elif path == "/api/status":
                reply = telemetry.get_robot_state()
                state = reply["result"]
                q = state.get("base_quat_wxyz")
                if q and len(q) == 4:
                    cosine = 1 - 2 * (q[1]**2 + q[2]**2)
                    state["base_tilt_deg"] = math.degrees(math.acos(max(-1., min(1., cosine))))
                self._json(state, 200 if reply["ok"] else 503)
            else:
                self.send_error(404)

        def do_POST(self):
            # Keep browser controls same-origin. The console has no authentication.
            origin = self.headers.get("Origin")
            if origin and origin != "http://" + self.headers.get("Host", ""):
                return self.send_error(403)
            if self.path == "/api/abort":
                return self._json(robot.abort())
            if self.path not in ("/api/click_3d", "/api/action"):
                return self.send_error(404)
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if self.headers.get_content_type() != "application/json" or not 0 < length <= 65536:
                    raise ValueError("Expected application/json, up to 64 KiB")
                body = json.loads(self.rfile.read(length))
                if not isinstance(body, dict):
                    raise ValueError("Expected a JSON object")
                if self.path == "/api/click_3d":
                    u, v = body.get("point_uv", [body.get("u"), body.get("v")])
                    if type(u) is not int or type(v) is not int or not (0 <= u < 848 and 0 <= v < 480):
                        raise ValueError("Expected native head pixel u, v")
                    reply = robot.locate_3d(point_uv=[u, v], save_preview=True, return_jpeg=True)
                else:
                    reply = dispatch_tool_call(robot, body.get("tool"), body.get("arguments", {}))
                self._json(reply)
            except (ValueError, TypeError) as exc:
                self._json(failure(self.path, "INVALID_ARGUMENT", exc), 400)

    return ThreadingHTTPServer((host, port), Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18800)
    parser.add_argument("--daemon-url", default="http://127.0.0.1:18765")
    args = parser.parse_args()
    with make_server(**vars(args)) as server:
        print(f"RUA console http://{args.host}:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()

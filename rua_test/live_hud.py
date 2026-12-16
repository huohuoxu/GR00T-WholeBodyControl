#!/usr/bin/env python3
"""Standalone OpenCV Multi-Camera & 10-Finger Tactile HUD Viewer (`live_hud.py`).

Use this if `rua_daemon.py` was started with `--no-hud` or if you closed the HUD window
with ESC and want to reopen it at any time without restarting `rua_daemon.py`.
"""

from __future__ import annotations

import argparse
import time
import urllib.request

import cv2
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description="OpenCV Live Multi-View HUD for RUA")
    parser.add_argument("--daemon-url", type=str, default="http://127.0.0.1:18765")
    parser.add_argument("--fps", type=float, default=15.0)
    args = parser.parse_args()

    win = "G1 EDU U8 - RUA Live Multi-Camera & Tactile HUD"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 1280, 1040)
    dt = 1.0 / max(args.fps, 1.0)
    url = f"{args.daemon_url.rstrip('/')}/hud_frame.jpg"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    print(f"[RUA Live HUD] Streaming from {url} (press 'q' or ESC to close window)")
    while True:
        t0 = time.time()
        try:
            with opener.open(url, timeout=1.5) as resp:
                buf = np.frombuffer(resp.read(), dtype=np.uint8)
            img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if img is not None:
                cv2.imshow(win, img)
        except Exception as exc:
            canvas = np.zeros((480, 800, 3), dtype=np.uint8)
            cv2.putText(canvas, f"Waiting for rua_daemon ({exc})...", (30, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (100, 180, 255), 2)
            cv2.imshow(win, canvas)

        key = cv2.waitKey(max(1, int((dt - (time.time() - t0)) * 1000))) & 0xFF
        if key in (27, ord("q")):
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

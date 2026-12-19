"""Read-only Orin camera and hand acceptance probe. All times except device timestamps are client-side."""
import argparse
import base64
import http.client
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from statistics import median
from urllib.parse import urlsplit

import cv2
import numpy as np


RGB = {"head": "ego_view_jpg_b64", "left_wrist": "left_wrist_jpg_b64", "right_wrist": "right_wrist_jpg_b64"}
CLOCKS = ("head_seq", "head_rgb_timestamp_us", "head_depth_timestamp_us")
HEAD_HW = (480, 848)
WRIST_HW = (480, 640)
now = time.monotonic


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


@contextmanager
def get(base, path):
    # Direct socket, no proxy handling or redirects. Server streams close with the response.
    conn = http.client.HTTPConnection(base.hostname, base.port, timeout=4)
    try:
        conn.request("GET", base.path.rstrip("/") + path, headers={"Connection": "close"})
        with conn.getresponse() as response:
            check(response.status == 200, f"{path} HTTP {response.status}")
            yield response
    finally:
        conn.close()


def payload(base, path):
    with get(base, path) as r:
        data = json.loads(r.read(8 << 20))
    check(data.get("ok", True) is True, f"{path}: {data.get('error', 'not ok')}")
    return data


def inspect(base, out):
    health = payload(base, "/health")
    state = payload(base, "/hand/state")
    cams = health["cameras"]
    out["hands"] = health["hands"]
    out["tactile_loop_hz"] = state["tactile_loop_hz"]
    check(cams.get("head_source") == "gemini335", "not Gemini 335")
    check(cams.get("head_depth_aligned_to") == "rectified_color" and cams.get("head_depth_unit") == "mm",
          "expected millimetre depth registered to rectified RGB")
    out["stages"] = {}
    for side in ("left", "right"):
        status = state["primitive_status"][side]
        out["stages"][side] = [status["stage"], status["armed"]]
    check(all(stage == "DISARMED" and armed is False for stage, armed in out["stages"].values()),
          "hands not DISARMED")
    out["tags"] = [cams[f"{k}_tag"] for k in ("head_stream", "left_wrist", "right_wrist")]
    out["ages_sec"] = cams["ages_sec"]
    for k in ("head_rgb", "head_depth", "left_wrist", "right_wrist"):
        check(cams[f"{k}_ready"] is True and 0 <= cams["ages_sec"][k] < 1.5, f"{k} missing/stale")


def decode(name, raw, size):
    depth = name == "depth"
    magic = b"\x89PNG\r\n\x1a\n" if depth else b"\xff\xd8"
    check(raw.startswith(magic) and (depth or raw.endswith(b"\xff\xd9")), f"{name}: bad encoding")
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
    check(img is not None, f"{name}: decode failed")
    shape = size if depth else (*size, 3)
    dtype = np.uint16 if depth else np.uint8
    check(img.shape == shape and img.dtype == dtype, f"{name}: {img.shape} {img.dtype}")
    return img


def stream(base, start, seconds, name, out):
    size = HEAD_HW if name == "head" else (240, 320)
    last = None
    last_at = start
    out.update(wh=list(size[::-1]), n=0, repeats=0, min_mean_u8=255, max_gap_ms=0)
    with get(base, f"/cameras/{name}.mjpg") as r:
        check(r.headers.get_content_type() == "multipart/x-mixed-replace", "not multipart MJPEG")
        boundary = b"--" + r.headers.get_boundary().encode("ascii")
        while now() < start + seconds:
            check(r.readline(256).strip() == boundary, "missing boundary / unexpected EOF")
            headers = http.client.parse_headers(r)
            length = int(headers["Content-Length"])
            check(headers.get_content_type() == "image/jpeg" and 0 < length <= 2 << 20, "bad part headers")
            raw = r.read(length)
            at = now()
            check(len(raw) == length and r.read(2) == b"\r\n", "truncated frame")
            frame = decode(name, raw, size)
            out["n"] += 1
            out["repeats"] += int(np.array_equal(last, frame))
            out["min_mean_u8"] = min(out["min_mean_u8"], round(float(frame.mean()), 2))
            out["max_gap_ms"] = max(out["max_gap_ms"], round(1000 * (at - last_at), 1))
            out["fps"] = round(out["n"] / (at - start), 2)
            last, last_at = frame, at
    check(out["min_mean_u8"] > 6, "black or abnormally dark frame")
    check(out["n"] - out["repeats"] > 1, "no changing frames")
    check(out["max_gap_ms"] < 1500, "stream gap >= 1.5s")


def snapshots(base, start, seconds, out):
    prev = {}
    clocks = None
    zero, centers = [], []
    keys = {**RGB, "depth": "ego_depth_png_b64"}
    out.update(n=0, head_rgbd_wh=list(HEAD_HW[::-1]), wrist_wh=list(WRIST_HW[::-1]),
               depth="uint16-mm", repeats=dict.fromkeys(keys, 0), max_skew_us=0)
    due = start
    while due < start + seconds:
        time.sleep(max(0, due - now()))
        data = payload(base, "/cameras/snapshot")
        current = [data[k] for k in CLOCKS]
        check(all(type(x) in (int, float) and x > 0 and math.isfinite(x) for x in current)
              and type(current[0]) is int, f"invalid seq/rgb_us/depth_us {current}")
        if clocks:
            check(all(a > b for a, b in zip(current, clocks)), f"not increasing {clocks} -> {current}")
        else:
            out["first_seq_rgb_us_depth_us"] = current
        out["last_seq_rgb_us_depth_us"] = clocks = current
        skew = abs(current[1] - current[2])
        out["max_skew_us"] = max(out["max_skew_us"], skew)
        check(skew <= 20000, f"RGB-D skew {skew} us")
        for name, key in keys.items():
            size = HEAD_HW if name in ("head", "depth") else WRIST_HW
            img = decode(name, base64.b64decode(data[key], validate=True), size)
            check(img.any(), f"{name}: all zero")
            out["repeats"][name] += int(np.array_equal(img, prev.get(name)))
            prev[name] = img
        d = prev["depth"]
        zero.append(1 - np.count_nonzero(d) / d.size)
        y, x = d.shape[0] // 2, d.shape[1] // 2
        roi = d[y-16:y+16, x-16:x+16]
        if roi.any():
            centers.append(float(np.median(roi[roi > 0])))
        out["n"] += 1
        due = max(due + 0.5, now())
    out.update(zero_frac_min_med_max=[round(x, 4) for x in (min(zero), median(zero), max(zero))],
               center32_valid_n=len(centers), center32_median_mm=median(centers) if centers else None)
    check(out["n"] >= 2, "too few snapshots to compare")
    for name, count in out["repeats"].items():
        check(count < out["n"] - 1, f"{name}: identical throughout")


def probe(url, seconds):
    result = {"ok": False, "seconds": seconds}
    errors = {}
    base = urlsplit(url)
    check(base.scheme == "http" and base.hostname and not base.query and not base.fragment, "expected HTTP base URL")
    check(math.isfinite(seconds) and seconds > 0.5, "--seconds must exceed 0.5 for two snapshots")

    def run(name, fn, *args):
        out = result[name] = {}
        try:
            fn(base, *args, out)
        except Exception as exc:
            errors[name] = f"{type(exc).__name__}: {exc}"[:250]

    run("before", inspect)
    if not errors:
        with ThreadPoolExecutor(max_workers=4) as pool:
            start = now()
            for name in RGB:
                pool.submit(run, name, stream, start, seconds, name)
            pool.submit(run, "snapshot", snapshots, start, seconds)
        run("after", inspect)
    if errors:
        result["errors"] = errors
    result["ok"] = not errors
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", default="http://192.168.123.164:8765")
    p.add_argument("--seconds", default=20, type=float)
    args = p.parse_args()
    try:
        report = probe(args.base, args.seconds)
    except Exception as exc:
        report = {"ok": False, "error": str(exc)}
    print(json.dumps(report, separators=(",", ":")))
    raise SystemExit(0 if report["ok"] else 1)

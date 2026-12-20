"""Run with python -m rua_test.tests.benchmark_perception [--device cpu]."""
import argparse
import os
import subprocess
import threading
import time

import cv2
import numpy as np

from rua_test.skills.perception_3d import TabletopPerception
from rua_test.tests.perception_scene import config, errors_mm, render_scene


def process_mib():
    listing = subprocess.check_output([
        "nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"
    ], text=True)
    return sum(int(memory) for pid, memory in (line.split(",") for line in listing.splitlines())
               if int(pid) == os.getpid())


def check_scene(skill, scene, backend):
    frames, state, truth = scene
    for name, target in truth.items():
        result = skill.locate_3d(frames, state, point_uv=target["point"], backend=backend)
        if not result["ok"] or result["backend_used"] != backend:
            raise RuntimeError(result)
        obj = result["object_3d"]
        err = errors_mm(obj, target)
        print(name, backend, "errors (mm)", {k: round(v, 4) for k, v in err.items()},
              "extent (m)", np.round(obj["extent_xyz_m"], 5), "table Z", round(obj["table_z_m"], 6),
              "walk", obj["reachability"]["suggested_walk"])
        if err["table"] >= 10 or max(err["center"], err["front"]) >= 20 or err["extent"] >= 25:
            raise RuntimeError("Accuracy budget exceeded")
        if obj["recommended_primitive"] != target["primitive"]:
            raise RuntimeError(obj)


def benchmark(device, runs):
    if device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    cuda = device == "cuda"
    print("torch", torch.__version__, "CUDA available", torch.cuda.is_available())
    if cuda and not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable. Cannot certify latency or VRAM.")
    cfg = config()
    cfg["perception"]["sam2_device"] = device
    single = render_scene()
    multi = render_scene(multi=True)
    frames, state, truth = single
    skill = TabletopPerception(cfg, "sim", isolated=True)
    geo, sam = skill.geometry, skill.segmenter
    depth = frames["ego_depth_mm"]
    projection = geo.kin.head_projection(depth.shape, state["body_q"], state["base_quat"], "sim")
    plane_ms = []
    for _ in range(100):
        start = time.perf_counter()
        plane = geo.estimate_table_plane(depth, projection)
        plane_ms.append(1000 * (time.perf_counter() - start))
    print("plane", plane, "ms median/p95/max", np.percentile(plane_ms, [50, 95, 100]))
    if cuda:
        before = process_mib()
    check_scene(skill, single, "depth_flood")
    check_scene(skill, multi, "depth_flood")
    print("fallback CUDA initialized", torch.cuda.is_initialized(), "allocated/reserved bytes",
          torch.cuda.memory_allocated(), torch.cuda.memory_reserved())
    if cuda:
        print("nvidia-smi fallback delta MiB", process_mib() - before)
        if process_mib() != before:
            raise RuntimeError("Unexpected GPU memory usage by fallback")
        baseline = np.array([torch.cuda.memory_allocated(), torch.cuda.memory_reserved()])
        print("before load: nvidia-smi MiB", before, "allocated/reserved bytes", baseline)
        torch.cuda.reset_peak_memory_stats()
    if not sam.load():
        raise RuntimeError(sam.status)
    print(sam.status, sum(p.numel() for p in sam.predictor.model.parameters()), "parameters")
    stop = threading.Event()
    samples = []
    if cuda:
        torch.cuda.synchronize()
        samples.append(process_mib())
        print("after load: nvidia-smi MiB", samples[0], "allocated/reserved bytes",
              torch.cuda.memory_allocated(), torch.cuda.memory_reserved())

        def monitor():
            while not stop.wait(.01):
                samples.append(process_mib())

        thread = threading.Thread(target=monitor, daemon=True)
        thread.start()
    times = []
    try:
        for i in range(3 + runs):
            start = time.perf_counter()
            result = skill.locate_3d(frames, state, point_uv=truth["cardboard_box_geom"]["point"],
                                     backend="sam2_tiny")
            if cuda:
                torch.cuda.synchronize()
            if not result["ok"] or result["backend_used"] != "sam2_tiny":
                raise RuntimeError(result)
            if i >= 3:
                times.append((result["latency_ms"], (time.perf_counter() - start) * 1000))
        check_scene(skill, single, "sam2_tiny")
        check_scene(skill, multi, "sam2_tiny")
    finally:
        stop.set()
        if cuda:
            thread.join()
    stats = np.percentile(times, [50, 95, 100], axis=0)
    print(runs, "warm frames, median/p95/max ms: segmentation and full locate_3d\n", stats)
    if cuda:
        peak = np.array([torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()])
        samples.append(process_mib())
        print("peak allocated/reserved bytes", peak, "delta MiB", (peak - baseline) / 2**20)
        print("nvidia-smi sampled peak MiB", max(samples), "delta MiB", max(samples) - before)
        if max(samples) == 0 or max(samples) - before > 800 or max(peak - baseline) > 800 * 2**20:
            raise RuntimeError("VRAM budget exceeded or unavailable")
        if stats[-1, 0] > 150:
            raise RuntimeError("Segmentation latency budget exceeded")
    sam.unload()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--runs", type=int, default=20)
    args = parser.parse_args()
    benchmark(args.device, args.runs)

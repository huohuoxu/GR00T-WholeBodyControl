"""A single lazy spawned process owns the model, FK state and CUDA context."""
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
import multiprocessing
import threading

import cv2

from .perception_3d import TabletopPerception


def _initialize(cfg, mode, runtime):
    global _skill
    cv2.setNumThreads(1)
    _skill = TabletopPerception(cfg, mode, runtime, isolated=True)


def _locate(frames, state, request):
    return _skill.locate_3d(frames, state, **request)


class PerceptionWorker:
    def __init__(self, cfg, mode, runtime):
        self.args = cfg, mode, runtime
        self.pool = None
        self.lock = threading.Lock()

    def locate(self, frames, state, request):
        # Send only the captured head image, depth, calibration and pose across processes.
        intrinsics = frames.get("head_intrinsics")
        head = {k: frames.get(k) for k in ("ego_view_bgr", "ego_depth_mm")}
        head["head_intrinsics"] = dict(intrinsics) if intrinsics is not None else None
        pose = {k: state[k] for k in ("body_q", "base_quat")}
        with self.lock:
            if self.pool is None:
                self.pool = ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn"),
                                               initializer=_initialize, initargs=self.args)
            try:
                return self.pool.submit(_locate, head, pose, request).result()
            except BrokenProcessPool:
                self.pool.shutdown(wait=False)
                self.pool = None
                return {"ok": False, "error": "Perception worker exited. Retry with backend=fallback"}
            except TypeError as exc:
                return {"ok": False, "error": str(exc)}

    def unload(self):
        with self.lock:
            if self.pool is not None:
                self.pool.shutdown()
                self.pool = None

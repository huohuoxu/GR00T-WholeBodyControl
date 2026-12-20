"""Head RGB-D and HTTP regressions, independent of CUDA and the optional SAM install."""
import base64
from http.server import ThreadingHTTPServer
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from rua_test.rua_cli import call_daemon
from rua_test.rua_daemon import RuaControllerDaemon, make_http_handler
from rua_test.skills.perception_3d import (
    SegmenterBackend, TabletopPerception, TEXT_ERROR, _fit_plane, _reach, _recommend,
)
from rua_test.skills.perception_worker import PerceptionWorker
from rua_test.tests.perception_scene import config, errors_mm, render_scene


class TestPerception(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frames, cls.state, cls.truth = render_scene(multi=True)
        cls.skill = TabletopPerception(config(), "sim")

    def locate(self, **kwargs):
        return self.skill.locate_3d(self.frames, self.state, backend="fallback", **kwargs)

    def test_tabletop(self):
        for name, target in self.truth.items():
            with self.subTest(name=name):
                result = self.locate(point_uv=target["point"])
                self.assertTrue(result["ok"], result)
                self.assertEqual(result["backend_used"], "depth_flood")
                obj = result["object_3d"]
                err = errors_mm(obj, target)
                self.assertLess(err["table"], 10)
                self.assertLess(max(err["center"], err["front"]), 20)
                self.assertLess(err["extent"], 25)
                self.assertEqual(obj["recommended_primitive"], target["primitive"])
                self.assertAlmostEqual(obj["height_above_table_m"], target["extent"][2], delta=.01)
                reach = obj["reachability"]
                self.assertFalse(reach["reachable_left"] or reach["reachable_right"])
                walk = reach["suggested_walk"]
                self.assertAlmostEqual(target["center"][0] - walk["dx_m"], .36, delta=.02)
                self.assertAlmostEqual(target["center"][1] - walk["dy_m"],
                                       np.sign(target["center"][1]) * .16, delta=.02)

    def test_smaller_grid_and_prompts(self):
        frames, state, truth = render_scene(width=640)
        for prompt in (dict(text_prompt="cardboard box"), dict(text_prompt="brown"),
                       dict(bbox_xyxy=[230, 90, 410, 290]), dict(point_uv=[320, 185])):
            result = self.skill.locate_3d(frames, state, backend="fallback", **prompt)
            self.assertTrue(result["ok"], result)
            err = errors_mm(result["object_3d"], truth["cardboard_box_geom"])
            self.assertLess(err["center"], 20)
        self.assertEqual(self.locate(text_prompt="red")["object_3d"]["recommended_primitive"], "p2")
        self.assertEqual(self.locate(text_prompt="coffee mug")["error"], TEXT_ERROR)

    def test_invalid_depth_and_prompts(self):
        for depth in (None, np.zeros((480, 848), np.uint16), np.full((480, 848), 3000, np.uint16),
                      np.ones((480, 848), np.float32)):
            frames = dict(self.frames, ego_depth_mm=depth)
            result = self.skill.locate_3d(frames, self.state, point_uv=[424, 185], backend="fallback")
            self.assertFalse(result["ok"])
            self.assertIn("DEPTH", result["error"])
        for prompt in ({}, dict(point_uv=[-1, 0]), dict(bbox_xyxy=[100, 2, 5, 40])):
            self.assertFalse(self.locate(**prompt)["ok"])

    def test_no_torch_required(self):
        s = SegmenterBackend({"sam2_checkpoint": "/missing/weights.pt"})
        with patch.dict(sys.modules, {"torch": None}):
            for backend in ("fallback", "auto", "sam2_tiny"):
                mask, score, used, _ = s.segment(self.frames["ego_view_bgr"], self.frames["ego_depth_mm"],
                                                  point_uv=(424, 185), backend=backend)
                self.assertEqual(used, "depth_flood")
                self.assertEqual(mask.dtype, bool)
                self.assertTrue(mask[185, 424])
                self.assertIsNone(s.predictor)
            self.assertIn("missing/weights.pt", s.status)

    def test_live_intrinsics_and_outliers(self):
        geo = self.skill.geometry
        depth = np.full((480, 640), 800, dtype=np.uint16)
        mask = np.zeros_like(depth, dtype=bool)
        mask[200:251, 300:351] = True
        depth[207:244, 307:311] = 1800
        pose = (np.zeros(29), [.98, .04, .05, .18])
        live = dict(fx=510, fy=500, cx=325, cy=225, width=640, height=480)
        proj = geo.kin.head_projection(depth.shape, *pose, "real", live)
        self.assertEqual(proj[0], (510, 500, 325, 225))
        cloud = geo.mask_to_cloud(mask, depth, proj)
        self.assertEqual(len(cloud), 47**2 - 37*4)
        self.assertTrue(np.allclose((cloud - proj[2]) @ proj[1][:, 2], .8))
        pixel = geo.kin.pixel_to_3d(325, 225, depth, *pose, "real", live)
        np.testing.assert_allclose(pixel["xyz_pelvis_m"], proj[2] + .8 * proj[1][:, 2], atol=.0001)
        for width in (640, 848):
            intr = geo.kin.head_projection((480, width), *pose, "real")[0]
            self.assertEqual(intr[2], geo.kin.head_intrinsics[f"{width}x480"]["cx"])

    def test_plane_orientation(self):
        xy = np.random.default_rng(10).uniform(-.4, .4, (200, 2))
        self.assertIsNone(_fit_plane(np.column_stack((xy, xy[:, 0]))))
        points = np.column_stack((xy, .1 * xy[:, 0] - .12))
        points[:50, 2] += .2
        plane = _fit_plane(points)
        self.assertAlmostEqual(plane["table_z_m"], -.12)
        self.assertAlmostEqual(plane["inlier_ratio"], .75)
        self.assertGreater(plane["table_normal"][2], .98)

    def test_workspace_and_primitive(self):
        ws = self.skill.geometry.workspace
        for side, y in (("left", .16), ("right", -.16)):
            reach = _reach([.36, y, .1], ws, False)
            self.assertTrue(reach["reachable_" + side])
            self.assertEqual(reach["preferred_arm"], side)
            self.assertIsNone(reach["suggested_walk"])
        self.assertFalse(_reach([.32, 0, -.3], ws, False)["height_in_workspace"])
        for shape, primitive in [([.03]*3, "p3"), ([.08, .04, .01], "p4"), ([.12, .1, .08], "p6")]:
            self.assertEqual(_recommend(shape)[0], primitive)

    def test_http_worker(self):
        with tempfile.TemporaryDirectory() as tmp:
            daemon = RuaControllerDaemon.__new__(RuaControllerDaemon)
            daemon.cameras = Mock()
            daemon.cameras.get_latest.return_value = self.frames
            daemon.sonic = Mock()
            daemon.sonic.get_robot_state.return_value = self.state
            daemon.perception = PerceptionWorker(config(), "sim", tmp)
            self.addCleanup(daemon.perception.unload)
            self.assertIsNone(daemon.perception.pool)
            daemon._lock = threading.Lock()
            with ThreadingHTTPServer(("127.0.0.1", 0), make_http_handler(daemon)) as server:
                url = f"http://127.0.0.1:{server.server_port}"
                threading.Thread(target=server.serve_forever, daemon=True).start()
                try:
                    body = dict(backend="fallback", point_uv=[424, 185])
                    with daemon._lock:
                        result = call_daemon(url, "/locate_3d", body)
                    self.assertTrue(result["ok"], result)
                    self.assertNotIn("preview_path", result)
                    result = call_daemon(url, "/segment_preview", dict(body, return_jpeg=True))
                    self.assertTrue(result["ok"], result)
                    self.assertEqual(Path(result["preview_path"]).parent, Path(tmp))
                    self.assertEqual(cv2.imread(result["preview_path"]).shape, (480, 848, 3))
                    self.assertTrue(base64.b64decode(result["jpeg_b64"]).startswith(b"\xff\xd8"))
                    self.assertTrue(call_daemon(url, "/perception/unload", {})["ok"])
                    self.assertIsNone(daemon.perception.pool)
                finally:
                    server.shutdown()

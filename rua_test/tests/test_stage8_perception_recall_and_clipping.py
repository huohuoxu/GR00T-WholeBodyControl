"""Head RGB-D recall, prompt resolution and clipped object geometry."""
import unittest
from unittest.mock import Mock

import mujoco as mj
import numpy as np

from rua_test.core.kinematics_ik import BODY_JOINT_NAMES_29, DEFAULT_MJCF_PATH
from rua_test.core.sonic_zmq_bridge import DEFAULT_UPPER17_MUJOCO
from rua_test.rua_daemon import RuaControllerDaemon
from rua_test.skills.perception_3d import SegmenterBackend, TabletopPerception, _color_box
from rua_test.tests.perception_scene import config


class TestPerceptionRecallAndClipping(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.skill = TabletopPerception(config(), "sim")
        cls.daemon = RuaControllerDaemon.__new__(RuaControllerDaemon)
        cls.daemon.mode = "sim"
        cls.daemon.kin = cls.skill.geometry.kin
        scene = DEFAULT_MJCF_PATH.with_name("scene_g1_edu_u8_rua_bench.xml")
        cls.model = mj.MjModel.from_xml_path(str(scene))
        cls.state = dict(body_q=np.r_[np.zeros(12), DEFAULT_UPPER17_MUJOCO], base_quat=[1., 0., 0., 0.])

    def render_bench(self, pelvis_x):
        data = mj.MjData(self.model)
        data.qpos[0] = pelvis_x
        for name, angle in zip(BODY_JOINT_NAMES_29, self.state["body_q"]):
            data.joint(name).qpos[0] = angle
        mj.mj_forward(self.model, data)
        with mj.Renderer(self.model, height=480, width=848) as renderer:
            renderer.update_scene(data, camera="head_camera")
            image = renderer.render()[:, :, ::-1].copy()
            renderer.enable_depth_rendering()
            depth = np.round(renderer.render() * 1000).clip(0, 65535).astype(np.uint16)
            renderer.enable_segmentation_rendering()
            segmentation = renderer.render()
        geom_pixels = segmentation[:, :, 1] == mj.mjtObj.mjOBJ_GEOM
        body_ids = np.full(depth.shape, -1, dtype=int)
        body_ids[geom_pixels] = self.model.geom_bodyid[segmentation[:, :, 0][geom_pixels]]
        return dict(ego_view_bgr=image, ego_depth_mm=depth), data, body_ids

    def test_bench_color_recall_and_yellow_tripod(self):
        targets = dict(blue="target_bottle", green="target_cup", red="target_apple",
                       yellow="target_block", purple="target_tray")
        for pelvis_x in (0., .12):
            with self.subTest(pelvis_x=pelvis_x):
                frames, data, body_ids = self.render_bench(pelvis_x)
                detections = self.daemon.detect_color_blobs_3d(
                    frames["ego_view_bgr"], frames["ego_depth_mm"], self.state)
                matches = set()
                block = data.body("target_block")
                for detection in detections:
                    col, row = detection["pixel_uv"]
                    color = detection["color"]
                    if color in targets and body_ids[row, col] == self.model.body(targets[color]).id:
                        matches.add(color)
                    if color == "cardboard":
                        # Verify cardboard detections never center on or claim the yellow block.
                        self.assertNotEqual(body_ids[row, col], block.id)
                self.assertEqual(matches, set(targets))
                result = self.skill.locate_3d(frames, self.state, text_prompt="yellow", backend="fallback")
                self.assertTrue(result["ok"], result)
                obj = result["object_3d"]
                np.testing.assert_allclose(obj["center_xyz_m"], block.xpos - data.qpos[:3], atol=.012)
                self.assertEqual(obj["recommended_primitive"], "p3")

    def test_clipped_bottle_recovers_height(self):
        frames, data, body_ids = self.render_bench(.23)
        bottle = data.body("target_bottle")
        rows, _ = np.nonzero(body_ids == bottle.id)
        self.assertGreaterEqual(rows.max(), 477)
        result = self.skill.locate_3d(frames, self.state, text_prompt="blue", backend="fallback")
        self.assertTrue(result["ok"], result)
        self.assertGreaterEqual(result["bbox_xyxy"][3], 477)
        obj = result["object_3d"]
        self.assertTrue(.16 <= obj["extent_xyz_m"][2] <= .21, obj)
        self.assertAlmostEqual(obj["center_xyz_m"][2], bottle.xpos[2] - data.qpos[2], delta=.012)
        self.assertIn("bottom_border_clamped", obj["center_assumptions"])

    def test_both_vertical_borders_clipped(self):
        depth = np.full((480, 848), 600, np.uint16)
        mask = np.zeros_like(depth, dtype=bool)
        mask[:, 400:440] = True
        projection = self.daemon.kin.head_projection(depth.shape, self.state["body_q"],
                                                     self.state["base_quat"], "sim")
        with self.assertRaisesRegex(ValueError, "OBJECT_VERTICAL_SPAN_CLIPPED"):
            self.skill.geometry.estimate(mask, depth, projection)

    def test_text_detector_priority_and_color_fallback(self):
        image = np.zeros((40, 60, 3), np.uint8)
        image[5:20, 5:20] = (0, 255, 255)
        depth = np.full(image.shape[:2], 800, np.uint16)
        detector = Mock(side_effect=[(30, 10, 45, 25), None])
        segmenter = SegmenterBackend({"backend": "fallback"}, text_detector=detector)
        mask, *_ = segmenter.segment(image, depth, text_prompt="yellow")
        detector.assert_called_once_with(image, "yellow")
        self.assertTrue(mask[15, 35])
        self.assertFalse(mask[10, 10])
        mask, *_ = segmenter.segment(image, depth, text_prompt="yellow")
        self.assertTrue(mask[10, 10])
        self.assertFalse(mask[15, 35])

    def test_foreground_excludes_orange_distractor(self):
        image = np.zeros((40, 60, 3), np.uint8)
        image[5:25, 5:25] = image[10:20, 40:50] = (0, 128, 255)
        foreground = np.zeros(image.shape[:2], dtype=bool)
        foreground[:, 30:] = True
        self.assertEqual(_color_box(image, "orange", foreground), (40, 10, 49, 19))
        foreground[:] = False
        with self.assertRaisesRegex(ValueError, "NO_COLOR_MATCH"):
            _color_box(image, "orange", foreground)

    def test_small_contour_requires_valid_far_depth(self):
        image = np.zeros((48, 64, 3), np.uint8)
        image[20:29, 25:36] = (0, 255, 255)
        for depth_mm in (701, 700, 500, 0, None):
            with self.subTest(depth_mm=depth_mm):
                depth = None if depth_mm is None else np.full(image.shape[:2], depth_mm, np.uint16)
                detections = self.daemon.detect_color_blobs_3d(image, depth, self.state)
                if depth_mm == 701:
                    detection, = detections
                    self.assertEqual(detection["area_px"], 80.)
                    self.assertEqual(detection["depth_m"], .701)
                else:
                    self.assertEqual(detections, [])

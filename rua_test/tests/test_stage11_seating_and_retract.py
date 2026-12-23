"""Stage 11 reach, side-grasp seating and release geometry."""
from contextlib import nullcontext
import unittest
from unittest.mock import Mock

import numpy as np
from scipy.spatial.transform import Rotation

from rua_test.skills.manipulation import ManipulationSkills, _palm_base_rotation
from rua_test.skills.tactile_verify import _seating_ok
from rua_test.tests.perception_scene import config
from rua_test.tests.test_stage3_hand_and_verify import simulated_clock
from rua_test.tests.test_stage6_place_on import BOTTLE


def hand(code, touch, pos):
    return dict(primitive_status={"left": dict(primitive=code, stage="FORCE_HOLD")},
                left_touch_net=touch, left_pos_1000=pos)


class TestSeating(unittest.TestCase):
    def setUp(self):
        d = self.d = ManipulationSkills()
        d.cfg = config()
        d.safety = d.cfg["safety"]
        d._state = Mock(return_value={})
        d._hand_call = lambda method, *args, **kwargs: method(*args, **kwargs)
        d.hands = Mock()
        d._along = Mock()

    def verify(self, code, touch, pos, diameter, seated):
        self.d.hands.get_state.return_value = hand(code, touch, pos)
        sample = self.d._contact_sample("left", code)
        self.assertEqual(_seating_ok(sample, diameter), seated)
        result = self.d.verify_grasp("left", code, test_lift_m=0., hold_check_s=0.,
                                     obj_diameter_m=diameter)
        self.assertEqual(result["ok"], seated, result)
        self.assertEqual(result["verdict"], "GRASPED" if seated else "PARTIAL_CONTACT")
        self.assertEqual(result["recovery_hint"], "NONE" if seated else "RETRY_NUDGE_CLOSER")

    def test_rejects_pinky_only_unopposed_and_shallow_contacts(self):
        for code in ("cylinder_power", "soft_adaptive"):
            with self.subTest(code=code):
                self.verify(code, [20, 0, 0, 0, 20], [300] * 6, .045, False)
                self.verify(code, [0, 20, 20, 0, 0], [300] * 6, .056, False)
                # A low reading on an untouched finger or on the pinky cannot rescue the index.
                self.verify(code, [20, 20, 0, 0, 20], [300, 860, 561, 300, 300, 300], .056, False)
                self.d.verify_grasp("left", code, hold_check_s=0., obj_diameter_m=.056)
                self.d._along.assert_not_called()

    def test_contacted_primary_position_mapping_and_boundary(self):
        for code in ("p1", "p6"):
            for finger in (1, 2, 3):
                with self.subTest(code=code, finger=finger):
                    touch = [20, 0, 0, 0, 0]
                    touch[finger] = 20
                    pos = [300, 860, 700, 700, 700, 700]
                    pos[finger + 1] = 560
                    self.verify(code, touch, pos, .045, True)
            self.verify(code, [20, 20, 20, 0, 0], [300, 860, 610, 550, 700, 700], .056, True)

    def test_skips_unavailable_geometry_positions_and_other_primitives(self):
        touch = [20, 0, 0, 0, 20]
        for diameter in (None, .0449):
            self.verify("p1", touch, [700] * 6, diameter, True)
        self.verify("p6", touch, [], .056, True)
        self.verify("p2", touch, [700] * 6, .056, True)
        for pos in (None, [700] * 5):
            self.assertTrue(_seating_ok(dict(primitive="p1", pos_1000=pos, contacts=touch), .056))


class TestReachAndRetract(unittest.TestCase):
    def setUp(self):
        d = self.d = ManipulationSkills()
        d.cfg = config()
        d.safety = d.cfg["safety"]
        d._state = Mock(return_value=dict(index=1))
        d.kin = Mock()
        d.kin.guard_hand_approach.side_effect = lambda *args: nullcontext()
        d._open_hand = Mock(return_value=dict(ok=True))
        d._pre_shape = Mock(return_value=dict(ok=True))
        d._hand_call = lambda method, *args, **kwargs: method(*args, **kwargs)
        d.hands = Mock()
        d.hands.set_primitive.return_value = dict(ok=True)
        d.hands.get_state.return_value = hand("p1", [20, 20, 0, 0, 0], [350] * 6)
        d.wrist_align = Mock(return_value=dict(ok=True))
        d._wait_settled = Mock(return_value=dict(ok=True))
        self.xyz, self.rot = np.array([.26, .16, .06]), np.eye(3)
        self.offset = np.zeros(3)
        d._palm = lambda side: (self.xyz + self.offset, self.rot)
        d._commanded_palm = lambda side: (self.xyz.copy(), self.rot)

        def move(side, xyz, target_rot, **kwargs):
            self.xyz, self.rot = np.array(xyz), np.array(target_rot)
            return dict(ok=True, clamped_xyz=self.xyz.tolist())

        d.move_arm = Mock(side_effect=move)

    def pick(self, *, trim=False, align=False):
        with simulated_clock(self.d):
            return self.d.pick_object("left", BOTTLE, "p1", enable_fk_trim=trim,
                                      enable_wrist_align=align, enable_relocalize=False)

    def test_shortfall_stops_before_close(self):
        for offset in ([.016, -.016, 0], [0, 0, -.019], [0, 0, .019]):
            with self.subTest(offset=offset):
                self.offset = np.array(offset)
                result = self.pick()
                self.assertEqual(result["failed_stage"], "approach")
                self.assertIn("APPROACH_TRACKING_SHORTFALL", result["error"])
                failed = result["stages"][-1]["result"]
                self.assertEqual(failed["error_code"], "APPROACH_TRACKING_SHORTFALL")
                np.testing.assert_allclose(failed["palm_err_m"], -self.offset)
                self.d.hands.set_primitive.assert_not_called()

    def test_gate_uses_post_trim_position(self):
        def trim(*args, **kwargs):
            self.offset = np.array([.015, .015, .017])
            return dict(ok=True)

        self.offset = np.array([.04, 0, 0])
        self.d._fk_trim = trim
        self.assertTrue(self.pick(trim=True)["ok"])

    def test_successful_trim_with_excess_residual_still_blocks_close(self):
        self.offset = np.array([.023, 0, 0])
        self.d._fk_trim = Mock(return_value=dict(ok=True, applied=True))
        result = self.pick(trim=True)
        self.assertEqual(result["failed_stage"], "approach")
        self.assertIn("APPROACH_TRACKING_SHORTFALL", result["error"])
        self.d.hands.set_primitive.assert_not_called()

    def test_non_live_pose_skips_gate(self):
        self.d._state.return_value = {}
        self.offset = np.array([.04, 0, 0])
        self.assertTrue(self.pick()["ok"])

    def test_wrist_alignment_skips_gate_and_records_grasp_rotation_before_lift(self):
        self.offset = np.array([0, 0, .04])
        grasp_rot = Rotation.from_euler("z", .41).as_matrix()

        def align(*args, **kwargs):
            self.rot = grasp_rot
            return dict(ok=True)

        self.d.wrist_align = align
        result = self.pick(align=True)
        self.assertTrue(result["ok"], result)
        held = self.d._get_arm_state("left")["object_info"]
        plan = result["plan"]
        offset = np.subtract(plan["pre_grasp_xyz"], plan["grasp_xyz"])
        direction = held["backoff_dir_palm_local"]
        self.assertAlmostEqual(np.linalg.norm(direction), 1.)
        np.testing.assert_allclose(_palm_base_rotation("left", grasp_rot) @ direction,
                                   offset / np.linalg.norm(offset))

    def test_pick_rejects_shallow_hold_before_trial_lift(self):
        self.d.hands.get_state.return_value["left_pos_1000"][2] = 561
        result = self.pick()
        self.assertEqual(result["failed_stage"], "hold")
        self.assertEqual(result["stages"][-1]["result"]["recovery_hint"], "RETRY_NUDGE_CLOSER")
        self.assertEqual(self.d._get_arm_state("left")["grasp_phase"], "CLOSED_ON_SUPPORT")

    def test_trial_rechecks_depth_and_preserves_lift_protection(self):
        seated = self.d.hands.get_state.return_value
        shallow = hand("p1", [20, 20, 0, 0, 0], [350, 860, 561, 350, 350, 350])
        self.d.hands.get_state.side_effect = [seated] * 3 + [shallow] * 20
        result = self.pick()
        self.assertEqual(result["failed_stage"], "verify_trial")
        self.assertEqual(result["grasp_phase"], "LIFTED_UNCERTAIN")
        self.assertEqual(result["stages"][-1]["result"]["verdict"], "PARTIAL_CONTACT")
        self.assertFalse(self.d._check_release_allowed("left")[0])

    def test_release_margin_and_rotated_backoff_after_verification(self):
        d = self.d
        self.rot = Rotation.from_euler("z", .6).as_matrix()
        base = _palm_base_rotation("left", self.rot)
        local = [.6, .8, 0.]
        for width, margin in ((.08, .006), (.16, .010)):
            with self.subTest(width=width):
                held = dict(extent_xyz_m=[.05, width, .18], obj_bottom_to_palm_z_m=.09,
                            obj_center_in_palm_local_m=[0, 0, 0], backoff_dir_palm_local=local)
                d._set_arm_state("left", grasp_phase="LIFTED_HOLDING", object_info=held)
                d.move_arm.reset_mock()
                d.hands.get_state.return_value = dict(left_pos_1000=[0] * 6, left_touch_net=[0] * 5)
                result = d.place_on("left", [.38, .16, 0.], table_z=0., verify_release=True)
                self.assertTrue(result["ok"], result)
                self.assertEqual([s["stage"] for s in result["stages"]],
                                 ["above", "lower", "release", "verify_release", "backoff", "retract"])
                above, lower, backoff, retract = d.move_arm.call_args_list
                goal = np.array([.38, .16, .098 + margin])
                np.testing.assert_allclose(lower.kwargs["xyz"], goal)
                delta = .045 * (base @ local) + [0, 0, .015]
                np.testing.assert_allclose(backoff.kwargs["xyz"], goal + delta)
                self.assertTrue(backoff.kwargs["linear"])
                self.assertEqual(backoff.kwargs["min_z_pelvis"], .05)
                np.testing.assert_allclose(retract.kwargs["xyz"], above.kwargs["xyz"])

    def test_backoff_clamped_to_floor_and_legacy_release_skips_backoff(self):
        d = self.d
        d._set_arm_state("left", grasp_phase="LIFTED_HOLDING",
                         object_info=dict(backoff_dir_palm_local=[0, 1, 0]))
        result = d.place_on("left", [.38, .16, .06], table_z=0.)
        self.assertTrue(result["ok"], result)
        self.assertAlmostEqual(d.move_arm.call_args_list[2].kwargs["xyz"][2], .05)
        result = d.place_on("left", [.38, .16, .06], force_open=True)
        self.assertEqual([s["stage"] for s in result["stages"]], ["above", "lower", "release", "retract"])

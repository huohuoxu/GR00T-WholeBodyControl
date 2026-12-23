"""Stage 6 support-relative placement, hand state and agent contract."""
from contextlib import nullcontext
import unittest
from unittest.mock import Mock, patch

import numpy as np
from scipy.spatial.transform import Rotation

from rua_test.agent_api import G1RuaRobot, TOOL_SCHEMAS, dispatch_tool_call
from rua_test.core.kinematics_ik import G1KinematicsIK
from rua_test.skills.manipulation import ManipulationSkills
from rua_test.tests.perception_scene import config


TABLE = -.073
SURFACE = TABLE + .008
BOTTLE = dict(center_xyz_m=[.38, .16, .022], extent_xyz_m=[.056, .056, .190], table_z_m=TABLE)
# Palm relative to the object axis and bottom, for a left grasp.
CASES = (
    ("target_bottle", "p1", BOTTLE["extent_xyz_m"], [-.016, .026, .095]),
    ("target_cup", "p6", [.062, .062, .100], [-.020, .027, .053]),
    ("target_apple", "p2", [.068] * 3, [-.006, .009, .061]),
    ("target_block", "p3", [.036] * 3, [-.009, .012, .060]),
)


class TestPlaceOn(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = config()
        cls.model = G1KinematicsIK().model

    def setUp(self):
        self.now = 0.

        def advance(seconds):
            self.now += seconds

        clock = patch("time.monotonic", lambda: self.now)
        clock.start()
        self.addCleanup(clock.stop)
        d = self.d = ManipulationSkills()
        d.cfg, d.safety = self.cfg, self.cfg["safety"]
        d._state = Mock(return_value={})
        d._wait = advance
        d._hand_call = lambda method, *args, **kwargs: method(*args, **kwargs)
        d.hands = Mock()
        d.hands.set_primitive.return_value = dict(ok=True)
        d.kin = Mock()
        d.kin.guard_hand_approach.side_effect = lambda *args: nullcontext()
        self.xyz, self.rot = np.array([.26, .16, .06]), np.eye(3)
        d._commanded_palm = d._palm = lambda side: (self.xyz.copy(), self.rot)

        def move(side, xyz, target_rot, **kwargs):
            self.xyz, self.rot = np.array(xyz), np.array(target_rot)
            return dict(ok=True, clamped_xyz=self.xyz.tolist())

        d.move_arm = Mock(side_effect=move)

    def pick(self, side="left", obj=BOTTLE, code="p1", **opts):
        # Drive the real tactile gates with sustained opposed contacts.
        self.d.hands.get_state.return_value = {
            "primitive_status": {side: dict(primitive=code, stage="FORCE_HOLD")},
            side + "_touch_net": [50] * 5, side + "_pos_1000": [350] * 6,
        }
        result = self.d.pick_object(side, obj, code, enable_fk_trim=False, **opts)
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["stages"][-1]["result"]["verdict"], "GRASPED")
        self.assertEqual(result["grasp_phase"], "LIFTED_HOLDING")
        self.assertEqual(result["held_object"], self.d._get_arm_state(side)["object_info"])
        self.d.move_arm.reset_mock()
        self.d.hands.set_primitive.reset_mock()
        return result

    def test_pick_records_relocalized_geometry_and_trim(self):
        d = self.d
        detected = dict(center_xyz_m=[.39, .15, .02], extent_xyz_m=[.056, .056, .18], table_z_m=-.07)
        d._wait_settled = Mock(return_value=dict(ok=True))
        d._locate_at_pregrasp = Mock(return_value=dict(ok=True, object_3d=detected))
        d._validate_relocalized_plan = Mock(return_value=None)

        def align(*args, **kwargs):
            self.xyz += [.003, -.002, .006]
            return dict(ok=True)

        d.wrist_align = align
        result = self.pick(enable_relocalize=True, enable_wrist_align=True)
        held = result["held_object"]
        self.assertEqual(held["primitive"], "cylinder_power")
        self.assertEqual(held["extent_xyz_m"], detected["extent_xyz_m"])
        self.assertEqual(held["table_z_m"], -.07)
        self.assertAlmostEqual(held["obj_bottom_to_palm_z_m"], .096)
        np.testing.assert_allclose(held["palm_xy_offset_from_obj_m"], [-.013, .024])
        self.assertEqual(held["obj_center_in_palm_local_m"], result["plan"]["desired_obj_in_palm_m"])
        self.assertEqual(held["palm_rot_at_grasp"], result["plan"]["target_rot"])
        place = d.place_on("left", [.4, .1, SURFACE], table_z=SURFACE)
        np.testing.assert_allclose(place["computed_release_xyz"], [.384, .126, SURFACE + .104 + .0042])

    def test_failed_final_hold_never_records_object(self):
        d = self.d
        d._tactile = Mock(return_value=dict(ok=True))
        d.verify_grasp = Mock(side_effect=[dict(ok=True), dict(ok=False, verdict="SLIPPED")])
        result = d.pick_object("left", BOTTLE, "p1", enable_fk_trim=False)
        self.assertEqual(result["failed_stage"], "verify_hold")
        self.assertIsNone(result.get("held_object"))
        self.assertIsNone(d._get_arm_state("left")["object_info"])

    def test_extent_fallback_and_recovery_without_clamped_xyz(self):
        self.d.move_arm.side_effect = None
        self.d.move_arm.return_value = dict(ok=True)
        held = self.pick(obj=dict(BOTTLE, table_z_m=None))["held_object"]
        self.assertIsNone(held["table_z_m"])
        self.assertAlmostEqual(held["obj_bottom_to_palm_z_m"], .095)
        self.assertTrue(self.d.safe_recover("left", force_open=True)["ok"])
        self.assertIsNone(self.d._get_arm_state("left")["object_info"])

    def test_unknown_bottom_uses_caller_palm(self):
        held = self.pick(obj=BOTTLE["center_xyz_m"])["held_object"]
        self.assertIsNone(held["obj_bottom_to_palm_z_m"])
        target = [.36, .15, .03]
        result = self.d.place_on("left", target)
        self.assertTrue(result["ok"])
        self.assertEqual(result["transform_source"], "caller_palm_xyz")
        self.assertEqual(result["computed_release_xyz"], target)

    def test_support_geometry_both_arms_and_changed_orientation(self):
        for side, sign in (("left", 1), ("right", -1)):
            # Read the actual wrist-to-hand mount independently from the MJCF.
            quat = self.model.body(side + "_base_link").quat
            mount = Rotation.from_quat(np.roll(quat, -1)).as_matrix()
            for name, code, extent, (dx, dy, height) in CASES:
                for yaw in (0., .52):
                    with self.subTest(side=side, name=name, yaw=yaw):
                        obj = dict(center_xyz_m=[.38, sign * .16, TABLE + extent[2] / 2],
                                   extent_xyz_m=extent, table_z_m=TABLE)
                        held = self.pick(side, obj, code)["held_object"]
                        self.assertAlmostEqual(held["obj_bottom_to_palm_z_m"], height)
                        turn = Rotation.from_euler("z", yaw).as_matrix()
                        self.rot = turn @ self.rot
                        support = np.array([.4, sign * .1, SURFACE])
                        result = self.d.place_on(side, support, table_z=SURFACE)
                        self.assertTrue(result["ok"], result)
                        self.assertEqual(result["transform_source"], "server_held_object")
                        self.assertEqual(result["support_point_xyz"], support.tolist())
                        tilt_margin = min(.010, .15 * max(extent[:2]) / 2)
                        goal = support + turn @ [dx, sign * dy, height + .008 + tilt_margin]
                        np.testing.assert_allclose(result["computed_release_xyz"], goal)
                        above, lower, backoff, retract = self.d.move_arm.call_args_list
                        np.testing.assert_allclose(lower.kwargs["xyz"], goal)
                        for move in (above, retract):
                            np.testing.assert_allclose(move.kwargs["xyz"], goal + [0, 0, .1])
                        base = lower.kwargs["target_rot"] @ mount
                        delta = .045 * (base @ held["backoff_dir_palm_local"]) + [0, 0, .015]
                        np.testing.assert_allclose(backoff.kwargs["xyz"], goal + delta)
                        center = lower.kwargs["xyz"] + base @ held["obj_center_in_palm_local_m"]
                        np.testing.assert_allclose(center[:2], support[:2])
                        self.assertAlmostEqual(center[2] - extent[2] / 2, SURFACE + .008 + tilt_margin)

    def test_precheck_and_force_override(self):
        d = self.d
        target = [.38, .16, .03]
        for phase in ("IDLE", "RELEASED"):
            d._set_arm_state("left", grasp_phase=phase)
            self.assertEqual(d.place_on("left", target), dict(
                ok=False, failed_stage="precheck", error="No object held in this arm", stages=[]))
        d.move_arm.assert_not_called()
        d.hands.set_primitive.assert_not_called()
        self.assertTrue(d.place_on("left", target, force_open=True)["ok"])

    def test_failed_lower_cannot_open_even_with_force(self):
        self.pick()
        d = self.d
        d._set_arm_state("left", grasp_phase="CLOSED_ON_SUPPORT", support_confirmed=True)
        d.move_arm.side_effect = [dict(ok=True), dict(ok=False, error="blocked")]
        result = d.place_on("left", [.38, .16, SURFACE], force_open=True)
        self.assertEqual(result["failed_stage"], "lower")
        self.assertFalse(d._get_arm_state("left")["support_confirmed"])
        self.assertIsNotNone(d._get_arm_state("left")["object_info"])
        d.hands.set_primitive.assert_not_called()

    def test_settle_and_support_before_release(self):
        d = self.d
        self.pick()
        d._state.return_value = dict(index=1)

        def settle(side, timeout_s):
            self.assertEqual(d.move_arm.call_count, 2)
            self.assertFalse(d._get_arm_state(side)["support_confirmed"])
            self.assertEqual(timeout_s, 1.)
            return dict(ok=False, settled=False, error="Arm did not settle in time")

        def release(side, name, progress):
            self.assertEqual(name, "open")
            self.assertTrue(d._get_arm_state(side)["support_confirmed"])
            self.assertIsNotNone(d._get_arm_state(side)["object_info"])
            return dict(ok=True)

        d._wait_settled = settle
        d.hands.set_primitive.side_effect = release
        result = d.place_on("left", [.4, .1, SURFACE])
        self.assertTrue(result["ok"], result)
        self.assertFalse(result["stages"][1]["result"]["settle"]["settled"])
        d.hands.set_primitive.assert_called_once()
        state = d._get_arm_state("left")
        self.assertEqual(state["grasp_phase"], "IDLE")
        self.assertIsNone(state["object_info"])

    def test_verify_polls_until_open_and_clear(self):
        d = self.d
        self.pick()
        d.hands.get_state.side_effect = [
            dict(left_pos_1000=[300] * 6, left_touch_net=[0] * 5),
            dict(left_pos_1000=[300, 860, 220, 10, 10, 10], left_touch_net=[3.99] * 5)]
        result = d.place_on("left", [.4, .1, SURFACE], verify_release=True)
        self.assertTrue(result["ok"], result)
        self.assertEqual([s["stage"] for s in result["stages"]],
                         ["above", "lower", "release", "verify_release", "backoff", "retract"])

    def test_verify_stage_fallback_and_persistent_grip(self):
        d = self.d
        for stage in ("IDLE", "DISARMED", "OPEN"):
            d.hands.get_state.return_value = dict(primitive_status=dict(left=dict(stage=stage)))
            self.assertTrue(d._verify_release("left")["ok"])
        for frame in (dict(left_pos_1000=[0] * 5 + [221], left_touch_net=[0] * 5),
                      dict(primitive_status=dict(left=dict(stage="OPEN")),
                           left_pos_1000=[0] * 6, left_touch_net=[0] * 4 + [4.])):
            with self.subTest(frame=frame):
                self.pick()
                d.hands.get_state.return_value = frame
                start = self.now
                result = d.place_on("left", [.4, .1, SURFACE], verify_release=True)
                self.assertFalse(result["ok"])
                self.assertEqual(result["failed_stage"], "verify_release")
                self.assertEqual(result["error"], "Release verification failed")
                self.assertEqual(d.move_arm.call_count, 2)
                self.assertAlmostEqual(self.now - start, .45 + .8)

    def test_agent_validates_and_forwards_verify_release(self):
        robot = G1RuaRobot()
        robot._request = Mock(return_value=(dict(ok=True, engaged=True), 200))
        args = dict(side="left", target_xyz=[.4, .1, SURFACE], verify_release=True)
        spec = TOOL_SCHEMAS["place_on"]["parameters"]["properties"]["verify_release"]
        self.assertEqual(spec, dict(type="boolean", default=False))
        bad = dispatch_tool_call(robot, "place_on", dict(args, verify_release=1))
        self.assertEqual(bad["error_code"], "INVALID_ARGUMENT")
        robot._request.assert_not_called()
        self.assertTrue(dispatch_tool_call(robot, "place_on", args)["ok"])
        path, body, _ = robot._request.call_args.args
        self.assertEqual(path, "/place_on")
        self.assertIs(body["verify_release"], True)
        self.assertEqual(body["target_xyz"], args["target_xyz"])

    def test_place_on_uses_commanded_orientation_not_drooped_measured_palm(self):
        self.pick()
        d = self.d
        upright = np.eye(3)
        drooped = Rotation.from_euler("y", .32).as_matrix()
        d._commanded_palm = lambda side: (self.xyz.copy(), upright)
        d._palm = lambda side: (self.xyz.copy(), drooped)
        result = d.place_on("left", [.4, .1, SURFACE], table_z=SURFACE)
        self.assertTrue(result["ok"], result)
        for call in d.move_arm.call_args_list:
            np.testing.assert_allclose(call.kwargs["target_rot"], upright, atol=1e-9)

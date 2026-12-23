"""Visual approach and low tabletop picks with scripted RGB-D and motion feedback."""
from contextlib import nullcontext
import math
import unittest
from unittest.mock import Mock, call

import numpy as np

from rua_test.agent_api import G1RuaRobot, dispatch_tool_call
from rua_test.skills.manipulation import ManipulationSkills, compute_pregrasp_pose
from rua_test.tests.perception_scene import config


def bottle(x=.38, y=.16):
    return dict(center_xyz_m=[x, y, .022], table_z_m=-.073, extent_xyz_m=[.056, .056, .19],
                recommended_primitive="p1")


CUP = dict(center_xyz_m=[.38, .16, -.023], table_z_m=-.073, extent_xyz_m=[.062, .062, .10],
           recommended_primitive="p6")


def skills():
    d = ManipulationSkills()
    d.cfg = config()
    d.safety = d.cfg["safety"]
    d._state = Mock(return_value=dict(index=1, yaw_rel_init_rad=0.))
    d._wait = Mock()
    d.cameras = Mock()
    d.cameras.get_latest.return_value = dict(ego_view_bgr=np.zeros((20, 30, 3), np.uint8),
                                            ego_depth_mm=np.full((20, 30), 500, np.uint16))
    d._pose_for_frame = Mock(return_value=dict(connected=True, sync_ok=True))
    d.perception = Mock()
    d.perception.locate.return_value = dict(ok=True, object_3d=bottle())
    return d


class TestVisualWalk(unittest.TestCase):
    def setUp(self):
        d = self.d = skills()
        d._last_observe = object()
        d.walk = Mock(return_value=dict(ok=True))
        d.turn = Mock(return_value=dict(ok=True))
        d._reachable_path = Mock(return_value=True)

    def test_deadband_boost_and_measured_progress(self):
        d = self.d
        d.perception.locate.side_effect = [dict(ok=True, object_3d=bottle(x)) for x in (.58, .38)]
        result = d.walk_to_reach([.58, .16, .022], target_color="blue", backend="fallback")
        self.assertTrue(result["ok"] and result["visual_verified"])
        self.assertFalse(result["needs_relocalize"] or result["final_reachability"]["estimated"])
        self.assertEqual(result["relocalized_obj_3d"], bottle())
        first, second = result["steps"]
        self.assertEqual(first["actual_advance_m"], 0.)
        self.assertTrue(first["deadband_boost"])
        self.assertEqual([first["pulse_gain"], second["pulse_gain"]], [1., 1.35])
        self.assertEqual(second["actual_advance_m"], .2)
        self.assertEqual(second["measured_xy_m"], [.38, .16])
        self.assertGreaterEqual(d.walk.call_args.kwargs["vx"], .29)
        self.assertGreater(d.walk.call_args.kwargs["duration_s"], .85)
        self.assertNotIn("pulse_gain", d.walk.call_args.kwargs)
        self.assertEqual(d.perception.locate.call_args.args[2], dict(text_prompt="blue", backend="fallback"))
        self.assertIsNone(d._last_observe)

    def test_minimum_pulse_inside_legacy_comfort_bounds(self):
        d = self.d
        obj = dict(bottle(.46), color="blue")
        result = d.walk_to_reach(obj["center_xyz_m"], obj_3d=obj)
        self.assertTrue(result["ok"])
        pulse = d.walk.call_args.kwargs
        self.assertGreaterEqual(pulse["duration_s"], .85)
        self.assertGreaterEqual(math.hypot(pulse["vx"], pulse["vy"]), .22)

    def test_boosted_floor_avoids_shrinking_error_deadband_trap(self):
        d = self.d
        # Simulate step 0 stalling, step 1 partially advancing (shrinking dist to ~0.12 m),
        # and verify step 2 still keeps boosted speed >= 0.29 m/s and duration > 0.85 s.
        d.perception.locate.side_effect = [
            dict(ok=True, object_3d=bottle(.50, .31)),
            dict(ok=True, object_3d=bottle(.46, .25)),
            dict(ok=True, object_3d=bottle(.38, .16)),
        ]
        result = d.walk_to_reach([.50, .31, .022], target_color="blue", backend="fallback")
        self.assertTrue(result["ok"] and result["visual_verified"])
        self.assertEqual(result["steps_taken"], 3)
        self.assertTrue(result["steps"][0].get("deadband_boost"))
        step2 = result["steps"][2]
        self.assertGreaterEqual(math.hypot(step2["vx"], step2["vy"]), .29)
        self.assertGreater(step2["duration_s"], .85)

    def test_overshoot_does_not_trigger_deadband_boost(self):
        d = self.d
        d.perception.locate.side_effect = [
            dict(ok=True, object_3d=bottle(.32, .16)),
            dict(ok=True, object_3d=bottle(.38, .16)),
        ]
        result = d.walk_to_reach([.46, .16, .022], target_color="blue", backend="fallback")
        self.assertTrue(result["ok"] and result["visual_verified"])
        self.assertEqual(result["steps_taken"], 2)
        self.assertNotIn("deadband_boost", result["steps"][0])
        self.assertAlmostEqual(result["steps"][1]["vx"], -.22)
        self.assertAlmostEqual(result["steps"][1]["duration_s"], .85)

    def test_approach_tucks_non_holding_arms_only(self):
        import threading
        from rua_test.rua_daemon import RuaControllerDaemon, WALK_CLEAR_UPPER17
        d = self.d
        d.tuck_arms_for_approach = Mock(return_value=dict(ok=True, skipped=False))
        d.walk_to_reach([.38, .16, .022], target_color="blue")
        d.tuck_arms_for_approach.assert_not_called()
        d.walk_to_reach([.55, .16, .022], target_color="blue")
        d.tuck_arms_for_approach.assert_called_once()

        daemon = RuaControllerDaemon.__new__(RuaControllerDaemon)
        daemon.engaged = True
        daemon.upper_active = True
        held_right = np.full(7, .33)
        daemon.ub_q_goal = np.r_[.1, .2, .3, np.zeros(7), held_right]
        daemon._lock = threading.Lock()
        daemon._wait = Mock()
        daemon.sonic = Mock()
        daemon.sonic.get_robot_state.return_value = dict(connected=True, body_q=np.zeros(29))
        daemon._arm_state = dict(
            left=dict(grasp_phase="IDLE", holding_confidence="NONE", object_info=None),
            right=dict(grasp_phase="LIFTED_HOLDING", holding_confidence="HIGH", object_info=dict(id="x")),
        )
        daemon._schedule_upper_body = Mock()
        out = daemon.tuck_arms_for_approach()
        self.assertTrue(out["ok"] and not out["skipped"])
        goal = daemon._schedule_upper_body.call_args.args[0]
        np.testing.assert_allclose(goal[0:3], [.1, .2, .3])
        np.testing.assert_allclose(goal[3:10], WALK_CLEAR_UPPER17[3:10])
        np.testing.assert_allclose(goal[10:17], held_right)

    def test_overshoot_recovery(self):
        result = self.d.walk_to_reach([.29, .16, .022], target_color="blue")
        self.d.walk.assert_called_once_with(vx=-.22, vy=0., duration_s=.85)
        self.assertTrue(result["ok"] and result["visual_verified"])
        self.assertEqual(result["final_reachability"]["target_xyz_pelvis"], bottle()["center_xyz_m"])

    def test_turn_and_color_centroid_retry(self):
        d = self.d
        d.detect_color_blobs_3d = Mock(return_value=[
            dict(color="blue", pixel_uv=[11, 8], area_px=120), dict(color="red", pixel_uv=[8, 5], area_px=300)])
        d.perception.locate.side_effect = [dict(ok=False, error="NO_COLOR_MATCH: blue"),
                                           dict(ok=True, object_3d=bottle())]
        result = d.walk_to_reach([.4, -.5, .022], "left", target_color="blue", backend="depth_flood")
        self.assertTrue(result["ok"])
        d.turn.assert_called_once_with(delta_deg=-60.)
        d.walk.assert_not_called()
        self.assertEqual(d.perception.locate.call_args.args[2], dict(point_uv=[11, 8], backend="depth_flood"))
        self.assertNotIn("deadband_boost", result["steps"][0])

    def test_failed_measurement_stops_walk(self):
        d = self.d
        d.perception.locate.return_value = dict(ok=False, error="NO_VALID_DEPTH")
        result = d.walk_to_reach([.55, .16, .022], target_color="blue")
        self.assertFalse(result["ok"] or result["visual_verified"])
        self.assertTrue(result["needs_relocalize"])
        self.assertEqual(result["steps"][0]["relocalize_error"], "NO_VALID_DEPTH")
        self.assertEqual(result["error"], "NO_VALID_DEPTH")
        d.walk.assert_called_once()

    def test_failed_walk_invalidates_observation(self):
        d = self.d
        d.walk.return_value = dict(ok=False, error="Interrupted")
        result = d.walk_to_reach([.55, .16, .022], visual_closed_loop=True)
        self.assertFalse(result["ok"] or result["visual_verified"])
        self.assertTrue(result["needs_relocalize"])
        self.assertIsNone(d._last_observe)
        d.perception.locate.assert_not_called()

    def test_already_reachable_with_squat(self):
        d = self.d
        d._reachable_path.side_effect = [False, True]
        result = d.walk_to_reach(CUP["center_xyz_m"], obj_3d=CUP, visual_closed_loop=True)
        self.assertTrue(result["ok"] and result["already_reachable"] and result["visual_verified"])
        self.assertEqual(result["steps_taken"], 0)
        self.assertEqual(result["relocalized_obj_3d"], CUP)
        self.assertAlmostEqual(d._reachable_path.call_args.args[2]["grasp_xyz"][2], .040)
        d.walk.assert_not_called()
        d.perception.locate.assert_not_called()

    def test_fallback_on_invalid_depth_shape_or_explicit_opt_out(self):
        d = self.d
        for flag in (False, None):
            if flag is None:
                d.cameras.get_latest.return_value["ego_depth_mm"] = np.zeros((3, 4), np.uint16)
            result = d.walk_to_reach([.46, .16, .022], target_color="blue", visual_closed_loop=flag)
            self.assertTrue(result["already_reachable"])
            self.assertNotIn("visual_verified", result)
        d.walk.assert_not_called()


class TestSquatAssist(unittest.TestCase):
    def setUp(self):
        d = self.d = skills()
        d.squat = Mock(return_value=dict(ok=True))
        d._palm = Mock(return_value=(np.array([.24, .25, .01]), np.eye(3)))
        d._commanded_palm = lambda side: d._palm(side)
        d.kin = Mock()
        d.kin.guard_hand_approach.side_effect = lambda *args: nullcontext()
        d.hands = Mock()
        d._hand_call = Mock(return_value=dict(ok=True))
        d._wait_settled = Mock(return_value=dict(ok=True))
        d._validate_relocalized_plan = Mock(return_value=None)
        d._tactile = Mock(return_value=dict(ok=True))
        d.verify_grasp = Mock(return_value=dict(ok=True, verdict="GRASPED"))

        def move(side, xyz, **opts):
            d._palm.return_value = np.array(xyz), np.eye(3)
            return dict(ok=True, clamped_xyz=list(xyz))

        d.move_arm = Mock(side_effect=move)

    def pick(self, obj):
        return self.d.pick_object("left", obj, enable_fk_trim=False, enable_wrist_align=False,
                                  target_color="blue", enable_relocalize=True)

    def test_low_cup_shifts_plan_then_refines_and_stands(self):
        d = self.d
        plan = compute_pregrasp_pose("left", CUP, cfg=d.cfg)
        self.assertAlmostEqual(plan["grasp_xyz"][2], -.020)
        measured = dict(CUP, center_xyz_m=[.38, .16, .042], table_z_m=-.008)
        d.perception.locate.return_value = dict(ok=True, object_3d=measured)
        result = self.pick(CUP)
        self.assertTrue(result["ok"] and result["squat_assist"], result)
        self.assertEqual(result["squat_height_m"], .72)
        self.assertEqual(result["grasp_phase"], "LIFTED_HOLDING")
        self.assertEqual(d.squat.call_args_list, [call(height_m=.72), call(height_m=None)])
        self.assertFalse(d._squatted_for_pick)
        stages = [s["stage"] for s in result["stages"]]
        self.assertEqual(stages[:6], ["open", "squat", "raise", "pre_grasp", "pre_shape", "relocalize"])
        self.assertEqual(stages[-2:], ["verify_hold", "stand"])
        self.assertTrue(result["relocalize"]["relocalized"])
        self.assertAlmostEqual(result["relocalize"]["pelvis_drift_reloc_m"], 0.)
        moves = d.move_arm.call_args_list
        self.assertAlmostEqual(moves[0].kwargs["xyz"][2], .125)
        for i, key in ((1, "pre_grasp_xyz"), (2, "grasp_xyz"), (-1, "lift_xyz")):
            np.testing.assert_allclose(moves[i].kwargs["xyz"], np.array(plan[key]) + [0, 0, .065])
            self.assertAlmostEqual(moves[i].kwargs["min_z_pelvis"], .042)
        self.assertAlmostEqual(result["held_object"]["obj_bottom_to_palm_z_m"], .053)
        self.assertEqual(CUP["center_xyz_m"][2], -.023)

    def test_failed_relocalization_stands_after_recovery(self):
        d = self.d
        d.perception.locate.return_value = dict(ok=False, error="NO_VALID_DEPTH")
        result = self.pick(CUP)
        self.assertEqual(result["failed_stage"], "relocalize")
        self.assertTrue(d._squatted_for_pick)
        d.squat.assert_called_once_with(height_m=.72)
        recovered = d.safe_recover("left")
        self.assertTrue(recovered["ok"], recovered)
        self.assertEqual(recovered["stages"][-1]["stage"], "stand")
        d.squat.assert_called_with(height_m=None)
        self.assertFalse(d._squatted_for_pick)

    def test_high_bottle_skips_squat(self):
        result = self.pick(bottle())
        self.assertTrue(result["ok"], result)
        self.assertAlmostEqual(result["plan"]["grasp_xyz"][2], .022)
        self.d.squat.assert_not_called()


class TestWalkAPI(unittest.TestCase):
    def test_dispatch_visual_options(self):
        robot = G1RuaRobot()
        robot._request = Mock(return_value=(dict(ok=True, engaged=True), 200))
        args = dict(target_xyz_pelvis=[.6, .16, .022], target_color="blue", visual_closed_loop=True)
        for backend in ("auto", "fallback", "sam2_tiny", "depth_flood"):
            reply = dispatch_tool_call(robot, "walk_to_reach", dict(args, backend=backend))
            self.assertTrue(reply["ok"], reply)
            robot._request.assert_called_with("/walk_to_reach", dict(args, backend=backend, max_steps=5,
                                               preferred_arm="auto", primitive="auto"), robot.timeout_s)
        for bad in (dict(backend="color"), dict(visual_closed_loop=1), dict(target_color=3)):
            reply = dispatch_tool_call(robot, "walk_to_reach", dict(args, **bad))
            self.assertEqual(reply["error_code"], "INVALID_ARGUMENT")
        self.assertEqual(robot._request.call_count, 4)

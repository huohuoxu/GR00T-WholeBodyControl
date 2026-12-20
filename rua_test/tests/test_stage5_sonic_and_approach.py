"""SONIC timestamp matching, settled feedback and approach regressions."""
from collections import deque
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, patch

import msgpack
import numpy as np
from scipy.spatial.transform import Rotation

from rua_test.core.kinematics_ik import G1KinematicsIK, rotmat_error_vec
from rua_test.core.sonic_zmq_bridge import DEFAULT_UPPER17_MUJOCO, SonicZmqBridge
from rua_test.rua_daemon import RuaControllerDaemon
from rua_test.skills.manipulation import compute_pregrasp_pose
from rua_test.tests.perception_scene import config


class TestTimePairing(unittest.TestCase):
    def setUp(self):
        b = self.bridge = SonicZmqBridge.__new__(SonicZmqBridge)
        b._lock = threading.Lock()
        b._debug_history = deque(maxlen=256)
        b.debug_topic, b.sub = b"g1_debug", Mock()

    def test_receive_all_and_match_signed_skew(self):
        b = self.bridge
        now = time.time()
        packets = iter(range(3))

        def receive(flags):
            i = next(packets)
            b._running = i < 2
            return b.debug_topic + msgpack.packb(dict(index=i, body_q=[i] * 29))

        b.sub.recv.side_effect = receive
        b._running = True
        with patch("rua_test.core.sonic_zmq_bridge.zmq.Poller") as poller, \
                patch("time.time", side_effect=[now - .2, now - .1, now]):
            poller.return_value.poll.return_value = [(b.sub, 1)]
            b._debug_recv_loop()
        latest = b.get_robot_state()
        self.assertEqual(latest["debug_ts"], now)
        self.assertEqual(latest["index"], 2)
        for offset, index, skew in ((-.2, 0, 0.), (-.12, 1, 20.), (-.07, 1, -30.), (.15, 2, -150.)):
            state = b.get_state_at(now + offset)
            self.assertEqual(set(state), set(latest) | {"sync_ok", "pose_image_skew_ms"})
            self.assertTrue(state["connected"] and state["sync_ok"])
            self.assertEqual(state["pose_image_skew_ms"], skew)
            self.assertEqual(state["body_q"][0], index)
        stale = b.get_state_at(now + .151)
        self.assertFalse(stale["sync_ok"] or stale["connected"])
        self.assertEqual(stale["pose_image_skew_ms"], -151.)

    def test_empty_and_invalid_times(self):
        b = self.bridge
        self.assertFalse(b.get_state_at(5.)["sync_ok"])
        b._debug_history.append((5., dict(body_q=[0.] * 29)))
        for ts in (None, float("nan"), float("inf"), -1., 0., "bad"):
            self.assertFalse(b.get_state_at(ts)["sync_ok"])
        self.assertTrue(b.get_state_at(5.)["connected"])
        self.assertFalse(b.get_state_at(5.03, .02)["sync_ok"])


class TestApproach(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kin = G1KinematicsIK()

    def setUp(self):
        d = self.d = RuaControllerDaemon.__new__(RuaControllerDaemon)
        d.cfg, d.mode, d.kin = config(), "sim", self.kin
        d.safety, d.engaged, d.upper_active = d.cfg["safety"], True, False
        d._cancel, d._lock = threading.Event(), threading.Lock()
        d._observe_lock, d._hand_lock = threading.Lock(), threading.Lock()
        d._last_observe, d._observe_id = None, 0
        d.sonic, d.cameras, d.perception, d.hands = Mock(), Mock(), Mock(), Mock()
        self.q = np.r_[np.zeros(12), DEFAULT_UPPER17_MUJOCO]
        self.state = dict(connected=True, body_q=self.q, base_quat=[1., 0., 0., 0.], yaw_rel_init_rad=0.)
        d.sonic.get_robot_state.return_value = self.state
        d.sonic.get_state_at.return_value = dict(self.state, sync_ok=True, pose_image_skew_ms=-12.)
        self.frames = dict(ego_view_bgr=np.zeros((480, 848, 3), np.uint8), timestamp=5.,
                           ego_depth_mm=np.full((480, 848), 600, np.uint16),
                           left_wrist_bgr=None, right_wrist_bgr=None)
        d.cameras.get_latest.return_value = self.frames
        d._wait = Mock()
        self.obj = dict(center_xyz_m=[.427, .16, .022], table_z_m=-.073,
                        extent_xyz_m=[.056, .056, .19], recommended_primitive="p1")

    def test_observe_and_locate_use_paired_pose(self):
        d = self.d
        d._render_panel = Mock(return_value=self.frames["ego_view_bgr"])
        d.detect_color_blobs_3d = Mock(return_value=[])
        d.perception.locate.return_value = dict(ok=True)
        with tempfile.TemporaryDirectory() as path:
            d.runtime_dir = Path(path)
            obs = d.observe()
        self.assertEqual(obs["pose_image_skew_ms"], -12.)
        self.assertEqual(d._last_observe[0]["timestamp"], 5.)
        self.q[12] = .4
        self.frames["timestamp"] = 6.
        d.sonic.get_state_at.return_value.update(pose_image_skew_ms=14.)
        self.assertEqual(d.locate_3d(True, obs["observe_id"])["pose_image_skew_ms"], -12.)
        self.assertEqual(d.perception.locate.call_args.args[1]["body_q"][12], 0.)
        self.assertEqual(d.locate_3d()["pose_image_skew_ms"], 14.)
        self.assertEqual(d.perception.locate.call_args.args[1]["body_q"][12], .4)
        self.assertEqual([c.args[0] for c in d.sonic.get_state_at.call_args_list], [5., 6.])
        d.sonic.get_robot_state.assert_not_called()

    def test_explicit_skew_failure_is_not_a_fallback(self):
        d = self.d
        d._last_observe = object()
        d.sonic.get_state_at.return_value = dict(sync_ok=False, pose_image_skew_ms=-201.)
        for result in (d.observe(), d.locate_3d()):
            self.assertFalse(result["ok"] or result["sync_ok"])
            self.assertEqual(result["pose_image_skew_ms"], -201.)
        self.assertIsNone(d._last_observe)
        d.perception.locate.assert_not_called()
        d.sonic.get_robot_state.assert_not_called()
        d.sonic.get_state_at.return_value = Mock()
        self.assertIs(d._pose_for_frame(self.frames), self.state)

    def test_settling_filters_duplicate_packets_speed_and_dq(self):
        d = self.d
        d.kin = Mock()
        d.kin.get_fk_summary.side_effect = lambda q, quat: dict(left_palm_xyz=[q[0], 0, 0])
        packets = [(1, 0, 0), (1, 0, 0), (2, 0, .08), (3, .02, 0),
                   (4, .02, 0), (5, .02, 0), (6, .02, 0)]
        d._state = Mock(side_effect=[dict(self.state, debug_ts=t, body_q=[x],
                                          body_dq=[1.] * 12 + [dq] * 17) for t, x, dq in packets])
        report = d._wait_settled("left")
        self.assertTrue(report["settled"] and report["dq_checked"])
        self.assertEqual(report["samples"], 3)
        self.assertEqual(d._state.call_count, 7)
        self.assertEqual(report["palm_speed_mps"], 0.)
        d._wait.assert_called_with(.04)

    def test_frozen_and_moving_timeout_and_poll_fallback(self):
        d = self.d
        for extra in (dict(index=3), dict(debug_ts=5.), dict(body_dq=np.ones(29))):
            d._state = Mock(return_value=dict(self.state, **extra))
            with patch("time.monotonic", side_effect=np.arange(0., 1., .01)):
                report = d._wait_settled("left", .15)
            self.assertFalse(report["ok"])
            self.assertEqual(report["error"], "Arm did not settle in time")
        d._state = Mock(return_value=self.state)
        report = d._wait_settled("left")
        self.assertTrue(report["settled"])
        self.assertFalse(report["dq_checked"])
        self.assertEqual(d._state.call_count, 3)

    def test_trim_bounded_6d_with_settling_and_rotation_only(self):
        d = self.d
        self.state["body_dq"] = np.zeros(29)
        d._wait_settled = Mock(return_value=dict(ok=True, settled=True))
        pos, rot = np.array([.31, .16, .03]), np.eye(3)
        d._palm = d._commanded_palm = lambda side: (pos, rot)
        goal = pos + [.064, -.04, .01]
        target = Rotation.from_rotvec([.36, .48, 0]).as_matrix()

        def execute(side, xyz, target_rot, **kwargs):
            nonlocal pos, rot
            self.assertLessEqual(max(abs(xyz - pos)), .03500001)
            self.assertLessEqual(np.linalg.norm(rotmat_error_vec(rot, target_rot)), .25000001)
            pos, rot = xyz, target_rot
            return dict(ok=True)

        d.move_arm = execute
        result = d._fk_trim("left", goal, None, target, max_steps=10)
        self.assertTrue(result["applied"] and result["settled"])
        self.assertEqual(result["steps_taken"], 3)
        self.assertEqual(d._wait_settled.call_count, 4)
        self.assertLess(result["rot_err_rad"], .001)
        np.testing.assert_allclose(goal, pos)
        np.testing.assert_allclose(rot, target, atol=1e-9)

    def test_trim_checks_actual_settled_clearance_even_if_already_at_goal(self):
        d = self.d
        self.state["body_dq"] = np.zeros(29)
        position, rot = d._palm("left")
        d.move_arm = Mock()
        with patch.object(d.kin, "hand_geom_clearance", return_value=dict(min_table_clearance_m=.002)):
            result = d._fk_trim("left", position, None, rot, table_z=0., hand_q6_1000=[0]*6)
        self.assertTrue(result["settled"])
        self.assertFalse(result["ok"])
        self.assertIn("clearance", result["error"])
        d.move_arm.assert_not_called()

    def test_trim_timeout_blocks_command(self):
        d = self.d
        self.state["index"] = 10
        d.move_arm = Mock()
        with patch("time.monotonic", side_effect=np.arange(0., 2., .02)):
            result = d._fk_trim("left", [.38, .16, .03], None)
        self.assertFalse(result["ok"] or result["settled"])
        d.move_arm.assert_not_called()

    def test_trim_halves_unsafe_candidate_and_stops_on_static_feedback(self):
        d = self.d
        d.kin = Mock()
        d.kin.solve_arm_ik.return_value = dict(ok=True, upper_body_mj17=self.q[12:])
        d._palm = d._commanded_palm = Mock(return_value=(np.array([.34, .16, .03]), np.eye(3)))
        d.move_arm = Mock(return_value=dict(ok=True))
        bad = dict(min_table_clearance_m=.003, min_obj_clearance_m=.001)
        safe = dict(min_table_clearance_m=.004, min_obj_clearance_m=0.)
        d.kin.hand_geom_clearance.side_effect = [bad, safe]
        args = dict(table_z=-.073, obj_geom={}, hand_q6_1000=[0]*6)
        result = d._fk_trim("left", [.37, .16, .03], None, np.eye(3), **args)
        self.assertEqual(result["steps_taken"], 1)
        self.assertIn("stopped improving", result["reason"])
        d.move_arm.assert_called_once()
        self.assertAlmostEqual(d.move_arm.call_args.kwargs["xyz"][0], .355)
        d.kin.hand_geom_clearance.side_effect = [dict(safe, min_obj_clearance_m=-.001)] * 2
        result = d._fk_trim("left", [.37, .16, .03], None, np.eye(3), **args)
        self.assertFalse(result["ok"] or result["applied"])
        d.move_arm.assert_called_once()

    def pick(self, obj, code, **kwargs):
        d = self.d
        d.hands.set_primitive.return_value = dict(ok=True)
        d._tactile = Mock(return_value=dict(ok=True))
        d.verify_grasp = Mock(return_value=dict(ok=True))
        d.wrist_align = Mock(return_value=dict(ok=True))
        d.get_full_status = lambda: dict(fk=d.kin.get_fk_summary(self.q))

        def execute(path, duration, banner):
            self.q[12:] = path[-1]

        d._schedule_upper_body = execute
        d.move_arm = Mock(wraps=d.move_arm)
        return d.pick_object("left", obj, code, enable_fk_trim=False, enable_wrist_align=True, **kwargs)

    def test_relocalized_grasp_wrist_and_lift_use_updated_plan(self):
        d = self.d
        updated = dict(self.obj, center_xyz_m=[.38, .16, .022])
        d.perception.locate.return_value = dict(ok=True, object_3d=updated)
        result = self.pick(self.obj, "p1")
        self.assertTrue(result["ok"], result.get("error"))
        stages = {entry["stage"]: entry["result"] for entry in result["stages"]}
        self.assertEqual(list(stages)[3:6], ["pre_shape", "relocalize", "approach"])
        report = result["relocalize"]
        self.assertEqual(stages["relocalize"], report)
        self.assertTrue(report["relocalized"] and report["settle"]["settled"])
        self.assertAlmostEqual(report["pelvis_drift_reloc_m"], .047)
        self.assertEqual(report["pose_image_skew_ms"], -12.)
        np.testing.assert_allclose(report["drift_vec_m"], [-.047, 0., 0.])
        plan = compute_pregrasp_pose("left", updated, "p1", d.cfg)
        self.assertEqual(result["plan"], plan)
        np.testing.assert_allclose(stages["approach"]["requested_xyz"], plan["grasp_xyz"])
        np.testing.assert_allclose(stages["lift"]["requested_xyz"], plan["lift_xyz"], atol=.003)
        self.assertEqual(d.wrist_align.call_args.args[3], updated["center_xyz_m"])
        self.assertIn("point_uv", d.perception.locate.call_args.args[2])
        d.sonic.get_state_at.assert_called_once_with(5.)

    def test_occluded_apple_fallback_requires_clearance(self):
        d = self.d
        apple = dict(center_xyz_m=[.38, .16, -.039], table_z_m=-.073, extent_xyz_m=[.068]*3)
        d.perception.locate.return_value = dict(ok=False, error="Hand occlusion")
        with patch.object(d.kin, "hand_geom_clearance", wraps=d.kin.hand_geom_clearance) as check:
            result = self.pick(apple, "p2", target_color="red")
        self.assertTrue(result["ok"], result.get("error"))
        report = result["relocalize"]
        self.assertEqual(report["relocalize_status"], "occluded_fallback")
        self.assertTrue(report["occluded"] and report["warning"])
        self.assertFalse(report["relocalized"])
        self.assertGreaterEqual(check.call_count, 2)
        self.assertEqual(d.perception.locate.call_args.args[2]["text_prompt"], "red")

    def test_occlusion_cannot_override_unsafe_plan(self):
        d = self.d
        d.perception.locate.return_value = dict(ok=False, error="EMPTY_MASK")
        with patch.object(d.kin, "hand_geom_clearance", return_value=dict(min_table_clearance_m=-.01)):
            result = self.pick(self.obj, "p1")
        self.assertEqual(result["failed_stage"], "relocalize")
        self.assertIn("clearance", result["error"])
        self.assertEqual(d.move_arm.call_count, 2)

    def test_excess_drift_is_rejected_before_approach(self):
        self.d.perception.locate.return_value = dict(ok=True, object_3d=dict(center_xyz_m=[.22, .16, .022]))
        result = self.pick(self.obj, "p1")
        self.assertEqual(result["failed_stage"], "relocalize")
        self.assertEqual(result["error"], "Re-localization drift exceeded 150 mm safety limit")
        self.assertEqual(self.d.move_arm.call_count, 2)

    def test_bad_sync_and_depth_stop_relocalization(self):
        d = self.d
        d.sonic.get_state_at.return_value.update(sync_ok=False, pose_image_skew_ms=200.)
        result = self.pick(self.obj, "p1")
        self.assertEqual(result["failed_stage"], "relocalize")
        self.assertFalse(result["relocalize"]["sync_ok"])
        self.assertEqual(result["relocalize"]["pose_image_skew_ms"], 200.)
        d.sonic.get_state_at.return_value.update(sync_ok=True)
        self.frames["ego_depth_mm"].fill(0)
        self.assertIn("DEPTH", d._locate_at_pregrasp(self.obj["center_xyz_m"], None, "auto")["error"])
        d.perception.locate.assert_not_called()

    def test_waits_for_frame_after_settling_and_projects_unsupported_hint(self):
        d = self.d
        d.cameras.get_latest.side_effect = [dict(self.frames, age_s=.15, timestamp=4.8),
                                            dict(self.frames, age_s=.01, timestamp=5.01)]
        d.perception.locate.side_effect = [dict(ok=False, error="TEXT_DETECTOR_UNAVAILABLE"),
                                           dict(ok=True, object_3d=self.obj)]
        with patch("time.time", side_effect=[5., 5.02]):
            result = d._locate_at_pregrasp(self.obj["center_xyz_m"], "blue", "auto")
        self.assertTrue(result["ok"])
        d.sonic.get_state_at.assert_called_once_with(5.01)
        self.assertIn("point_uv", d.perception.locate.call_args.args[2])
        d._wait.assert_called_once_with(.02)

    def test_walk_requires_pregrasp_and_lift_even_when_grasp_reachable(self):
        d = self.d
        plan = compute_pregrasp_pose("left", self.obj, "p1", d.cfg)
        for key in ("pre_grasp_xyz", "lift_xyz"):
            def solve(side, xyz, *args, **kwargs):
                self.assertTrue(kwargs["allow_waist"])
                np.testing.assert_allclose(kwargs["target_rot"], plan["target_rot"])
                return dict(ok=not np.allclose(xyz, plan[key]))

            with patch.object(d.kin, "solve_arm_ik", side_effect=solve):
                result = d.walk_to_reach(self.obj["center_xyz_m"], max_steps=0, obj_3d=self.obj)
            self.assertFalse(result["ok"] or result["needs_relocalize"])

    def test_walk_rebases_geometry_and_invalidates_observation(self):
        d = self.d
        d._last_observe = object()
        d.walk = Mock(return_value=dict(ok=True))
        target = [.60, .16, .022]
        obj = dict(self.obj, center_xyz_m=target)
        with patch.object(d.kin, "solve_arm_ik", wraps=d.kin.solve_arm_ik) as solve:
            result = d.walk_to_reach(target, primitive="p1", obj_3d=obj)
            self.assertTrue(result["ok"], result)
            self.assertEqual(solve.call_count, 3)
            self.assertAlmostEqual(solve.call_args_list[1].args[1][0], .38 - .016)
        self.assertEqual(obj["center_xyz_m"], [.60, .16, .022])
        self.assertTrue(result["needs_relocalize"] and result["final_reachability"]["estimated"])
        self.assertEqual(result["steps_taken"], 1)
        self.assertIsNone(d._last_observe)
        self.assertIn("estimated_residual_xy_m", result["steps"][0])
        final = result["final_reachability"]["target_xyz_pelvis"]
        self.assertTrue(.34 <= final[0] <= .39)
        d._last_observe = object()
        reached = d.walk_to_reach(final, primitive="p1")
        self.assertTrue(reached["already_reachable"])
        self.assertFalse(reached["needs_relocalize"])
        self.assertIsNotNone(d._last_observe)

    def test_failed_walk_also_invalidates_cache(self):
        d = self.d
        d._last_observe = object()
        d.walk = Mock(return_value=dict(ok=False, error="Interrupted"))
        result = d.walk_to_reach([.7, .16, .022])
        self.assertTrue(result["needs_relocalize"])
        self.assertIsNone(d._last_observe)

    def test_agent_api_walk_to_reach_forwards_obj_3d_and_primitive(self):
        from rua_test.agent_api import G1RuaRobot, dispatch_tool_call
        robot = G1RuaRobot("http://127.0.0.1:18765")
        seen = {}
        def fake_call(tool, route=None, **kwargs):
            seen["tool"] = tool
            seen["kwargs"] = kwargs
            return dict(ok=True, error_code="NONE", error=None, recovery_hint=None,
                        result=dict(ok=True, needs_relocalize=False), state_summary={})
        robot._call = fake_call
        reply = dispatch_tool_call(robot, "walk_to_reach", dict(
            target_xyz_pelvis=self.obj["center_xyz_m"], preferred_arm="left",
            primitive="p1", obj_3d=self.obj,
        ))
        self.assertTrue(reply["ok"], reply)
        self.assertEqual(seen["tool"], "walk_to_reach")
        self.assertEqual(seen["kwargs"]["primitive"], "p1")
        self.assertEqual(seen["kwargs"]["obj_3d"]["center_xyz_m"], self.obj["center_xyz_m"])

    def test_trim_backs_off_resisted_orientation_and_converges_position(self):
        d = self.d
        self.state["body_dq"] = np.zeros(29)
        d._wait_settled = Mock(return_value=dict(ok=True, settled=True))
        target_rot = np.eye(3)
        resisted_rot = Rotation.from_rotvec([0., -.30, 0.]).as_matrix()
        pos = np.array([.35, .18, .03])
        cmd_pos, cmd_rot = pos.copy(), target_rot.copy()
        sent_rots = []
        d._palm = lambda side: (pos.copy(), resisted_rot.copy())
        d._commanded_palm = lambda side: (cmd_pos.copy(), cmd_rot.copy())
        goal = np.array([.38, .16, .03])

        def execute(side, xyz, target_rot, **kwargs):
            nonlocal pos, cmd_pos, cmd_rot
            sent_rots.append(np.asarray(target_rot).copy())
            cmd_pos, cmd_rot = np.asarray(xyz).copy(), np.asarray(target_rot).copy()
            # Simulate SONIC tracking position well on the second step while resisting wrist orientation.
            pos = pos + .6 * (cmd_pos - pos)
            return dict(ok=True)

        d.move_arm = execute
        result = d._fk_trim("left", goal, None, target_rot, max_steps=3)
        self.assertTrue(result["ok"] and result["applied"] and result["rot_backoff"], result)
        np.testing.assert_allclose(sent_rots[-1], target_rot, atol=1e-9)
        self.assertLessEqual(np.linalg.norm(goal - pos), .012)

    def test_approach_guards_object_then_uses_table_only_guard_for_fk_trim(self):
        d = self.d
        d.hands.set_primitive.return_value = dict(ok=True)
        d._tactile = Mock(return_value=dict(ok=True))
        d.verify_grasp = Mock(return_value=dict(ok=True))
        d.get_full_status = lambda: dict(fk=d.kin.get_fk_summary(self.q))
        d._fk_trim = Mock(return_value=dict(ok=True, applied=True, steps_taken=1))
        guard_obj_args = []
        orig_guard = d.kin.guard_hand_approach

        def spy_guard(side, hand_q, table_z, obj_geom):
            guard_obj_args.append(obj_geom)
            return orig_guard(side, hand_q, table_z, obj_geom)

        def execute(path, duration, banner):
            self.q[12:] = path[-1]

        d._schedule_upper_body = execute
        with patch.object(d.kin, "guard_hand_approach", side_effect=spy_guard):
            res = d.pick_object("left", self.obj, "p1", enable_fk_trim=True,
                                enable_wrist_align=False, enable_relocalize=False)
        self.assertTrue(res["ok"], res.get("error"))
        # First guard (pre_grasp -> grasp) MUST include obj_geom; second guard (fk_trim) MUST be table-only.
        self.assertIsNotNone(guard_obj_args[0])
        self.assertIsNone(guard_obj_args[-1])
        self.assertIsNone(d._fk_trim.call_args.kwargs["obj_geom"])
        self.assertEqual(d._fk_trim.call_args.kwargs["table_z"], self.obj["table_z_m"])


if __name__ == "__main__":
    unittest.main()

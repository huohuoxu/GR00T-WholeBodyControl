"""Stage 12 frame timing, live telemetry and bounded pre-lift retries."""
from contextlib import nullcontext
from pathlib import Path
import shutil
import subprocess
import threading
import unittest
from unittest.mock import MagicMock, Mock, patch

import numpy as np

from rua_test.agent_api import G1RuaRobot, TOOL_SCHEMAS, dispatch_tool_call
from rua_test.core import camera_client
from rua_test.rua_daemon import RuaControllerDaemon
from rua_test.tests.test_stage9_visual_walk_and_squat import bottle, skills


class TestTelemetry(unittest.TestCase):
    def test_frame_age_includes_decode_on_both_transports(self):
        for mode in ("sim", "real"):
            with self.subTest(mode=mode), patch.object(camera_client, "time") as clock, \
                    patch.object(camera_client.zmq, "Poller") as poller:
                cam = camera_client.UnifiedCameraClient.__new__(camera_client.UnifiedCameraClient)
                cam._lock = threading.Lock()
                cam._running = True
                cam._frames = {}
                clock.time.return_value = 100.
                clock.monotonic.return_value = 10.

                def slow_decode(encoded, *args):
                    cam._running = False
                    if encoded:
                        clock.time.return_value += .125
                        clock.monotonic.return_value += .125
                        return np.zeros((2, 2, 3), np.uint8)

                with patch.object(camera_client, "_decode_b64_img", side_effect=slow_decode):
                    if mode == "sim":
                        cam._sub = Mock()
                        poller.return_value.poll.return_value = [(cam._sub, 1)]
                        packet = camera_client.msgpack.packb(dict(images=dict(ego_view="rgb")))
                        cam._sub.recv.side_effect = [packet, camera_client.zmq.Again()]
                        cam._sim_recv_loop()
                    else:
                        cam.real_base_url = "http://test"
                        cam._direct_opener = MagicMock()
                        response = cam._direct_opener.open.return_value.__enter__.return_value
                        response.read.return_value = b'{"ego_view_jpg_b64":"rgb","timestamp":1,"ok":true}'
                        cam._real_poll_loop()
                frame = cam.get_latest()
                self.assertEqual(frame["timestamp"], 100.)
                self.assertEqual(frame["decode_ms"], 125.)
                self.assertEqual(cam._received_at, 10.)
                self.assertEqual(frame["age_s"], .125)
                self.assertEqual(frame["ego_view_bgr"].shape, (2, 2, 3))

    def test_poll_period_and_live_status_snapshot(self):
        d = RuaControllerDaemon.__new__(RuaControllerDaemon)
        d._lock, d._hand_lock = threading.Lock(), threading.Lock()
        d._hand_cache_epoch = 0
        d.hands = Mock()
        d.hands.get_state.return_value = dict(sample_seq=2)
        d._running = True
        with patch("rua_test.rua_daemon.time.sleep", side_effect=lambda _: setattr(d, "_running", False)) as sleep:
            d._hand_poll_loop()
        sleep.assert_called_once_with(.04)
        d.mode, d.action_banner, d.target_heading_rad = "sim", "ready", 0.
        d.engaged, d.upper_active = True, False
        d.sonic, d.kin, d.cameras = Mock(), Mock(), Mock()
        d.sonic.get_robot_state.return_value = dict(body_q=np.zeros(29), base_quat=[1, 0, 0, 0],
                                                   connected=True, age_s=0., yaw_rel_init_rad=0.)
        d.cameras.get_latest.return_value = dict(age_s=0., ego_depth_mm=None)
        d._cancel = threading.Event()
        result = d._sequence([("probe", d.get_full_status)])
        snapshot = result["stages"][0]["result"]
        self.assertEqual(snapshot["hands"]["sample_seq"], 2)
        self.assertEqual(snapshot["active_progress"]["stage"], "probe")
        self.assertIsNone(d.get_full_status()["active_progress"])

    def test_contact_refresh_and_inflight_reset(self):
        d = skills()
        d._hand_lock, d._hand_cache_epoch = threading.Lock(), 1
        d.hands = Mock()
        state = dict(primitive_status={"left": dict(primitive="p1", stage="FORCE_HOLD", net_normal=[20]*5)})
        d._hand_call = Mock(return_value=state)
        with patch("time.monotonic", return_value=42.):
            d._contact_sample("left", "p1")
        self.assertEqual(d._cached_hand_state, state)
        self.assertEqual(d._hand_cache_ts, 42.)

        def reset(method):
            with d._hand_lock:
                d._hand_cache_epoch += 1
                d._cached_hand_state, d._hand_cache_ts = {}, 43.
            return state

        d._hand_call.side_effect = reset
        d._contact_sample("left", "p1")
        self.assertEqual(d._cached_hand_state, {})
        self.assertEqual(d._hand_cache_ts, 43.)

    def test_invalid_hand_read_preserves_last_good_sample_without_locks(self):
        d = skills()
        d.hands = Mock()
        state = dict(primitive_status={"left": dict(primitive="p1", stage="FORCE_HOLD", net_normal=[20]*5)})
        d.hands.get_state.side_effect = [state, dict(state, left_touch_net=[1])]
        d._contact_sample("left", "p1")
        stamp = d._hand_cache_ts
        with self.assertRaises(ValueError):
            d._contact_sample("left", "p1")
        self.assertEqual(d._cached_hand_state, state)
        self.assertEqual(d._hand_cache_ts, stamp)


class TestPickRetries(unittest.TestCase):
    def setUp(self):
        d = self.d = skills()
        d.kin, d.hands = Mock(), Mock()
        d.kin.guard_hand_approach.side_effect = lambda *args: nullcontext()
        d._palm = Mock(return_value=(np.array([.24, .16, .06]), np.eye(3)))
        d._commanded_palm = d._palm
        d._open_hand = Mock(return_value=dict(ok=True))
        d._pre_shape = Mock(return_value=dict(ok=True))
        d._hand_call = Mock(return_value=dict(ok=True))
        d._wait_settled = Mock(return_value=dict(ok=True))
        d._validate_relocalized_plan = Mock(return_value=None)
        d._tactile = Mock(return_value=dict(ok=True))
        d.verify_grasp = Mock(return_value=dict(ok=True))
        self.moves = []

        def move(side, xyz, **kwargs):
            self.moves.append(d._active_progress.copy())
            d._palm.return_value = np.array(xyz), np.eye(3)
            return dict(ok=True, clamped_xyz=list(xyz))

        d.move_arm = Mock(side_effect=move)

    def pick(self, **kwargs):
        return self.d.pick_object("left", bottle(), "p1", enable_fk_trim=False,
                                  enable_wrist_align=False, target_color="blue", **kwargs)

    def test_approach_retry_relocalizes_and_reports_progress(self):
        d = self.d
        move = d.move_arm.side_effect

        def miss_once(*args, **kwargs):
            result = move(*args, **kwargs)
            if len(self.moves) == 3:
                result.update(ok=False, error="shortfall")
            return result

        d.move_arm.side_effect = miss_once
        d.perception.locate.side_effect = [dict(ok=True, object_3d=bottle(x=x)) for x in (.38, .39)]
        result = self.pick(max_retries=1)
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["retry_count"], 1)
        self.assertEqual(result["retries"][0]["failed_stage"], "approach")
        self.assertEqual(result["retries"][0]["grasp_phase"], "PRE_GRASP")
        self.assertEqual(result["relocalize"]["updated_center_xyz"][0], .39)
        self.assertEqual([p["stage"] for p in self.moves],
                         ["raise", "pre_grasp", "approach", "retreat", "approach", "trial_lift", "lift"])
        for progress in self.moves[3:]:
            self.assertEqual(progress["total"], len(result["stages"]))
            self.assertEqual(result["stages"][progress["index"]-1]["stage"], progress["stage"])
            self.assertGreater(progress["started_at"], 0)
        self.assertIsNone(d._active_progress)
        self.assertEqual(d._open_hand.call_count, 2)
        self.assertEqual(result["epoch"], 1)

    def test_hold_retry_clears_baseline_and_reopens_without_force(self):
        d = self.d
        d._tactile.side_effect = [dict(ok=False, error="EMPTY_GRASP"), dict(ok=True)]
        result = self.pick(max_retries=1, force_open=True)
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["retries"][0]["grasp_phase"], "CLOSED_ON_SUPPORT")
        self.assertEqual(result["retries"][0]["failed_stage"], "hold")
        self.assertFalse(d._open_hand.call_args.kwargs["allow_force"])
        self.assertEqual([s["stage"] for s in result["stages"][:4]], ["open", "retreat", "pre_shape", "relocalize"])
        self.assertNotIn("error", d.verify_grasp.call_args.kwargs["_baseline"])

    def test_reacquires_rgbd_after_initial_camera_outage(self):
        d = self.d
        frames = d.cameras.get_latest.return_value
        d.cameras.get_latest.side_effect = [{}, frames, frames]
        d._tactile.side_effect = [dict(ok=False, error="EMPTY_GRASP"), dict(ok=True)]
        result = self.pick(max_retries=1)
        self.assertTrue(result["ok"], result)
        self.assertNotIn("relocalize", [s["stage"] for s in result["retries"][0]["stages"]])
        self.assertTrue(result["relocalize"]["relocalized"])
        d.perception.locate.assert_called_once()

    def test_default_and_exhausted_retry_budget(self):
        self.d._tactile.return_value = dict(ok=False, error="EMPTY_GRASP")
        for options, count in (({}, 0), (dict(max_retries=1), 1)):
            self.d._open_hand.reset_mock()
            result = self.pick(**options)
            self.assertEqual(result["failed_stage"], "hold")
            self.assertEqual(result["retry_count"], count)
            self.assertEqual(self.d._open_hand.call_count, count + 1)
            self.assertIsNone(self.d._active_progress)

    def test_retry_stops_if_open_fails(self):
        self.d._tactile.return_value = dict(ok=False, error="EMPTY_GRASP")
        self.d._open_hand.side_effect = [dict(ok=True), dict(ok=False, error="blocked")]
        result = self.pick(max_retries=2)
        self.assertEqual(result["failed_stage"], "open")
        self.assertEqual(self.moves[-1]["stage"], "approach")
        self.assertEqual(self.d._tactile.call_count, 1)

    def test_lifted_phases_block_even_an_otherwise_retryable_failure(self):
        d = self.d
        for phase in ("TRIAL_LIFT", "LIFTED_HOLDING", "LIFTED_UNCERTAIN"):
            with self.subTest(phase=phase):
                d._set_arm_state("left", grasp_phase="IDLE", support_confirmed=True)
                d._open_hand.reset_mock()

                def fail(*args, **kwargs):
                    d._set_arm_state("left", grasp_phase=phase, support_confirmed=False)
                    return dict(ok=False, error="lost contact")

                d._tactile.side_effect = fail
                result = self.pick(max_retries=1)
                self.assertEqual(result["failed_stage"], "hold")
                self.assertEqual(result["retry_count"], 0)
                d._open_hand.assert_called_once()
                self.assertFalse(d._check_release_allowed("left")[0])

    def test_trial_verification_failure_never_reopens(self):
        self.d.verify_grasp.return_value = dict(ok=False, error="SLIPPED")
        result = self.pick(max_retries=1)
        self.assertEqual(result["failed_stage"], "verify_trial")
        self.assertEqual(result["grasp_phase"], "LIFTED_UNCERTAIN")
        self.assertEqual(result["retry_count"], 0)
        self.d._open_hand.assert_called_once()

    def test_invalid_budget_rejected_before_motion(self):
        for value in (-1, True, 1.5, "1", None):
            with self.assertRaises(ValueError):
                self.pick(max_retries=value)
        self.d._open_hand.assert_not_called()


class TestAutonomyWiring(unittest.TestCase):
    def test_agent_budget_validation_and_forwarding(self):
        robot = G1RuaRobot()
        robot._request = Mock(return_value=(dict(ok=True, engaged=True), 200))
        params = TOOL_SCHEMAS["pick_object"]["parameters"]["properties"]
        self.assertEqual(params["max_retries"], dict(type="integer", minimum=0, default=0))
        args = dict(side="left", target_xyz_or_obj3d=bottle())
        for value in (-1, True, 1.5, "1", None):
            reply = dispatch_tool_call(robot, "pick_object", dict(args, max_retries=value))
            self.assertEqual(reply["error_code"], "INVALID_ARGUMENT")
        robot._request.assert_not_called()
        for opts in ({}, dict(max_retries=1)):
            reply = dispatch_tool_call(robot, "pick_object", dict(args, **opts))
            self.assertTrue(reply["ok"])
            self.assertEqual(robot._request.call_args.args[1]["max_retries"], opts.get("max_retries", 0))

    def test_click_color_and_console_actions(self):
        d = RuaControllerDaemon.__new__(RuaControllerDaemon)
        d.cameras, d.sonic, d.perception = Mock(), Mock(), Mock()
        d.sonic.get_robot_state.return_value = {}
        d.cameras.get_latest.return_value = dict(ego_view_bgr=np.full((10, 10, 3), [255, 0, 0], np.uint8))
        d.perception.locate.return_value = dict(ok=True, object_3d=bottle())
        reply = d.locate_3d(point_uv=[5, 5], return_jpeg=True)
        self.assertEqual(reply["target_color"], "blue")
        html = (Path(__file__).parents[1] / "web_console/static/index.html").read_text()
        self.assertIn("s.active_progress", html)
        self.assertIn("progress.stage", html)
        self.assertRegex(html, r"if\(tool==='walk_to_reach'\)[^;]*target_color:obj.color")
        self.assertRegex(html, r"if\(tool==='pick_object'\)\{\s*args=\{[^}]*max_retries:\s*1")
        if shutil.which("node"):
            script = html.split("<script>")[1].split("</script>")[0]
            subprocess.run(["node", "--check"], input=script, text=True, check=True)

    def test_walk_clear_posture_stays_in_workspace_across_waist_bounds(self):
        from rua_test.tests.perception_scene import config
        from rua_test.core.kinematics_ik import G1KinematicsIK
        from rua_test.rua_daemon import WALK_CLEAR_UPPER17
        cfg = config()
        kin = G1KinematicsIK(head_camera=cfg["head_camera"], safety=cfg["safety"])
        for wy in (-.45, 0., .45):
            for wp in (-.12, 0., .18):
                q = np.zeros(29)
                q[12:] = WALK_CLEAR_UPPER17
                q[12], q[14] = wy, wp
                fk = kin.get_fk_summary(q, [1., 0., 0., 0.])
                lp, rp = np.array(fk["left_palm_xyz"]), np.array(fk["right_palm_xyz"])
                self.assertGreaterEqual(min(lp[0], rp[0]), .14)
                self.assertGreaterEqual(min(lp[2], rp[2]), .16)
                self.assertGreaterEqual(float(np.linalg.norm(lp - rp)), .12)

    def test_move_arm_allows_upward_escape_from_small_pitch_dip(self):
        import math
        from rua_test.tests.perception_scene import config
        from rua_test.core.kinematics_ik import G1KinematicsIK
        from rua_test.rua_daemon import WALK_CLEAR_UPPER17
        from rua_test.skills.manipulation import compute_pregrasp_pose
        cfg = config()
        kin = G1KinematicsIK(head_camera=cfg["head_camera"], safety=cfg["safety"])
        obj = dict(center_xyz_m=[.383, -.141, -.045], table_z_m=-.065,
                   extent_xyz_m=[.036, .036, .036], recommended_primitive="p3")
        plan = compute_pregrasp_pose("right", obj, cfg=cfg)
        seed = np.zeros(29)
        seed[12:] = WALK_CLEAR_UPPER17
        ik0 = kin.solve_arm_ik("right", plan["grasp_xyz"], seed, [1., 0., 0., 0.],
                               allow_waist=True, palm_mode=plan["palm_mode"],
                               target_rot=plan["target_rot"], min_z_pelvis=plan["min_z_pelvis"])
        self.assertTrue(ik0["ok"])
        a = math.radians(1.5)
        quat_tilted = [math.cos(a / 2), 0., math.sin(a / 2), 0.]
        d = RuaControllerDaemon.__new__(RuaControllerDaemon)
        d.kin, d.safety, d._cancel = kin, cfg["safety"], threading.Event()
        d._wait = Mock()
        d._schedule_upper_body = Mock()
        d.get_full_status = Mock(return_value=dict(fk={}))
        start_seed = seed.copy()
        start_seed[12:] = ik0["upper_body_mj17"]
        d._arm_seed = Mock(side_effect=lambda: (start_seed.copy(), list(quat_tilted)))
        ok = d.move_arm("right", xyz=plan["pre_grasp_xyz"], linear=True, allow_waist=True,
                        palm_mode=plan["palm_mode"], target_rot=plan["target_rot"],
                        min_z_pelvis=plan["min_z_pelvis"])
        self.assertTrue(ok["ok"], ok)
        # Downward move below dipped start must still be rejected.
        fk = kin.get_fk_summary(start_seed, quat_tilted)
        down_target = list(fk["right_palm_xyz"])
        down_target[2] -= .02
        bad = d.move_arm("right", xyz=down_target, linear=True, allow_waist=True,
                         palm_mode=plan["palm_mode"], target_rot=plan["target_rot"],
                         min_z_pelvis=plan["min_z_pelvis"])
        self.assertFalse(bad["ok"])
        # Deep dip (> 25 mm below floor) must still be rejected.
        deep_bad = d.move_arm("right", xyz=plan["pre_grasp_xyz"], linear=True, allow_waist=True,
                              palm_mode=plan["palm_mode"], target_rot=plan["target_rot"],
                              min_z_pelvis=float(fk["right_palm_xyz"][2]) + .035)
        self.assertFalse(deep_bad["ok"])

    def test_retreat_uses_table_only_guard(self):
        d = skills()
        d.kin = Mock()
        d.kin.guard_hand_approach.side_effect = lambda *args: nullcontext()
        d._open_hand = Mock(return_value=dict(ok=True))
        d._pre_shape = Mock(return_value=dict(ok=True))
        d._wait_settled = Mock(return_value=dict(ok=True))
        d._locate_at_pregrasp = Mock(return_value=dict(ok=True, object_3d=bottle()))
        d._validate_relocalized_plan = Mock(return_value=None)
        d._tactile = Mock(side_effect=[dict(ok=False, error="PARTIAL_CONTACT"), dict(ok=True)])
        d.verify_grasp = Mock(return_value=dict(ok=True, verdict="GRASPED"))
        d._palm = Mock(return_value=(np.array([.364, .186, .022]), np.eye(3)))
        d._commanded_palm = lambda side: d._palm(side)
        d.move_arm = Mock(side_effect=lambda side, xyz, **kw: (d._palm.__setattr__("return_value", (np.array(xyz), np.eye(3))), dict(ok=True))[1])
        d.hands = Mock()
        d._hand_call = Mock(return_value=dict(ok=True))
        res = d.pick_object("left", bottle(), enable_fk_trim=False, enable_wrist_align=False, max_retries=1)
        self.assertTrue(res["ok"], res)
        # First retry stage is open -> retreat, which must pass obj_geom=None.
        retreat_guard = [c.args for c in d.kin.guard_hand_approach.call_args_list if c.args[3] is None]
        self.assertTrue(retreat_guard, d.kin.guard_hand_approach.call_args_list)

    def test_fk_trim_shifts_virtual_guard_by_lag_z_and_guards_real_hand(self):
        d = skills()
        d.kin = Mock()
        d.kin.guard_hand_approach.side_effect = lambda *args: nullcontext()
        d.kin.hand_geom_clearance.return_value = dict(min_table_clearance_m=.012, min_obj_clearance_m=.01)
        d._state = Mock(return_value=dict(index=1, body_q=np.zeros(29), base_quat=[1., 0., 0., 0.]))
        d._wait_settled = Mock(return_value=dict(ok=True, settled=True))
        # Physical palm lags +23 mm ABOVE commanded start.
        d._commanded_palm = Mock(return_value=(np.array([.37, -.15, -.005]), np.eye(3)))
        d._palm = Mock(side_effect=[
            (np.array([.37, -.15, .018]), np.eye(3)),
            (np.array([.37, -.15, -.005]), np.eye(3)),
        ])
        d._arm_seed = Mock(return_value=(np.zeros(29), [1., 0., 0., 0.]))
        d._checked_hand_pose = Mock(return_value=(np.zeros(29), None))
        d.move_arm = Mock(return_value=dict(ok=True))
        info = d._fk_trim("right", np.array([.37, -.15, -.005]), -.006,
                          table_z=-.065, hand_q6_1000=[0, 860, 0, 0, 0, 0])
        self.assertTrue(info["ok"] and info["applied"], info)
        self.assertAlmostEqual(d.move_arm.call_args.kwargs["min_z_pelvis"], -.006 - .55 * .023, places=4)
        self.assertAlmostEqual(d.kin.guard_hand_approach.call_args.args[2], -.065 - .55 * .023, places=4)
        # Real measured hand < 4 mm must still reject immediately.
        d.kin.hand_geom_clearance.return_value = dict(min_table_clearance_m=.002, min_obj_clearance_m=.01)
        bad = d._fk_trim("right", np.array([.37, -.15, -.005]), -.006,
                         table_z=-.065, hand_q6_1000=[0, 860, 0, 0, 0, 0])
        self.assertFalse(bad["ok"])
        self.assertEqual(bad["error"], "Unsafe table clearance")

    def test_approach_bumps_side_envelope_on_live_table_clearance(self):
        d = skills()
        d.kin = Mock()
        d.kin.guard_hand_approach.side_effect = lambda *args: nullcontext()
        d._open_hand = Mock(return_value=dict(ok=True))
        d._pre_shape = Mock(return_value=dict(ok=True))
        d._tactile = Mock(return_value=dict(ok=True))
        d.verify_grasp = Mock(return_value=dict(ok=True, verdict="GRASPED"))
        d.hands = Mock()
        d._hand_call = Mock(return_value=dict(ok=True))
        d._palm = Mock(return_value=(np.array([.364, .186, .030]), np.eye(3)))
        d._commanded_palm = lambda side: d._palm(side)
        calls = []

        def move(side, xyz, **kw):
            calls.append((np.array(xyz, float), kw.get("min_z_pelvis")))
            if len(calls) == 3:
                return dict(ok=False, error="Unsafe table clearance at left_pinky_distal_link (0.0005 m)")
            d._palm.return_value = (np.array(xyz, float), np.eye(3))
            return dict(ok=True)

        d.move_arm = Mock(side_effect=move)
        cup = dict(center_xyz_m=[.38, .16, .042], table_z_m=-.008,
                   extent_xyz_m=[.062, .062, .10], recommended_primitive="p6")
        res = d.pick_object("left", cup, enable_fk_trim=False, enable_wrist_align=False, enable_relocalize=False)
        self.assertTrue(res["ok"], res)
        approach = next(s["result"] for s in res["stages"] if s["stage"] == "approach")
        self.assertAlmostEqual(approach["table_clearance_bump_m"], .008)
        self.assertAlmostEqual(calls[3][0][2] - calls[2][0][2], .008)

    def test_walk_resets_pulse_gain_and_recovers_fov_on_forward_no_color_match(self):
        d = skills()
        d.walk = Mock(return_value=dict(ok=True))
        d.turn = Mock(return_value=dict(ok=True))
        d._reachable_path = Mock(return_value=True)
        d.perception.locate.side_effect = [
            dict(ok=True, object_3d=bottle(.60, .16)),  # stall -> gain 1.35
            dict(ok=True, object_3d=bottle(.10, .16)),  # overshoot (advance < 0) -> gain resets to 1.0
            dict(ok=True, object_3d=bottle(.48, .16)),  # backed up (vx < 0) -> gain stays 1.0
            dict(ok=False, error="NO_COLOR_MATCH: blue"),
            dict(ok=True, object_3d=bottle(.38, .16)),  # recovered by gentle backup
        ]
        res = d.walk_to_reach([.60, .16, .022], target_color="blue", backend="fallback", max_steps=6)
        self.assertTrue(res["ok"] and res["visual_verified"], res)
        self.assertEqual(res["steps"][1]["pulse_gain"], 1.35)
        self.assertEqual(res["steps"][2]["pulse_gain"], 1.0)
        self.assertEqual(res["steps"][3]["pulse_gain"], 1.0)
        self.assertTrue(res["steps"][4]["fov_recovery"])
        self.assertLessEqual(res["steps"][4]["vx"], -.28)
        self.assertGreaterEqual(res["steps"][4]["duration_s"], .90)

    def test_short_cylinder_noise_keeps_15deg_rotation(self):
        from rua_test.tests.perception_scene import config
        from rua_test.skills.manipulation import compute_pregrasp_pose
        cfg = config()
        noisy_cup = dict(center_xyz_m=[.38, .16, -.010], table_z_m=-.065,
                         extent_xyz_m=[.062, .062, .112])
        plan_cup = compute_pregrasp_pose("left", noisy_cup, "p6", cfg)
        self.assertLess(plan_cup["target_rot"][0][0], .99)
        tall_bottle = dict(center_xyz_m=[.38, .16, .030], table_z_m=-.065,
                           extent_xyz_m=[.056, .056, .190])
        plan_bot = compute_pregrasp_pose("left", tall_bottle, "p1", cfg)
        np.testing.assert_allclose(plan_bot["target_rot"], np.eye(3), atol=1e-6)

    def test_high_tuck_ready_waypoint_clears_tall_bottle(self):
        from rua_test.tests.perception_scene import config
        from rua_test.core.kinematics_ik import G1KinematicsIK
        from rua_test.rua_daemon import WALK_CLEAR_UPPER17
        from rua_test.skills.manipulation import compute_pregrasp_pose
        cfg = config()
        kin = G1KinematicsIK(head_camera=cfg["head_camera"], safety=cfg["safety"])
        seed = np.zeros(29)
        seed[12:] = WALK_CLEAR_UPPER17
        obj = dict(center_xyz_m=[.343, .211, .030], table_z_m=-.065,
                   extent_xyz_m=[.056, .056, .190])
        plan = compute_pregrasp_pose("left", obj, "p1", cfg)
        ready = [.22, max(.28, abs(float(plan["pre_grasp_xyz"][1]))),
                 max(.14, float(plan["pre_grasp_xyz"][2]))]
        ik = kin.solve_arm_ik("left", ready, seed, [1., 0., 0., 0.], allow_waist=True,
                              palm_mode=plan["palm_mode"], target_rot=plan["target_rot"],
                              min_z_pelvis=plan["min_z_pelvis"])
        self.assertTrue(ik["ok"], ik)
        sw = kin.sweep_hand_clearance("left", seed, np.r_[seed[:12], ik["upper_body_mj17"]],
                                      [1., 0., 0., 0.], plan["preshape_pos_1000"],
                                      -.065, plan["obj_geom"], steps=51)
        self.assertGreater(sw["min_obj_clearance_m"], .010, sw)

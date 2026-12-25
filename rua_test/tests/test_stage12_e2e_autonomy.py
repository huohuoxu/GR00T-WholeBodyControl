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


class TestLiveAuditRegressions(unittest.TestCase):
    def test_fk_trim_clearance_candidate_tries_xy_and_exits_ok(self):
        d = skills()
        d.kin = Mock()
        d.kin.guard_hand_approach.side_effect = lambda *args: nullcontext()
        d.kin.hand_geom_clearance.return_value = dict(min_table_clearance_m=.012, min_obj_clearance_m=.01)
        d._state = Mock(return_value=dict(index=1, body_q=np.zeros(29), base_quat=[1., 0., 0., 0.]))
        d._wait_settled = Mock(return_value=dict(ok=True, settled=True))
        d._commanded_palm = Mock(return_value=(np.array([.40, -.14, -.005]), np.eye(3)))
        d._palm = Mock(return_value=(np.array([.415, -.14, .012]), np.eye(3)))
        d._arm_seed = Mock(return_value=(np.zeros(29), [1., 0., 0., 0.]))
        d.move_arm = Mock(return_value=dict(ok=True))

        # Reject descending Z candidates; accept horizontal-only fallback with clean target_rot.
        def reject_down(side, seed, quat, xyz, rot, *args, **kwargs):
            if xyz[2] < -.005 - 1e-6:
                return None, "Unsafe table clearance"
            return np.zeros(29), None

        d._checked_hand_pose = Mock(side_effect=reject_down)
        ok_xy = d._fk_trim("right", np.array([.40, -.14, -.005]), -.006,
                           target_rot=np.eye(3), table_z=-.065,
                           hand_q6_1000=[0, 860, 0, 0, 0, 0])
        self.assertTrue(ok_xy["ok"] and ok_xy["applied"], ok_xy)
        self.assertAlmostEqual(ok_xy["command_delta_m"][2], 0., places=6)
        self.assertLess(ok_xy["command_delta_m"][0], 0.)

        # If every candidate step is rejected by virtual guard after real hand passed, exit ok=True.
        d._checked_hand_pose = Mock(return_value=(None, "Unsafe table clearance"))
        d.move_arm.reset_mock()
        stopped = d._fk_trim("right", np.array([.40, -.14, -.005]), -.006,
                             target_rot=np.eye(3), table_z=-.065,
                             hand_q6_1000=[0, 860, 0, 0, 0, 0])
        self.assertTrue(stopped["ok"] and not stopped["applied"], stopped)
        self.assertEqual(stopped["reason"], "Unsafe table clearance")
        d.move_arm.assert_not_called()

        # Real physical hand < 4 mm must still fail fatally.
        d.kin.hand_geom_clearance.return_value = dict(min_table_clearance_m=.002, min_obj_clearance_m=.01)
        bad = d._fk_trim("right", np.array([.40, -.14, -.005]), -.006,
                         target_rot=np.eye(3), table_z=-.065,
                         hand_q6_1000=[0, 860, 0, 0, 0, 0])
        self.assertFalse(bad["ok"])
        self.assertEqual(bad["error"], "Unsafe table clearance")

    def test_live_height_cup_squats_restores_table_z_and_clears_follow_up_squat(self):
        from rua_test.tests.perception_scene import config as scene_cfg
        d = skills()
        d.cfg = scene_cfg()
        d.safety = d.cfg["safety"]
        d.squat = Mock(return_value=dict(ok=True))
        d._palm = Mock(return_value=(np.array([.24, .25, .04]), np.eye(3)))
        d._commanded_palm = lambda side: d._palm(side)
        d.kin = Mock()
        d.kin.guard_hand_approach.side_effect = lambda *args: nullcontext()
        d.hands = Mock()
        d._hand_call = Mock(return_value=dict(ok=True))
        d._wait_settled = Mock(return_value=dict(ok=True))
        d._validate_relocalized_plan = Mock(return_value=None)
        d._tactile = Mock(return_value=dict(ok=True))
        d.verify_grasp = Mock(return_value=dict(ok=True, verdict="GRASPED"))
        d.move_arm = Mock(side_effect=lambda side, xyz, **kw: (
            d._palm.__setattr__("return_value", (np.array(xyz), np.eye(3))),
            dict(ok=True, clamped_xyz=list(xyz)))[1])
        live_cup = dict(center_xyz_m=[.36, .25, -.010], table_z_m=-.060,
                        extent_xyz_m=[.057, .057, .10], recommended_primitive="p6")
        squatted_cup = dict(live_cup, center_xyz_m=[.36, .25, .055], table_z_m=.005)
        d.perception.locate.return_value = dict(ok=True, object_3d=squatted_cup)
        res = d.pick_object("left", live_cup, "p6", enable_fk_trim=False,
                            enable_wrist_align=False, target_color="green", enable_relocalize=True)
        self.assertTrue(res["ok"] and res["squat_assist"], res)
        self.assertAlmostEqual(res["held_object"]["table_z_m"], -.060, places=3)
        self.assertFalse(d._squatted_for_pick)

        # Simulate prior failed squat leaving _squatted_for_pick=True and squat_height=.72.
        d._squatted_for_pick = True
        d.squat_height = .72
        d._squat_dz = .065
        d._set_arm_state("left", grasp_phase="IDLE", object_info=None, support_confirmed=True)
        d.squat.reset_mock()
        res2 = d.pick_object("left", squatted_cup, "p6", enable_fk_trim=False,
                             enable_wrist_align=False, target_color="green", enable_relocalize=False)
        self.assertTrue(res2["ok"], res2)
        d.squat.assert_called_with(height_m=None)
        self.assertFalse(d._squatted_for_pick)

    def test_walk_visual_stop_hysteresis_gain_reset_and_lateral_turn_escape(self):
        d = skills()
        d.walk = Mock(return_value=dict(ok=True))
        d.turn = Mock(return_value=dict(ok=True))
        d._reachable_path = Mock(return_value=True)
        # First step overshoots slightly past 0.34 to 0.336 (moved >= 0.14) -> accepted by stop hysteresis!
        d.perception.locate.return_value = dict(ok=True, object_3d=bottle(.336, .16))
        res = d.walk_to_reach([.56, .16, .022], target_color="blue", backend="fallback")
        self.assertTrue(res["ok"] and res["visual_verified"], res)
        self.assertEqual(res["steps_taken"], 1)

        # Pure-lateral stall triggers lateral_turn_escape on the next step.
        d.walk.reset_mock()
        d.turn.reset_mock()
        d._reachable_path.return_value = True
        d.perception.locate.side_effect = [
            dict(ok=True, object_3d=bottle(.38, .28)),  # stall (moved=0.01 < 0.035) -> pulse_gain=1.35
            dict(ok=True, object_3d=bottle(.38, .16)),  # after lateral_turn_escape -> reached
        ]
        res_lat = d.walk_to_reach([.38, .29, .022], target_color="blue", backend="fallback")
        self.assertTrue(res_lat["ok"] and res_lat["visual_verified"], res_lat)
        self.assertTrue(res_lat["steps"][1].get("lateral_turn_escape"), res_lat["steps"])
        d.turn.assert_called_once()

    def test_walk_visual_resets_gain_on_large_forward_stride(self):
        d = skills()
        d.walk = Mock(return_value=dict(ok=True))
        d.turn = Mock(return_value=dict(ok=True))
        d._reachable_path = Mock(return_value=True)
        # Stall -> gain 1.35; then forward stride 0.22 m crossing aim_x=0.38 to 0.31 -> resets gain to 1.0!
        d.perception.locate.side_effect = [
            dict(ok=True, object_3d=bottle(.53, .16)),  # stall -> 1.35
            dict(ok=True, object_3d=bottle(.31, .16)),  # moved=0.22, crossed aim_x -> reset 1.0
            dict(ok=True, object_3d=bottle(.38, .16)),  # backup with gain 1.0
        ]
        res = d.walk_to_reach([.54, .16, .022], target_color="blue", backend="fallback")
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["steps"][1]["pulse_gain"], 1.35)
        self.assertEqual(res["steps"][2]["pulse_gain"], 1.0)

    def test_color_seed_uses_interior_pixel_and_boxes_flood(self):
        from rua_test.skills.perception_3d import SegmenterBackend, _color_seed_and_box
        # C-shaped yellow contour whose bbox center is an occluding hand at depth 400 mm.
        img = np.zeros((160, 160, 3), np.uint8)
        img[50:110, 50:65] = (0, 255, 255)
        img[50:65, 50:110] = (0, 255, 255)
        img[95:110, 50:110] = (0, 255, 255)
        depth = np.full((160, 160), 600, np.uint16)
        depth[66:94, 66:110] = 400  # occluding hand inside bbox center
        valid = depth > 0
        seed, box = _color_seed_and_box(img, "yellow", depth, valid)
        self.assertEqual(box, (50, 50, 109, 109))
        self.assertIsNotNone(seed)
        self.assertEqual(int(depth[seed[1], seed[0]]), 600)
        self.assertTrue(np.array_equal(img[seed[1], seed[0]], (0, 255, 255)))
        seg = SegmenterBackend({"backend": "fallback"})
        mask, *_ = seg.segment(img, depth, text_prompt="yellow", backend="depth_flood")
        # Flood must not spread far outside the padded color box or onto the 400 mm hand.
        self.assertFalse(mask[80, 80])
        self.assertFalse(mask[0, 0])

    def test_relocalize_occlusion_guard_keeps_clean_pregrasp_plan(self):
        d = skills()
        d.kin = Mock()
        d.kin.guard_hand_approach.side_effect = lambda *args: nullcontext()
        d._open_hand = Mock(return_value=dict(ok=True))
        d._pre_shape = Mock(return_value=dict(ok=True))
        d._wait_settled = Mock(return_value=dict(ok=True))
        d._validate_relocalized_plan = Mock(return_value=None)
        d._tactile = Mock(return_value=dict(ok=True))
        d.verify_grasp = Mock(return_value=dict(ok=True, verdict="GRASPED"))
        d._palm = Mock(return_value=(np.array([.37, -.10, .06]), np.eye(3)))
        d._commanded_palm = lambda side: d._palm(side)
        d.hands = Mock()
        d._hand_call = Mock(return_value=dict(ok=True))
        d.move_arm = Mock(side_effect=lambda side, xyz, **kw: (
            d._palm.__setattr__("return_value", (np.array(xyz), np.eye(3))),
            dict(ok=True, clamped_xyz=list(xyz)))[1])
        block = dict(center_xyz_m=[.376, -.097, -.048], table_z_m=-.066,
                     extent_xyz_m=[.032, .033, .036], recommended_primitive="p3")
        contaminated = dict(center_xyz_m=[.370, -.097, .055], table_z_m=-.066,
                            extent_xyz_m=[.090, .085, .120], recommended_primitive="p3")
        d.perception.locate.return_value = dict(ok=True, object_3d=contaminated)
        res = d.pick_object("right", block, "p3", enable_fk_trim=False,
                            enable_wrist_align=False, target_color="yellow", enable_relocalize=True)
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["relocalize"]["relocalize_status"], "occluded_fallback")
        self.assertTrue(res["relocalize"]["occluded"])

    def test_client_envelope_and_cardboard_schema(self):
        from rua_test.agent_api.client import envelope
        shortfall = envelope("pick_object", dict(
            ok=False, failed_stage="approach", error="APPROACH_TRACKING_SHORTFALL: XY 0.03",
            stages=[dict(stage="approach", result=dict(error_code="APPROACH_TRACKING_SHORTFALL"))]))
        self.assertEqual(shortfall["error_code"], "APPROACH_TRACKING_SHORTFALL")
        self.assertEqual(shortfall["recovery_hint"], "CHECK_CLEARANCE_WALK_TO_REACH_AND_RELOCATE")
        shallow = envelope("verify_grasp", dict(
            ok=False, verdict="PARTIAL_CONTACT", recovery_hint="RETRY_NUDGE_CLOSER",
            error="PARTIAL_CONTACT"))
        self.assertEqual(shallow["error_code"], "PARTIAL_CONTACT")
        self.assertEqual(shallow["recovery_hint"], "RETRY_NUDGE_CLOSER")

        robot = G1RuaRobot()
        robot._request = Mock(return_value=(dict(ok=True, engaged=True), 200))
        self.assertTrue(dispatch_tool_call(robot, "walk_to_reach", dict(
            target_xyz_pelvis=[.55, .16, .02], target_color="cardboard"))["ok"])
        self.assertTrue(dispatch_tool_call(robot, "pick_object", dict(
            side="left", target_xyz_or_obj3d=bottle(), target_color="cardboard"))["ok"])

    def test_sonic_waist_pitch_reg_and_adaptive_squat_keep_wrist_level(self):
        from rua_test.tests.perception_scene import config as scene_cfg
        from rua_test.core.kinematics_ik import G1KinematicsIK
        from rua_test.rua_daemon import WALK_CLEAR_UPPER17
        from rua_test.skills.manipulation import _shift_plan_xyz, _waypoint_rotation, compute_pregrasp_pose
        cfg = scene_cfg()
        kin = G1KinematicsIK(head_camera=cfg["head_camera"], safety=cfg["safety"])
        seed = np.zeros(29)
        seed[12:] = WALK_CLEAR_UPPER17
        st = dict(index=1, body_q=seed, base_quat=[1., 0., 0., 0.])

        d = skills()
        d.cfg = cfg
        d.safety = cfg["safety"]
        d.kin = kin
        d._state = Mock(return_value=st)

        # 1. ik_waist_pitch_reg=0.16 keeps waist_pitch near zero across all 4 objects.
        wp_cases = [
            ("bottle", "left", "p1", dict(center_xyz_m=[.38, .16, .030], extent_xyz_m=[.050, .050, .190], table_z_m=-.064)),
            ("cup_sq", "left", "p6", dict(center_xyz_m=[.38, .18, .110], extent_xyz_m=[.057, .057, .100], table_z_m=.060)),
            ("apple", "right", "p2", dict(center_xyz_m=[.36, -.12, -.031], extent_xyz_m=[.065, .065, .065], table_z_m=-.063)),
            ("block", "right", "p3", dict(center_xyz_m=[.39, -.10, -.048], extent_xyz_m=[.035, .035, .035], table_z_m=-.066)),
        ]
        for label, side, prim, obj in wp_cases:
            with self.subTest(case=label):
                plan = compute_pregrasp_pose(side, obj, prim, cfg)
                ik = kin.solve_arm_ik(side, plan["grasp_xyz"], seed, [1., 0., 0., 0.],
                                      allow_waist=True, palm_mode=plan["palm_mode"],
                                      target_rot=plan["target_rot"], min_z_pelvis=plan["min_z_pelvis"])
                self.assertTrue(ik["ok"], ik)
                q = np.r_[seed[:12], ik["upper_body_mj17"]]
                self.assertLess(abs(float(q[14])), .03, q[14])

        # 2. _select_pick_squat chooses deep squat for bottle/cup and None for top-angled apple/block.
        bottle_obj = dict(center_xyz_m=[.36, .16, .030], extent_xyz_m=[.050, .050, .190], table_z_m=-.064)
        cup_obj = dict(center_xyz_m=[.36, .18, -.016], extent_xyz_m=[.057, .057, .100], table_z_m=-.066)
        apple_obj = dict(center_xyz_m=[.36, -.12, -.031], extent_xyz_m=[.065, .065, .065], table_z_m=-.063)
        block_obj = dict(center_xyz_m=[.39, -.10, -.048], extent_xyz_m=[.035, .035, .035], table_z_m=-.066)

        h_bot = d._select_pick_squat("left", st, compute_pregrasp_pose("left", bottle_obj, "p1", cfg))
        h_cup = d._select_pick_squat("left", st, compute_pregrasp_pose("left", cup_obj, "p6", cfg))
        h_app = d._select_pick_squat("right", st, compute_pregrasp_pose("right", apple_obj, "p2", cfg))
        h_blk = d._select_pick_squat("right", st, compute_pregrasp_pose("right", block_obj, "p3", cfg))
        self.assertIsNotNone(h_bot)
        self.assertLessEqual(h_bot, .68)
        self.assertIsNotNone(h_cup)
        self.assertLessEqual(h_cup, .65)
        self.assertIsNone(h_app)
        self.assertIsNone(h_blk)

        # 3. Post-squat poses solve cleanly with level wrist pitch and near-zero waist pitch.
        from rua_test.skills.manipulation import _sonic_squat_shift
        for label, prim, obj, h in (("bottle", "p1", bottle_obj, h_bot), ("cup", "p6", cup_obj, h_cup)):
            with self.subTest(post_squat=label):
                dx_est, dz_est = _sonic_squat_shift(h)
                shifted = _shift_plan_xyz(compute_pregrasp_pose("left", obj, prim, cfg), [dx_est, 0., dz_est])
                cur = seed.copy()
                qg = None
                for key in ("pre_grasp_xyz", "grasp_xyz", "lift_xyz"):
                    ik = kin.solve_arm_ik("left", shifted[key], cur, [1., 0., 0., 0.],
                                          allow_waist=True, palm_mode=shifted["palm_mode"],
                                          target_rot=_waypoint_rotation(shifted, key),
                                          min_z_pelvis=shifted["min_z_pelvis"])
                    self.assertTrue(ik["ok"], (label, key, ik))
                    cur[12:] = ik["upper_body_mj17"]
                    if key == "grasp_xyz":
                        qg = cur.copy()
                self.assertLessEqual(abs(float(qg[20])), .26, qg[20])
                self.assertLess(abs(float(qg[14])), .02, qg[14])

    def test_fk_trim_lifts_recoverable_gravity_droop_upward(self):
        d = skills()
        d.kin = Mock()
        d.kin.guard_hand_approach.side_effect = lambda *args: nullcontext()
        d.kin.hand_geom_clearance.side_effect = [
            dict(min_table_clearance_m=-.004, min_obj_clearance_m=.01),
            dict(min_table_clearance_m=.008, min_obj_clearance_m=.01),
        ]
        d._state = Mock(return_value=dict(index=1, body_q=np.zeros(29), base_quat=[1., 0., 0., 0.]))
        d._wait_settled = Mock(return_value=dict(ok=True, settled=True))
        d._arm_seed = Mock(return_value=(np.zeros(29), [1., 0., 0., 0.]))
        d._checked_hand_pose = Mock(return_value=(np.zeros(29), None))
        d._commanded_palm = Mock(return_value=(np.array([.38, .16, .030]), np.eye(3)))
        d._palm = Mock(side_effect=[
            (np.array([.38, .16, .010]), np.eye(3)),
            (np.array([.38, .16, .030]), np.eye(3)),
        ])
        d.move_arm = Mock(return_value=dict(ok=True))
        info = d._fk_trim("left", np.array([.38, .16, .030]), -.015,
                          target_rot=np.eye(3), table_z=-.063,
                          hand_q6_1000=[0, 860, 0, 0, 0, 0])
        self.assertTrue(info["ok"] and info["applied"], info)
        self.assertEqual(info["steps_taken"], 1)
        self.assertGreater(d.move_arm.call_args.kwargs["xyz"][2], .030)

    def test_retreat_and_lift_apply_lag_z_to_floor(self):
        d = skills()
        d.kin = Mock()
        d.kin.guard_hand_approach.side_effect = lambda *args: nullcontext()
        d._open_hand = Mock(return_value=dict(ok=True))
        d._pre_shape = Mock(return_value=dict(ok=True))
        d._wait_settled = Mock(return_value=dict(ok=True))
        d._locate_at_pregrasp = Mock(return_value=dict(ok=True, object_3d=bottle()))
        d._validate_relocalized_plan = Mock(return_value=None)
        d._tactile = Mock(side_effect=[dict(ok=False, error="EMPTY_GRASP"), dict(ok=True)])
        d.verify_grasp = Mock(return_value=dict(ok=True, verdict="GRASPED"))
        d.hands = Mock()
        d._hand_call = Mock(return_value=dict(ok=True))
        # Physical palm lags 18 mm above commanded palm -> lag_z = 0.018.
        cmd_z = {"val": .022}
        d._commanded_palm = lambda side: (np.array([.364, .186, cmd_z["val"]]), np.eye(3))
        d._palm = lambda side: (np.array([.364, .186, cmd_z["val"] + .018]), np.eye(3))
        floors = []

        def move(side, xyz, **kw):
            floors.append((kw.get("min_z_pelvis"), kw.get("xyz", xyz)))
            return dict(ok=True, clamped_xyz=list(xyz))

        d.move_arm = Mock(side_effect=move)
        res = d.pick_object("left", bottle(), enable_fk_trim=False, enable_wrist_align=False,
                            enable_relocalize=False, max_retries=1)
        self.assertTrue(res["ok"], res)
        # Initial raise(0)/pre(1)/approach(2), retry retreat(3)/approach(4)/trial_lift(5)/lift(6).
        # Floor for bottle (table_z=-0.073) is -0.023; with lag_z=0.018 -> -0.041.
        self.assertAlmostEqual(floors[3][0], -.023 - .018, places=4)  # retreat
        self.assertAlmostEqual(floors[5][0], -.023 - .018, places=4)  # trial_lift
        self.assertAlmostEqual(floors[6][0], -.023 - .018, places=4)  # final lift

    def test_tactile_waits_for_primary_finger_seating_after_pinky_contact(self):
        d = skills()
        d._hand_call = lambda method, *args, **kwargs: method(*args, **kwargs)
        d.hands = Mock()
        seq = {"i": 0}
        samples = [
            dict(primitive_status={"left": dict(primitive="cylinder_power", stage="FORCE_HOLD")},
                 left_touch_net=[80., 0., 0., 0., 60.], left_pos_1000=[200, 860, 260, 260, 260, 250]),
            dict(primitive_status={"left": dict(primitive="cylinder_power", stage="FORCE_HOLD")},
                 left_touch_net=[90., 0., 0., 0., 65.], left_pos_1000=[180, 860, 280, 280, 280, 260]),
            dict(primitive_status={"left": dict(primitive="cylinder_power", stage="FORCE_HOLD")},
                 left_touch_net=[100., 0., 0., 0., 70.], left_pos_1000=[170, 860, 300, 300, 300, 270]),
            dict(primitive_status={"left": dict(primitive="cylinder_power", stage="FORCE_HOLD")},
                 left_touch_net=[120., 75., 50., 0., 70.], left_pos_1000=[150, 859, 340, 380, 390, 390]),
            dict(primitive_status={"left": dict(primitive="cylinder_power", stage="FORCE_HOLD")},
                 left_touch_net=[130., 85., 60., 0., 70.], left_pos_1000=[145, 859, 345, 385, 395, 395]),
            dict(primitive_status={"left": dict(primitive="cylinder_power", stage="FORCE_HOLD")},
                 left_touch_net=[135., 90., 65., 0., 70.], left_pos_1000=[140, 859, 350, 390, 400, 400]),
        ]

        def next_state():
            idx = min(seq["i"], len(samples) - 1)
            seq["i"] += 1
            return dict(samples[idx], sample_seq=seq["i"], sim_time=seq["i"] * .05, episode_id=1)

        d.hands.get_state.side_effect = next_state
        res = d._tactile("left", "cylinder_power", 3., obj_diameter_m=.051)
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["verdict"], "GRASPED")
        self.assertGreaterEqual(seq["i"], 6)

    def test_place_on_adaptive_squat_for_low_cup(self):
        from rua_test.tests.perception_scene import config as scene_cfg
        from rua_test.core.kinematics_ik import G1KinematicsIK
        from rua_test.core.kinematics_ik import rpy_to_rotmat
        from rua_test.rua_daemon import WALK_CLEAR_UPPER17
        cfg = scene_cfg()
        kin = G1KinematicsIK(head_camera=cfg["head_camera"], safety=cfg["safety"])
        seed = np.zeros(29)
        seed[12:] = WALK_CLEAR_UPPER17
        st = dict(index=1, body_q=seed, base_quat=[1., 0., 0., 0.])
        d = skills()
        d.cfg = cfg
        d.safety = cfg["safety"]
        d.kin = kin
        d.squat = Mock(return_value=dict(ok=True))
        d._state = Mock(return_value=st)
        goal = np.array([.40, .23, .003])
        above = goal + [0., 0., .10]
        h_cup = d._select_place_squat("left", st, above, goal, np.eye(3), -.013)
        self.assertIsNotNone(h_cup)
        self.assertLessEqual(h_cup, .65)
        # Top-angled palm (apple/block) must not trigger side-grasp place squat.
        top_rot = rpy_to_rotmat(-np.pi / 2, np.deg2rad(30), 0.)
        h_top = d._select_place_squat("right", st, np.array([.38, -.12, .10]),
                                      np.array([.38, -.12, .00]), top_rot, -.005)
        self.assertIsNone(h_top)

    def test_verify_grasp_post_lift_reseating_and_soft_adaptive_reflex(self):
        d = skills()
        d._hand_call = lambda method, *args, **kwargs: method(*args, **kwargs)
        d.hands = Mock()
        baseline = dict(
            mode="sim", sample_seq=1, sim_time=1.0, episode_id=1,
            blocked_channels=[], status=dict(primitive="soft_adaptive", stage="FORCE_HOLD", slip_events=0),
            primitive="soft_adaptive", stage="FORCE_HOLD",
            touch_net=[40., 30., 0., 0., 0.], pos_1000=[200, 860, 320, 350, 360, 360],
            external_touch_forces_N=None, slip_events=0, stiffness_class="medium",
            contacts=[True, True, False, False, False], holding=True, not_empty_air=True, below_endstop=True,
        )
        # During lift, contact shifts from index -> middle+ring and slip reflex boosts grip once,
        # then holds solidly with zero new slips during verify_hold -> GRASPED.
        seq = {"i": 20}
        def stable_after_lift():
            seq["i"] += 1
            return dict(
                mode="sim", sample_seq=seq["i"], sim_time=seq["i"] * .05, episode_id=1,
                primitive_status={"left": dict(primitive="soft_adaptive", stage="FORCE_HOLD", slip_events=1)},
                left_touch_net=[45., 0., 35., 30., 0.], left_pos_1000=[200, 860, 340, 330, 340, 360],
            )
        d.hands.get_state.side_effect = stable_after_lift
        res = d.verify_grasp("left", "p6", 0., .08, obj_diameter_m=.056, _baseline=baseline)
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["verdict"], "GRASPED")

        # Ongoing slip during the hold window itself must still fail as SLIPPED.
        seq2 = {"i": 20}
        def still_slipping():
            seq2["i"] += 1
            return dict(
                mode="sim", sample_seq=seq2["i"], sim_time=seq2["i"] * .05, episode_id=1,
                primitive_status={"left": dict(primitive="soft_adaptive", stage="FORCE_HOLD",
                                               slip_events=1 if seq2["i"] == 21 else 2)},
                left_touch_net=[45., 0., 35., 30., 0.], left_pos_1000=[200, 860, 340, 330, 340, 360],
            )
        d.hands.get_state.side_effect = still_slipping
        bad = d.verify_grasp("left", "p6", 0., .08, obj_diameter_m=.056, _baseline=baseline)
        self.assertFalse(bad["ok"], bad)
        self.assertEqual(bad["verdict"], "SLIPPED")

    def test_fk_trim_tries_extended_lag_z_before_half_step(self):
        d = skills()
        d.kin = Mock()
        d.kin.guard_hand_approach.side_effect = lambda *args: nullcontext()
        d.kin.hand_geom_clearance.return_value = dict(min_table_clearance_m=.014, min_obj_clearance_m=.01)
        d._state = Mock(return_value=dict(index=1, body_q=np.zeros(29), base_quat=[1., 0., 0., 0.]))
        d._wait_settled = Mock(return_value=dict(ok=True, settled=True))
        d._arm_seed = Mock(return_value=(np.zeros(29), [1., 0., 0., 0.]))
        d._commanded_palm = Mock(return_value=(np.array([.40, -.15, -.004]), np.eye(3)))
        d._palm = Mock(side_effect=[
            (np.array([.40, -.15, .018]), np.eye(3)),
            (np.array([.40, -.15, -.004]), np.eye(3)),
        ])
        # Reject primary 0.55*lag_z check, accept extended 0.90*lag_z check (c_table_z < -0.080).
        def check_pose(side, seed, quat, xyz, rot, mode, floor, hand, tbl_z, obj):
            if tbl_z > -.080:
                return None, "Unsafe table clearance"
            return np.zeros(29), None
        d._checked_hand_pose = Mock(side_effect=check_pose)
        d.move_arm = Mock(return_value=dict(ok=True))
        info = d._fk_trim("right", np.array([.40, -.15, -.004]), -.007,
                          table_z=-.066, hand_q6_1000=[0, 840, 0, 0, 180, 180])
        self.assertTrue(info["ok"] and info["applied"], info)
        self.assertEqual(info["steps_taken"], 1)
        self.assertLess(info["command_delta_m"][2], -.018)

    def test_fk_trim_uses_clean_target_rot_for_top_angled_descent_and_place_squat_checks_path(self):
        from rua_test.tests.perception_scene import config as scene_cfg
        from rua_test.core.kinematics_ik import G1KinematicsIK, rpy_to_rotmat
        from rua_test.rua_daemon import WALK_CLEAR_UPPER17
        # 1. When pitched-down rot_step violates clearance on top_angled descent,
        #    _fk_trim must fall back to clean target_rot with full Z descent instead of stalling in Z.
        d = skills()
        d.kin = Mock()
        d.kin.guard_hand_approach.side_effect = lambda *args: nullcontext()
        d.kin.hand_geom_clearance.return_value = dict(min_table_clearance_m=.020, min_obj_clearance_m=.01)
        d._state = Mock(return_value=dict(index=1, body_q=np.zeros(29), base_quat=[1., 0., 0., 0.]))
        d._wait_settled = Mock(return_value=dict(ok=True, settled=True))
        d._arm_seed = Mock(return_value=(np.zeros(29), [1., 0., 0., 0.]))
        target_rot = rpy_to_rotmat(-np.pi / 2, np.deg2rad(30), np.deg2rad(20))
        drooped_rot = rpy_to_rotmat(-np.pi / 2, np.deg2rad(15), np.deg2rad(20))
        d._commanded_palm = Mock(return_value=(np.array([.353, -.163, -.0045]), target_rot))
        d._palm = Mock(side_effect=[
            (np.array([.353, -.163, .035]), drooped_rot),
            (np.array([.353, -.163, -.0045]), target_rot),
        ])

        def reject_rotated(side, seed, quat, xyz, rot, *args, **kwargs):
            if not np.allclose(rot, target_rot, atol=1e-4):
                return None, "Unsafe table clearance"
            return np.zeros(29), None

        d._checked_hand_pose = Mock(side_effect=reject_rotated)
        d.move_arm = Mock(return_value=dict(ok=True))
        info = d._fk_trim("right", np.array([.353, -.163, -.0045]), -.0063,
                          target_rot=target_rot, table_z=-.0653,
                          hand_q6_1000=[0, 880, 120, 120, 100, 80])
        self.assertTrue(info["ok"] and info["applied"], info)
        self.assertLess(info["command_delta_m"][2], -.015)

        # 2. _select_place_squat keeps unreachable far placements standing (x+dx > 0.518 m)
        #    while allowing safe shallow squat (h=0.72 m) at demo_goal (x=0.448 m, x+dx=0.510 m)
        #    and deeper squat (<= 0.65 m) for near low targets.
        cfg = scene_cfg()
        kin = G1KinematicsIK(head_camera=cfg["head_camera"], safety=cfg["safety"])
        seed = np.zeros(29)
        seed[12:] = WALK_CLEAR_UPPER17
        st = dict(index=1, body_q=seed, base_quat=[1., 0., 0., 0.])
        d2 = skills()
        d2.cfg = cfg
        d2.safety = cfg["safety"]
        d2.kin = kin
        d2.squat = Mock(return_value=dict(ok=True))
        d2._state = Mock(return_value=st)
        far_goal = np.array([.492, .046, .052])
        demo_goal = np.array([.448, -.015, .050])
        near_cup_goal = np.array([.400, .230, .003])
        self.assertIsNone(d2._select_place_squat("left", st, far_goal + [0., 0., .10], far_goal, np.eye(3), -.005))
        self.assertEqual(d2._select_place_squat("left", st, demo_goal + [0., 0., .10], demo_goal, np.eye(3), -.004), .72)
        h_cup = d2._select_place_squat("left", st, near_cup_goal + [0., 0., .10], near_cup_goal, np.eye(3), -.013)
        self.assertIsNotNone(h_cup)
        self.assertLessEqual(h_cup, .65)

    def test_do_squat_and_relocalize_reject_corrupted_table_plane_jump(self):
        from rua_test.tests.perception_scene import config as scene_cfg
        from rua_test.core.kinematics_ik import G1KinematicsIK
        from rua_test.rua_daemon import WALK_CLEAR_UPPER17
        cfg = scene_cfg()
        kin = G1KinematicsIK(head_camera=cfg["head_camera"], safety=cfg["safety"])
        seed = np.zeros(29)
        seed[12:] = WALK_CLEAR_UPPER17
        d = skills()
        d.cfg = cfg
        d.safety = cfg["safety"]
        d.kin = kin
        d._state = Mock(return_value=dict(index=1, body_q=seed, base_quat=[1., 0., 0., 0.], yaw_rel_init_rad=0.))
        d.squat = Mock(return_value=dict(ok=True))
        d._palm = Mock(return_value=(np.array([.24, .22, .20]), np.eye(3)))
        d._commanded_palm = lambda side: d._palm(side)
        d._open_hand = Mock(return_value=dict(ok=True))
        d._pre_shape = Mock(return_value=dict(ok=True))
        d._wait_settled = Mock(return_value=dict(ok=True))
        d._validate_relocalized_plan = Mock(return_value=None)
        d._tactile = Mock(return_value=dict(ok=True))
        d.verify_grasp = Mock(return_value=dict(ok=True, verdict="GRASPED"))
        d.hands = Mock()
        d._hand_call = Mock(return_value=dict(ok=True))
        d.move_arm = Mock(side_effect=lambda side, xyz, **kw: (
            d._palm.__setattr__("return_value", (np.array(xyz), np.eye(3))),
            dict(ok=True, clamped_xyz=list(xyz)))[1])

        cup = dict(center_xyz_m=[.36, .20, -.016], table_z_m=-.066,
                   extent_xyz_m=[.057, .057, .100], recommended_primitive="p6")
        # 1. Post-squat detect returns a corrupted table_z_m (>30 mm jump from shifted ref)
        #    and relocalize returns a vertically crushed extent (new_ext[2] < 0.50 * prev_ext[2]).
        from rua_test.skills.manipulation import _sonic_squat_shift
        expected_tbl = -.066 + _sonic_squat_shift(.62)[1]
        squat_det = dict(center_xyz_m=[.437, .20, .069], table_z_m=expected_tbl + .045,
                         extent_xyz_m=[.057, .057, .100], recommended_primitive="p6")
        crushed_det = dict(center_xyz_m=[.437, .20, .069], table_z_m=expected_tbl,
                           extent_xyz_m=[.057, .057, .040], recommended_primitive="p6")
        d.perception.locate.side_effect = [
            dict(ok=True, object_3d=squat_det),
            dict(ok=True, object_3d=crushed_det),
        ]
        res = d.pick_object("left", cup, "p6", enable_fk_trim=False,
                            enable_wrist_align=False, target_color="green", enable_relocalize=True)
        self.assertTrue(res["ok"], res)
        sq_stage = next(s["result"] for s in res["stages"] if s["stage"] == "squat")
        self.assertAlmostEqual(sq_stage["post_squat_table_z_m"], expected_tbl, places=2)
        self.assertEqual(res["relocalize"]["relocalize_status"], "occluded_fallback")
        self.assertTrue(res["relocalize"]["occluded"])

    def test_fk_trim_blocks_downward_z_when_real_clearance_below_10mm(self):
        d = skills()
        d.kin = Mock()
        d.kin.guard_hand_approach.side_effect = lambda *args: nullcontext()
        d.kin.hand_geom_clearance.return_value = dict(min_table_clearance_m=.008, min_obj_clearance_m=.01)
        d._state = Mock(return_value=dict(index=1, body_q=np.zeros(29), base_quat=[1., 0., 0., 0.]))
        d._wait_settled = Mock(return_value=dict(ok=True, settled=True))
        d._arm_seed = Mock(return_value=(np.zeros(29), [1., 0., 0., 0.]))
        d._checked_hand_pose = Mock(return_value=(np.zeros(29), None))
        d.move_arm = Mock(return_value=dict(ok=True))

        # Horizontal error + downward Z error with real_tbl_clr = 8 mm -> XY only, zero Z drop.
        d._commanded_palm = Mock(return_value=(np.array([.38, .16, .010]), np.eye(3)))
        d._palm = Mock(side_effect=[
            (np.array([.395, .16, .025]), np.eye(3)),
            (np.array([.38, .16, .025]), np.eye(3)),
        ])
        info = d._fk_trim("left", np.array([.38, .16, .010]), -.010,
                          target_rot=np.eye(3), table_z=-.060,
                          hand_q6_1000=[0, 860, 0, 0, 0, 0])
        self.assertTrue(info["ok"] and info["applied"], info)
        self.assertAlmostEqual(info["command_delta_m"][2], 0., places=6)
        self.assertLess(info["command_delta_m"][0], 0.)

        # Pure downward Z error with real_tbl_clr = 8 mm -> exits cleanly ok=True without moving.
        d.move_arm.reset_mock()
        d._palm = Mock(return_value=(np.array([.38, .16, .025]), np.eye(3)))
        stopped = d._fk_trim("left", np.array([.38, .16, .010]), -.010,
                             target_rot=np.eye(3), table_z=-.060,
                             hand_q6_1000=[0, 860, 0, 0, 0, 0])
        self.assertTrue(stopped["ok"] and not stopped["applied"], stopped)
        self.assertEqual(stopped["reason"], "Real table clearance margin")
        d.move_arm.assert_not_called()

    def test_walk_visual_stops_after_fov_recovery_inside_comfortable_reach(self):
        d = skills()
        d.walk = Mock(return_value=dict(ok=True))
        d.turn = Mock(return_value=dict(ok=True))
        d._reachable_path = Mock(return_value=True)
        apple = lambda x: dict(center_xyz_m=[x, -.15, -.032], table_z_m=-.065,
                               extent_xyz_m=[.055, .055, .068], recommended_primitive="p2")

        # 1. p2 top_angled accepts x = 0.445 m right after Step 1 without taking a second lunge.
        d.perception.locate.return_value = dict(ok=True, object_3d=apple(.445))
        res_p2 = d.walk_to_reach([.69, -.15, -.032], preferred_arm="right", primitive="p2",
                                 obj_3d=apple(.69), target_color="red", backend="fallback")
        self.assertTrue(res_p2["ok"] and res_p2["visual_verified"], res_p2)
        self.assertEqual(res_p2["steps_taken"], 1)

        # 2. After fov_recovery finds target at x = 0.455 m (<= 0.46 m), stop immediately!
        d.walk.reset_mock()
        d.perception.locate.side_effect = [
            dict(ok=False, error="NO_COLOR_MATCH: red"),
            dict(ok=True, object_3d=apple(.455)),
        ]
        res_fov = d.walk_to_reach([.46, -.15, -.032], preferred_arm="right", primitive="p2",
                                  obj_3d=apple(.46), target_color="red", backend="fallback")
        self.assertTrue(res_fov["ok"] and res_fov["visual_verified"], res_fov)
        self.assertEqual(res_fov["steps_taken"], 2)
        self.assertTrue(res_fov["steps"][1]["fov_recovery"])

    def test_s1_verify_hold_waits_settled_best_effort_on_live_pose(self):
        d = skills()
        d.kin = Mock()
        d.kin.guard_hand_approach.side_effect = lambda *args: nullcontext()
        d.hands = Mock()
        d._hand_call = Mock(return_value=dict(ok=True))
        d._is_live_pose = Mock(return_value=True)
        d._state = Mock(return_value=dict(index=1, body_q=np.zeros(29), base_quat=[1., 0., 0., 0.]))
        d._palm = Mock(return_value=(np.array([.38, .16, .02]), np.eye(3)))
        d._commanded_palm = Mock(return_value=(np.array([.38, .16, .02]), np.eye(3)))
        d._open_hand = Mock(return_value=dict(ok=True))
        d._pre_shape = Mock(return_value=dict(ok=True))
        d.move_arm = Mock(side_effect=lambda side, xyz, **kw: (
            d._palm.__setattr__("return_value", (np.array(xyz, float), np.eye(3))),
            d._commanded_palm.__setattr__("return_value", (np.array(xyz, float), np.eye(3))),
            dict(ok=True))[2])
        d._tactile = Mock(return_value=dict(ok=True, primitive="soft_adaptive", slip_events=0))
        events = []

        def fake_settle(side, timeout_s=1.5):
            events.append(("settle", side, timeout_s))
            return dict(ok=False, settled=False, error="Arm did not settle in time")

        def fake_verify(*args, **kwargs):
            events.append(("verify",))
            d._finish_lift("left", True)
            return dict(ok=True, verdict="GRASPED")

        d._wait_settled = Mock(side_effect=fake_settle)
        d.verify_grasp = Mock(side_effect=fake_verify)
        cup = dict(center_xyz_m=[.38, .16, .01], table_z_m=-.04,
                   extent_xyz_m=[.057, .057, .100], recommended_primitive="p6")
        res = d.pick_object("left", cup, "p6", lift_m=.14,
                            enable_fk_trim=False, enable_wrist_align=False, enable_relocalize=False)
        self.assertTrue(res["ok"], res)
        # verify_trial runs without settle; final verify_hold settles best-effort (0.6 s)
        # before verify_grasp and ignores settle timeout.
        self.assertEqual(events, [("verify",), ("settle", "left", .6), ("verify",)])

    def test_s2_low_non_squat_aim_and_post_recovery_step_and_budget(self):
        d = skills()
        d.walk = Mock(return_value=dict(ok=True))
        d.turn = Mock(return_value=dict(ok=True))
        d._reachable_path = Mock(return_value=True)
        block = lambda x: dict(center_xyz_m=[x, -.16, -.045], table_z_m=-.065,
                               extent_xyz_m=[.036, .036, .036], recommended_primitive="p3")
        # Step 1 (forward): overshoots -> NO_COLOR_MATCH
        # Recovery 1 & 2: land back at x=0.61 m (dist ~0.205 m to aim_x=0.405)
        # Steps 4-5 (forward budget NOT starved by 2 recoveries!): conservative toward 0.42 m
        d.perception.locate.side_effect = [
            dict(ok=False, error="NO_COLOR_MATCH: yellow"),  # after fwd 1
            dict(ok=False, error="NO_COLOR_MATCH: yellow"),  # after rec 1
            dict(ok=True, object_3d=block(.61)),             # after rec 2
            dict(ok=True, object_3d=block(.51)),             # after post-rec fwd 2
            dict(ok=True, object_3d=block(.44)),             # after post-rec fwd 3 -> reachable!
        ]
        res = d.walk_to_reach([.61, -.16, -.045], preferred_arm="right", primitive="p3",
                              obj_3d=block(.61), target_color="yellow", backend="fallback",
                              max_steps=3)
        self.assertTrue(res["ok"] and res["visual_verified"], res)
        # 3 forward steps + 2 recovery steps = 5 total commands (not starved at max_steps=3).
        self.assertEqual(res["steps_taken"], 5)
        self.assertEqual(sum(1 for s in res["steps"] if s.get("fov_recovery")), 2)
        post_rec_1 = res["steps"][3]
        post_rec_2 = res["steps"][4]
        self.assertLessEqual(post_rec_1["duration_s"], .80)
        self.assertLessEqual(post_rec_2["duration_s"], .80)
        # Forward distance toward x=0.42 m: (0.61 - 0.42) = 0.19 m -> speed * dur ~ 0.19 m.
        self.assertAlmostEqual(post_rec_1["vx"] * post_rec_1["duration_s"], .19, delta=.01)
        # Step 1 aimed at x=0.405 m (not 0.380 m) -> vx*dur ~ 0.205 m, not 0.230 m.
        self.assertAlmostEqual(res["steps"][0]["vx"] * res["steps"][0]["duration_s"], .205, delta=.02)

    def test_s3_place_squat_x_cap_and_tall_bottle_horizontal_backoff(self):
        from rua_test.tests.perception_scene import config as scene_cfg
        from rua_test.core.kinematics_ik import G1KinematicsIK
        from rua_test.rua_daemon import WALK_CLEAR_UPPER17
        cfg = scene_cfg()
        kin = G1KinematicsIK(head_camera=cfg["head_camera"], safety=cfg["safety"])
        seed = np.zeros(29)
        seed[12:] = WALK_CLEAR_UPPER17
        st = dict(index=1, body_q=seed, base_quat=[1., 0., 0., 0.])
        d = skills()
        d.cfg = cfg
        d.safety = cfg["safety"]
        d.kin = kin
        d.squat = Mock(return_value=dict(ok=True))
        d._state = Mock(return_value=st)
        d._wait = Mock()
        d._wait_settled = Mock(return_value=dict(ok=True, settled=True))
        d._commanded_palm = Mock(return_value=(np.array([.435, -.015, .050]), np.eye(3)))
        d._palm = Mock(return_value=(np.array([.435, -.015, .050]), np.eye(3)))
        d._release_hand = Mock(return_value=dict(ok=True))
        d.move_arm = Mock(return_value=dict(ok=True))

        # 1. bottle at x=0.435 m triggers place_squat (0.435 + 0.083 = 0.518 <= 0.518).
        bottle_goal = np.array([.435, -.015, .050])
        h_bot = d._select_place_squat("left", st, bottle_goal + [0., 0., .10], bottle_goal, np.eye(3), -.004)
        self.assertIsNotNone(h_bot)
        self.assertAlmostEqual(h_bot, .62, places=2)

        # 2. On real kin, tall side-grasped bottle (extent_z >= 0.14) uses pure horizontal
        #    0.065 m pull-out (dz = 0.0) before vertical retract.
        held = dict(extent_xyz_m=[.056, .056, .190], obj_bottom_to_palm_z_m=.095,
                    obj_center_in_palm_local_m=[0., 0., 0.],
                    backoff_dir_palm_local=[-.7328, 0., -.6805])
        d._set_arm_state("left", grasp_phase="LIFTED_HOLDING", object_info=held)
        d._select_place_squat = Mock(return_value=None)
        res = d.place_on("left", [.435, -.015, -.053], table_z=-.054, release_clearance_m=.05)
        self.assertTrue(res["ok"], res)
        self.assertEqual([s["stage"] for s in res["stages"]], ["above", "lower", "release", "backoff", "retract"])
        goal = np.array(res["computed_release_xyz"])
        backoff_xyz = np.array(d.move_arm.call_args_list[2].kwargs["xyz"])
        self.assertAlmostEqual(float(backoff_xyz[2] - goal[2]), 0., places=6)
        self.assertAlmostEqual(float(np.linalg.norm(backoff_xyz[:2] - goal[:2])), .065, places=4)

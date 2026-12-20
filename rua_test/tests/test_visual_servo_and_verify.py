"""Phase 5 regressions with rendered wrist RGB, live IK and loopback HTTP/ZMQ."""
from concurrent.futures import ThreadPoolExecutor
from http.server import ThreadingHTTPServer
import threading
import time
import unittest
from unittest.mock import Mock, patch

import mujoco as mj
import numpy as np
import zmq

from rua_test.core.kinematics_ik import DEFAULT_MJCF_PATH, G1KinematicsIK
from rua_test.core.sonic_zmq_bridge import DEFAULT_UPPER17_MUJOCO
from rua_test.rua_cli import call_daemon
from rua_test.rua_daemon import RuaControllerDaemon, make_http_handler
from rua_test.tests.perception_scene import config

HOME = np.r_[np.zeros(12), DEFAULT_UPPER17_MUJOCO]
SCENE = DEFAULT_MJCF_PATH.with_name("scene_g1_edu_u8_rua_bench.xml")


def hand(touch, stage="FORCE_HOLD", name="p1", pos=510, slips=0):
    status = dict(primitive=name, stage=stage, slip_events=slips, stiffness_class="medium")
    return dict(primitive_status=dict(left=status), left_touch_net=touch, left_pos_1000=[pos]*6)


class TestFeedback(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kin = G1KinematicsIK(SCENE)

    def setUp(self):
        d = self.d = RuaControllerDaemon.__new__(RuaControllerDaemon)
        d.kin, d.cfg = self.kin, config()
        d.safety = d.cfg["safety"]
        d.engaged, d.upper_active = True, False
        d._lock, d._cancel = threading.Lock(), threading.Event()
        d.hands, d.sonic, d.cameras = Mock(), Mock(), Mock()
        self.q = HOME.copy()
        d.sonic.get_robot_state.return_value = dict(connected=True, body_q=self.q, base_quat=[1, 0, 0, 0],
                                                    yaw_rel_init_rad=0.)
        d.get_full_status = lambda: dict(fk=self.kin.get_fk_summary(self.q))

        def execute(path, duration, banner):
            self.q[12:] = path[-1]

        d._schedule_upper_body = execute

    def test_wrist_rendered_perturbations(self):
        m = self.kin.model
        data = mj.MjData(m)
        with mj.Renderer(m, height=480, width=640) as renderer:
            for side, body, color, sign in (("left", "target_bottle", "blue", 1),
                                             ("right", "target_apple", "red", -1)):
                camera = m.camera(side + "_wrist_camera").id
                joint = m.body(body).jntadr[0]
                ik = self.kin.solve_arm_ik(side, [.38, sign*.18, .2], HOME, allow_waist=True)
                self.assertTrue(ik["ok"])

                def render():
                    data.qpos[self.kin.body_qpos_adrs] = self.q
                    mj.mj_forward(m, data)
                    renderer.update_scene(data, camera=camera)
                    return {side + "_wrist_bgr": renderer.render()[:, :, ::-1].copy()}

                self.d.cameras.get_latest.side_effect = render
                for axis in ([1] if sign == 1 else [0, 1]):
                    for distance in (-.03, .03):
                        with self.subTest(side=side, axis=axis, distance=distance):
                            self.q[12:] = ik["upper_body_mj17"]
                            data.qpos[self.kin.body_qpos_adrs] = self.q
                            mj.mj_forward(m, data)
                            rotation = data.cam_xmat[camera].reshape(3, 3) * [1, -1, -1]
                            palm = self.d._palm(side)[0]
                            target = palm + rotation[:, axis] * distance
                            data.joint(joint).qpos[:3] = data.qpos[:3] + target
                            report = self.d.wrist_align(side, color, target_xyz_pelvis=target,
                                                        tol_px=24., max_steps=10, max_step_m=.08)
                            print(side, body, axis, distance, report["initial_err_px"],
                                  report["final_err_px"], report["steps_taken"], flush=True)
                            self.assertTrue(report["aligned"], report)
                            self.assertLess(report["final_err_px"], 25.)
                            self.assertGreater(report["initial_err_px"], 40.)
                            self.assertLessEqual(report["steps_taken"], 3)
                            nudges = np.array(report["applied_nudges_m"])
                            self.assertLessEqual(np.abs(nudges).max(), .030001)
                            observation = report["observations"][0]
                            f = 240 / np.tan(np.deg2rad(m.cam_fovy[camera] / 2))
                            depth = (target + data.qpos[:3] - data.cam_xpos[camera]) @ rotation[:, 2]
                            expected = rotation[:, :2] @ observation["error_px"] * depth / f
                            np.testing.assert_allclose(nudges[0], np.clip(expected, -.03, .03), atol=.0001)
                            self.assertGreater(nudges[0] @ (target-palm), 0)

    def test_rendered_pick_then_slip(self):
        d, m = self.d, self.kin.model
        data = mj.MjData(m)
        data.qpos[0] = .12
        mj.mj_forward(m, data)
        target = (data.body("target_bottle").xpos - data.qpos[:3]).tolist()
        d.hands.set_primitive.return_value = dict(ok=True)
        d.hands.get_state.side_effect = [hand([20]*5)]*3 + [hand([0]*5)]*20
        with mj.Renderer(m, height=480, width=640) as renderer:
            def frames():
                data.qpos[self.kin.body_qpos_adrs] = self.q
                mj.mj_forward(m, data)
                renderer.update_scene(data, camera="left_wrist_camera")
                return dict(left_wrist_bgr=renderer.render()[:, :, ::-1].copy())

            d.cameras.get_latest.side_effect = frames
            result = d.pick_object("left", target, "p1", table_z=-.073, enable_wrist_align=True,
                                   enable_fk_trim=True, target_color="blue")
        log = {s["stage"]: s["result"] for s in result["stages"]}
        self.assertEqual(result.get("failed_stage"), "verify_trial", result)
        self.assertTrue(log["approach"]["fk_trim"]["ok"])
        self.assertTrue(log["wrist_align"]["aligned"])
        self.assertTrue(log["trial_lift"]["ok"])
        self.assertEqual(log["verify_trial"]["verdict"], "SLIPPED")
        self.assertEqual(result["grasp_phase"], "LIFTED_UNCERTAIN")
        self.assertTrue(result["execution_granted"])
        self.assertEqual((result["action_id"], result["epoch"]), (1, 1))
        st = d._get_arm_state("left")
        self.assertEqual(st["holding_confidence"], "UNCERTAIN")
        self.assertFalse(st["support_confirmed"])
        d.hands.set_primitive.reset_mock()
        d.move_arm = Mock(return_value=dict(ok=True))
        self.assertTrue(d.safe_recover("left")["release_blocked"])
        d.hands.set_primitive.assert_not_called()
        d.move_arm.assert_not_called()
        recovery = d.safe_recover("left", action_id=1, epoch=1, force_open=True)
        self.assertTrue(recovery["ok"], recovery)
        d.hands.set_primitive.assert_called_once_with("left", "open", progress=0.)
        self.assertEqual(d._get_arm_state("left")["grasp_phase"], "IDLE")

    def test_failed_lift_and_release_gates(self):
        d = self.d
        d._wait = Mock()
        d._hand_lock = threading.Lock()
        d.hands.set_primitive.return_value = dict(ok=True)
        d.hands.set_preset.return_value = dict(ok=True)
        d.hands.get_state.return_value = {}
        d._tactile = Mock(return_value=dict(ok=True))
        d.move_arm = Mock(side_effect=[dict(ok=True)] * 3 + [RuntimeError("lift interrupted")])
        args = dict(side="left", target_xyz_or_obj3d=[.38, .16, .03], enable_fk_trim=False)
        result = d.pick_object(**args)
        self.assertEqual(result["failed_stage"], "trial_lift")
        self.assertEqual(result["grasp_phase"], "LIFTED_UNCERTAIN")
        d.hands.reset_mock()
        d.move_arm.reset_mock()
        blocked = d.pick_object(**args)
        self.assertEqual(blocked["failed_stage"], "open")
        self.assertFalse(blocked["execution_granted"])
        self.assertEqual(blocked["epoch"], result["epoch"])
        for preset in ("open", "rest", "pre_grasp", "pinch"):
            self.assertFalse(d.hand_command("both", preset=preset)["ok"])
        self.assertFalse(d.hand_command("left", pos_1000=[149, 900, 199, 0, 0, 0])["ok"])
        self.assertFalse(d.grasp_tactile("left")["ok"])
        for cmd in (dict(side="left", primitive="open", progress=0.),
                    dict(side="left", primitive="p0", progress=1.),
                    dict(side="both", primitive="p1", progress=.19),
                    dict(left=dict(primitive="p1", progress=.1), right=dict(primitive="p2", progress=1.))):
            self.assertFalse(d.hand_primitive(cmd)["ok"])
        self.assertFalse(d.hands.method_calls)
        d.move_arm.assert_not_called()
        self.assertTrue(d.hand_primitive(dict(side="right", primitive="p0"))["ok"])
        self.assertEqual(d._get_arm_state("left")["grasp_phase"], "LIFTED_UNCERTAIN")
        self.assertTrue(d.hand_command("left", preset="open", force_open=True)["ok"])
        self.assertEqual(d._get_arm_state("left")["grasp_phase"], "IDLE")

    def test_mixed_batch_checks_both_hands_before_sending(self):
        d = self.d
        for side in ("left", "right"):
            d._set_arm_state(side, grasp_phase="LIFTED_HOLDING", holding_confidence="CONFIRMED",
                             support_confirmed=False)
        batch = dict(left=dict(primitive="p1", progress=1.), right=dict(primitive="p0", progress=1.))
        d.hands.set_primitives_batch.return_value = dict(ok=True)
        self.assertFalse(d.hand_primitive(batch)["ok"])
        d.hands.set_primitives_batch.assert_not_called()
        self.assertTrue(d.hand_primitive(dict(batch, force_open=True))["ok"])
        d.hands.set_primitives_batch.assert_called_once()
        self.assertEqual(d._get_arm_state("left")["grasp_phase"], "LIFTED_HOLDING")
        self.assertEqual(d._get_arm_state("right")["grasp_phase"], "IDLE")

    def test_supported_recovery_cannot_be_replayed(self):
        d = self.d
        d._wait = Mock()
        d.move_arm = Mock(return_value=dict(ok=True))
        d.hands.set_primitive.return_value = dict(ok=True)
        d._tactile = Mock(return_value=dict(ok=False, error="EMPTY_GRASP"))
        result = d.pick_object("left", [.38, .16, .03], enable_fk_trim=False)
        self.assertEqual(result["failed_stage"], "hold")
        self.assertEqual(result["grasp_phase"], "CLOSED_ON_SUPPORT")
        token = dict(action_id=result["action_id"], epoch=result["epoch"])
        self.assertTrue(d.safe_recover("left", **token)["ok"])
        d.hands.set_primitive.reset_mock()
        d.move_arm.reset_mock()
        self.assertEqual(d.safe_recover("left", **token)["error"], "Stale recovery action_id/epoch")
        d.hands.set_primitive.assert_not_called()
        d.move_arm.assert_not_called()

    def test_place_requires_successful_lower(self):
        d = self.d
        d._wait = Mock()
        d._set_arm_state("left", grasp_phase="LIFTED_HOLDING", holding_confidence="CONFIRMED",
                         support_confirmed=False)
        d.hands.set_primitive.return_value = dict(ok=True)
        d.move_arm = Mock(side_effect=[dict(ok=True), dict(ok=False, error="lower failed")])
        target = [.38, .16, .03]
        self.assertEqual(d.place_on("left", target, force_open=True)["failed_stage"], "lower")
        self.assertFalse(d._get_arm_state("left")["support_confirmed"])
        d.hands.set_primitive.assert_not_called()
        d._set_arm_state("left", grasp_phase="CLOSED_ON_SUPPORT", support_confirmed=True)
        d.move_arm = Mock(side_effect=[dict(ok=True), dict(ok=False, error="lower failed")])
        self.assertEqual(d.place_on("left", target)["failed_stage"], "lower")
        self.assertTrue(d.safe_recover("left")["release_blocked"])
        d.hands.set_primitive.assert_not_called()
        d.move_arm = Mock(return_value=dict(ok=True))
        self.assertTrue(d.place_on("left", target)["ok"])
        d.hands.set_primitive.assert_called_once_with("left", "open", progress=0.)
        self.assertEqual(d._get_arm_state("left")["grasp_phase"], "IDLE")

    def test_wrist_limits_and_failed_pick(self):
        d = self.d
        image = np.zeros((480, 640, 3), np.uint8)
        image[280:320, 300:340, 0] = 255
        d.cameras.get_latest.return_value = dict(left_wrist_bgr=image)
        d.nudge_hand = Mock(return_value=dict(ok=True))
        # Use a valid arm pose above the table with a stationary image.
        self.q[12:] = self.kin.solve_arm_ik("left", [.38, .18, .1], HOME,
                                          allow_waist=True)["upper_body_mj17"]
        report = d.wrist_align("left", target_prompt="blue bottle", max_steps=20, max_step_m=1.)
        self.assertFalse(report["aligned"])
        self.assertEqual(report["steps_taken"], 3)
        self.assertLessEqual(np.max(np.abs(report["applied_nudges_m"])), .030001)
        blocked = d.wrist_align("left", "blue", table_z=.2)
        self.assertFalse(blocked["ok"])
        self.assertEqual(blocked["steps_taken"], 0)
        d.hands.set_primitive.return_value = dict(ok=True)
        d.cameras.get_latest.return_value = dict(left_wrist_bgr=image, age_s=2.)
        result = d.pick_object("left", [.38, .16, .1], "p1", table_z=-.073,
                               enable_wrist_align=True, target_color="blue")
        self.assertEqual(result["failed_stage"], "wrist_align", result)
        self.assertEqual(
            d.hands.set_primitive.call_args_list,
            [
                ((("left", "open"), {"progress": 0.})),
                ((("left", "cylinder_power"), {"progress": 0.22, "idle_pose": "pregrasp"})),
            ],
        )

    def test_wrist_single_border_clip_and_tactile_short_circuit(self):
        d = self.d
        self.q[12:] = self.kin.solve_arm_ik("left", [.38, .18, .1], HOME,
                                          allow_waist=True)["upper_body_mj17"]
        # Bottle clipped on right border (u=639) while vertically centered on pocket (v~123)
        clipped = np.zeros((480, 640, 3), np.uint8)
        clipped[105:142, 260:640, 0] = 255
        d.cameras.get_latest.return_value = dict(left_wrist_bgr=clipped)
        d.nudge_hand = Mock(return_value=dict(ok=True))
        d._hand_lock = threading.Lock()
        d._cached_hand_state = dict(touch_unit="N", left_touch=[0.0]*5, left_touch_net=[0.0]*5)
        rep_clip = d.wrist_align("left", target_color="blue", max_steps=3)
        self.assertTrue(rep_clip["ok"] and rep_clip["aligned"], rep_clip)
        self.assertEqual(rep_clip["steps_taken"], 0)
        self.assertIn(0, rep_clip["observations"][0]["clipped_axes"])

        # Tactile short-circuit when fingertips already feel the object
        offcenter = np.zeros((480, 640, 3), np.uint8)
        offcenter[300:360, 480:560, 0] = 255
        d.cameras.get_latest.return_value = dict(left_wrist_bgr=offcenter)
        d._cached_hand_state = dict(
            touch_unit="N",
            left_touch=[0.18, 0.0, 0.0, 0.0, 0.25],
            left_touch_net=[8.0, 0, 0, 0, 12.0],
            primitive_status=dict(left=dict(stage="IDLE", primitive="open")),
        )
        rep_touch = d.wrist_align("left", target_color="blue", max_steps=3)
        self.assertTrue(rep_touch["ok"] and rep_touch["aligned"], rep_touch)
        self.assertTrue(rep_touch.get("tactile_contact_short_circuit"))
        self.assertEqual(rep_touch["steps_taken"], 0)

        # Out-of-frame 3D prior with color hint falls back to visible color mask (never raises Prompt outside wrist image)
        d._cached_hand_state = dict(touch_unit="N", left_touch=[0.0]*5, left_touch_net=[0.0]*5)
        centered = np.zeros((480, 640, 3), np.uint8)
        centered[105:142, 320:360, 0] = 255
        d.cameras.get_latest.return_value = dict(left_wrist_bgr=centered)
        rep_oof = d.wrist_align("left", target_color="blue", target_xyz_pelvis=[.95, -.25, -.15], max_steps=3)
        self.assertTrue(rep_oof["ok"] and rep_oof["aligned"], rep_oof)

    def test_walk_to_reach_reserves_forward_margin(self):
        d = self.d
        d.walk = Mock(return_value=dict(ok=True))
        target = [.527, .105, .022]
        result = d.walk_to_reach(target, preferred_arm="left")
        self.assertTrue(result["ok"], result)
        self.assertFalse(result["already_reachable"])
        self.assertEqual(result["steps_taken"], 1)
        d.walk.assert_called_once()
        step = d.walk.call_args.kwargs
        self.assertGreater(step["vx"], 0)
        self.assertLessEqual(np.hypot(step["vx"], step["vy"]), d.safety["max_walk_speed_mps"])
        x = result["final_reachability"]["target_xyz_pelvis"][0]
        self.assertAlmostEqual(x, target[0] - step["vx"] * step["duration_s"])
        self.assertTrue(.38 <= x <= .42)

    def test_walk_to_reach_comfort_bounds(self):
        d = self.d
        with patch.object(d.kin, "solve_arm_ik", return_value=dict(ok=True)):
            for side, sign in (("left", 1), ("right", -1)):
                for y in (-.06, .46):
                    result = d.walk_to_reach([.38, sign * y, .022], side, max_steps=0)
                    self.assertFalse(result["final_reachability"]["reachable"], result)
            self.assertTrue(d.walk_to_reach([.46, .16, .022], max_steps=0)["already_reachable"])
            d.safety.update(comfortable_x_max_m=.40, comfortable_y_inset_m=.01)
            self.assertFalse(d.walk_to_reach([.46, .16, .022], max_steps=0)["ok"])
            self.assertTrue(d.walk_to_reach([.38, .46, .022], max_steps=0)["ok"])

    def test_fk_compliance_trim(self):
        d = self.d
        d._commanded_palm = Mock(return_value=(np.array([.430, .169, .038]), np.eye(3)))
        d._palm = Mock(return_value=(np.array([.414, .186, .056]), np.eye(3)))
        d.move_arm = Mock(return_value=dict(ok=True))
        result = d._fk_trim("left", np.array([.430, .169, .038]), -.02)
        np.testing.assert_allclose(result["command_delta_m"], [.016, -.017, -.018])
        result = d._fk_trim("left", np.array([.49, .12, .06]), -.02)
        np.testing.assert_allclose(result["command_delta_m"], [.035, -.035, .004])
        self.assertFalse(d._fk_trim("left", np.array([.419, .186, .056]), -.02)["applied"])

    def test_fk_trim_retries_inside_workspace(self):
        d = self.d
        start = np.array([.527, .169, .005])
        d._commanded_palm = Mock(return_value=(start, np.eye(3)))
        d._palm = Mock(return_value=(start - [.035, 0, -.035], np.eye(3)))
        unreachable = dict(ok=False, error="Unreachable position or orientation")
        d.move_arm = Mock(side_effect=[unreachable, dict(ok=True)])
        trim = d._fk_trim("left", start, -.02)
        self.assertTrue(trim["ok"] and trim["applied"], trim)
        full, retry = [call.kwargs["xyz"] for call in d.move_arm.call_args_list]
        self.assertTrue(start[0] < full[0] < d.safety["palm_workspace"]["x_max"])
        self.assertTrue(-.02 < full[2] < start[2])
        np.testing.assert_allclose(retry, (start + full) / 2)
        np.testing.assert_allclose(trim["command_delta_m"], retry - start)

        d.move_arm = Mock(return_value=dict(ok=False, error="Insufficient palm separation"))
        self.assertFalse(d._fk_trim("left", start, -.02)["ok"])
        d.move_arm.assert_called_once()

    def test_pick_skips_unreachable_trim_after_approach(self):
        d = self.d
        d._palm = Mock(side_effect=[d._palm("left"), (np.array([.49, .123, .022]), np.eye(3))])
        d._open_hand = Mock(return_value=dict(ok=True))
        d.hands.set_primitive.side_effect = [dict(ok=True), dict(ok=False, error="Stop after approach")]
        d._schedule_upper_body = Mock(wraps=d._schedule_upper_body)
        solve = d.kin.solve_arm_ik

        def reject_trim(*args, **kwargs):
            if kwargs["palm_mode"] == "custom_rot" and kwargs.get("target_rot") is not None:
                return dict(ok=False, error="Unreachable position or orientation", upper_body_mj17=HOME[12:])
            return solve(*args, **kwargs)

        with patch.object(d.kin, "solve_arm_ik", side_effect=reject_trim):
            result = d.pick_object("left", [.527, .105, .022], "p1", table_z=-.073, enable_fk_trim=True)
        self.assertEqual(result.get("failed_stage"), "close", result)
        self.assertEqual(d._schedule_upper_body.call_count, 3)
        trim = next(s["result"]["fk_trim"] for s in result["stages"] if s["stage"] == "approach")
        self.assertTrue(trim["ok"])
        self.assertFalse(trim["applied"])
        self.assertIn("Unreachable", trim["reason"])

    def test_tactile_verdicts(self):
        good = hand([20, 20, 0, 0, 0])
        empty = hand([0]*5, pos=950)
        for sample, verdict in [
            (empty, "EMPTY_GRASP"),
            (dict(good, external_touch_forces_N={}), "EMPTY_GRASP"),
            (hand([20]*5, pos=960), "EMPTY_GRASP"),
            (hand([20, 0, 0, 0, 0]), "PARTIAL_CONTACT"),
            (hand([0, 20, 0, 0, 0]), "PARTIAL_CONTACT"),
            (hand([20, 0, 20, 0, 0], name="p4"), "PARTIAL_CONTACT"),
            (hand([0, 18, 20, 0, 0], name="p5"), "GRASPED"),
            (dict(good, left_pos_1000=[950]*6, external_touch_forces_N=dict(
                left_thumb_touch=.8, left_index_touch=.7)), "GRASPED"),
            (good, "GRASPED"),
        ]:
            self.d.hands.get_state.return_value = sample
            result = self.d.verify_grasp("left", test_lift_m=0., hold_check_s=.01)
            self.assertEqual(result["verdict"], verdict, result)
            self.assertEqual(result["ok"], verdict == "GRASPED")
            self.assertGreaterEqual(result["samples"], 2)
            if verdict == "PARTIAL_CONTACT":
                self.assertEqual(len(result["suggested_nudge_m"]), 3)
        for lost in (empty, hand([20]*5, "ENCLOSE"), hand([20]*5, slips=1)):
            self.d.hands.get_state.side_effect = [good, lost]
            result = self.d.verify_grasp("left", test_lift_m=0, hold_check_s=.01)
            self.assertEqual(result["verdict"], "SLIPPED")
            self.assertFalse(result["ok"])

    def test_test_lift_and_recovery(self):
        self.d.hands.get_state.return_value = hand([20, 20, 0, 0, 0])
        self.d.hands.set_primitive.return_value = dict(ok=True)
        before = self.d._palm("left")[0]
        result = self.d.verify_grasp("left", hold_check_s=.02)
        self.assertTrue(result["ok"], result)
        self.assertAlmostEqual(self.d._palm("left")[0][2] - before[2], .05, delta=.002)
        self.assertEqual(self.d._get_arm_state("left")["grasp_phase"], "LIFTED_HOLDING")
        self.assertTrue(self.d.safe_recover("left")["release_blocked"])
        self.d.hands.set_primitive.assert_not_called()

    def test_idle_recovery(self):
        self.d.hands.set_primitive.return_value = dict(ok=True)
        result = self.d.safe_recover("left")
        self.assertTrue(result["ok"], result)
        self.assertEqual([s["stage"] for s in result["stages"]], ["open", "raise", "retract"])
        self.d.hands.set_primitive.assert_called_once_with("left", "open", progress=0.)


class TestAbort(unittest.TestCase):
    def test_http_abort(self):
        cfg = config()
        cfg["network"].update(sonic_cmd_bind_host="127.0.0.1", sonic_cmd_port=0)
        with patch("rua_test.rua_daemon.UnifiedCameraClient") as camera, \
             patch("rua_test.rua_daemon.UnifiedHandClient") as hands:
            camera.return_value.get_latest.return_value = dict(age_s=0, ego_depth_mm=None)
            hands.return_value.get_state.return_value = hand([20]*5)
            hands.return_value.set_primitive.return_value = dict(ok=True)
            d = RuaControllerDaemon(cfg, "sim", enable_hud=False)
        self.addCleanup(d.shutdown)
        state = dict(connected=True, body_q=HOME.copy(), base_quat=[1, 0, 0, 0],
                     yaw_rel_init_rad=.13, age_s=0)
        d.sonic.get_robot_state = lambda: state
        sub = d.sonic.ctx.socket(zmq.SUB)
        sub.setsockopt(zmq.SUBSCRIBE, b"planner")
        sub.connect(d.sonic.pub.getsockopt_string(zmq.LAST_ENDPOINT))
        self.addCleanup(sub.close)
        d.engaged = True
        arrival = []
        done = threading.Event()

        def receive():
            while not done.is_set():
                if sub.poll(30):
                    sub.recv()
                    arrival.append(time.perf_counter())

        reader = threading.Thread(target=receive, daemon=True)
        reader.start()
        self.addCleanup(reader.join)
        self.addCleanup(done.set)
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_http_handler(d))
        self.addCleanup(server.server_close)
        threading.Thread(target=server.serve_forever, args=(.02,), daemon=True).start()
        self.addCleanup(server.shutdown)
        url = f"http://127.0.0.1:{server.server_port}"
        with ThreadPoolExecutor(1) as pool:
            for path, body, active in (
                ("/walk", dict(vx=.12, duration_s=3.), lambda: d.loco_mode == 1),
                ("/move_arm", dict(side="left", xyz=[.32, .2, .1], duration_s=3.),
                 lambda: d.action_banner.startswith("MOVE_ARM")),
                ("/pick_object", dict(side="left", target_xyz_or_obj3d=[.38, .15, .02],
                                      primitive="p1"), lambda: d.action_banner.startswith("MOVE_ARM")),
            ):
                motion = pool.submit(call_daemon, url, path, body)
                until = time.monotonic() + 3.
                while not active() and not motion.done() and time.monotonic() < until:
                    time.sleep(.005)
                self.assertTrue(active(), motion.result() if motion.done() else path)
                time.sleep(.12)
                t0 = time.perf_counter()
                response = call_daemon(url, "/abort", {})
                latency = (time.perf_counter() - t0)*1000
                result = motion.result(timeout=.2)
                exit_ms = (time.perf_counter() - t0)*1000
                print(path, f"abort {latency:.3f} ms, exit {exit_ms:.3f} ms", flush=True)
                self.assertLess(latency, 100)
                self.assertTrue(response["aborted"] and response["ok"])
                self.assertTrue(result["aborted"] and not result["ok"])
                self.assertEqual(result["error_code"], "ABORTED")
                if path == "/pick_object":
                    self.assertTrue(result["execution_granted"])
                    self.assertEqual(result["grasp_phase"], "PRE_GRASP")
                    st = d.get_full_status()["arm_state"]["left"]
                    self.assertEqual((result["action_id"], result["epoch"]), (st["action_id"], st["epoch"]))
                time.sleep(.06)
                self.assertEqual(d.loco_mode, 0)
                np.testing.assert_array_equal(d.ub_q_cur, HOME[12:])
                np.testing.assert_array_equal(d.ub_v_cur, np.zeros(17))
                self.assertFalse(d._segments)
            reading, unblock = threading.Event(), threading.Event()

            def slow_read():
                if threading.current_thread() != d._hand_poll_thread:
                    reading.set()
                    unblock.wait(1.)
                return hand([20]*5)

            d.hands.get_state.side_effect = slow_read
            motion = pool.submit(call_daemon, url, "/verify_grasp", dict(side="left", test_lift_m=0.))
            self.assertTrue(reading.wait(1.))
            try:
                self.assertTrue(call_daemon(url, "/abort", {})["aborted"])
                self.assertEqual(motion.result(timeout=.15)["error_code"], "ABORTED")
            finally:
                unblock.set()
        self.assertTrue(call_daemon(url, "/walk", dict(vx=.1, duration_s=.1))["ok"])
        self.assertFalse(d._cancel.is_set())
        self.assertGreater(len(arrival), 65)
        gaps = np.diff(arrival)
        print(f"{len(arrival)} ZMQ packets, {1/gaps.mean():.3f} Hz, max gap {1000*gaps.max():.3f} ms")
        self.assertLess(gaps.max(), .1)

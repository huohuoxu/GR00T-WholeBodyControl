"""Stage 7 free-object perturbations and end-to-end safety gates. Run with MUJOCO_GL=egl."""
from concurrent.futures import ThreadPoolExecutor
from http.server import ThreadingHTTPServer
import threading
import unittest
from unittest.mock import Mock, patch

import numpy as np

from g1_edu_u8.revo2_hand.primitives import resolve_primitive_name
from gear_sonic.utils.mujoco_sim.revo2_hand_bridge import contact_force_breakdown
from rua_test.agent_api import G1RuaRobot
from rua_test.core.sonic_zmq_bridge import SonicZmqBridge
from rua_test.rua_daemon import RuaControllerDaemon, make_http_handler
from rua_test.skills.manipulation import compute_pregrasp_pose
from rua_test.skills.visual_servo import _unexpected_contact_detected
from rua_test.tests import sim_physics_fixture as fixture
from rua_test.tests.test_agent_api_and_web_console import serve
from rua_test.tests.test_stage2_geometry_and_preshape import CASES, TABLE
from rua_test.tests.test_stage3_hand_and_verify import CONFIG, benchmark, simulated_clock, skill_with


PATHS = (
    ("target_bottle", "left", "p1"),
    ("target_cup", "left", "p6"),
    ("target_cup", "left", "auto"),
    ("target_apple", "right", "p2"),
    ("target_block", "right", "p3"),
)
EXTENTS = {name: extent for name, _, _, extent in CASES}


def run_trial(name, side, plan, offset_mm):
    # Observe the fixture's existing force evaluation without changing the
    # sensor inputs to its config.yaml-driven SimHandPrimitiveController.
    loads = []

    def measure(*args):
        forces = contact_force_breakdown(*args)
        thumb = forces["by_body"].get(side + "_thumb_proximal_link")
        loads.append(thumb["target"]["normal_N"] if thumb else 0.)
        return forces

    with patch.object(fixture, "contact_force_breakdown", measure):
        result = fixture.run_benchmark(
            target_body_name=name, side=side, primitive=plan["resolved_primitive"],
            offset_mm=offset_mm, pre_offset_mm=np.array(plan["pre_offset_m"]) * 1000,
            palm_mode=plan["palm_mode"], target_rot=plan["target_rot"],
            idle_pose=plan["preshape_idle_pose"])
    result.update(thumb_proximal_peak_N=max(loads), thumb_proximal_mean_N=float(np.mean(loads)))
    return result


class TestPerturbationMatrix(unittest.TestCase):
    def test_free_object_grasps(self):
        self.assertEqual(CONFIG["sim_tactile_primitives"]["tracking_caps_1000"], [110, 65])
        rng = np.random.default_rng(20261220)
        total = 0
        print("\nPath                      Pass    1s lift min/median/max (mm)    Max slip (mm)    Peak thumb (N)")
        for name, side, code in PATHS:
            extent = EXTENTS[name]
            center = [.38, .16 if side == "left" else -.16, TABLE + extent[2] / 2]
            obj = dict(center_xyz_m=center, extent_xyz_m=extent, table_z_m=TABLE)
            plan = compute_pregrasp_pose(side, obj, code, CONFIG)
            self.assertEqual(plan["resolved_primitive"], resolve_primitive_name("p1" if code == "auto" else code))
            nominal = np.subtract(plan["grasp_xyz"], center) * 1000
            trials = []
            for seed in range(6):
                delta = np.zeros(3) if seed == 0 else rng.uniform([-6, -6, -3], [6, 6, 3])
                r = run_trial(name, side, plan, nominal + delta)
                r.update(seed=seed, delta_mm=delta.tolist())
                trials.append(r)
                r["passed"] = (r["min_lift_1s_m"] >= .110 and r["final_lift_m"] >= .110
                               and not r["unintended_support"] and r["not_thrown"]
                               and r["table_contacts_pre"] == 0)
                with self.subTest(name=name, code=code, seed=seed):
                    self.assertEqual(r["dt"], .005)
                    self.assertEqual(r["gravity"], [0., 0., -9.81])
                    self.assertEqual(r["hand_stride"], 4)
                    self.assertEqual(r["table_contacts_pre"], 0)
                    if seed == 0:
                        self.assertTrue(r["passed"], r)
            count = sum(r["passed"] for r in trials)
            total += count
            lift = [1000 * r["min_lift_1s_m"] for r in trials]
            slip = 1000 * max(r["max_slip_m"] for r in trials)
            peak = max(r["thumb_proximal_peak_N"] for r in trials)
            print(f"{name:14} {side:5} {code:4}  {count}/6    {min(lift):8.3f} / {np.median(lift):8.3f} / "
                  f"{max(lift):8.3f}    {slip:10.3f}       {peak:10.3f}", flush=True)
            with self.subTest(name=name, code=code):
                self.assertGreaterEqual(count, 4)
        print(f"Overall: {total}/30", flush=True)
        self.assertGreaterEqual(total, 27)


def hand_frame(seq, *, episode=1, holding=True):
    stage = "FORCE_HOLD" if holding else "ENCLOSE"
    return dict(mode="sim", episode_id=episode, sample_seq=seq, sim_time=seq * .05,
                primitive_status={"left": dict(stage=stage, primitive="p1")},
                left_touch_net=[20, 20, 0, 0, 0] if holding else [0] * 5,
                left_pos_1000=[350] * 6)


class TestSafetyGatesIntegration(unittest.TestCase):
    def setUp(self):
        # Run the daemon's sequencing, ownership and release checks without I/O threads.
        d = self.d = RuaControllerDaemon.__new__(RuaControllerDaemon)
        d.cfg, d.safety = CONFIG, CONFIG["safety"]
        d._lock, d._hand_lock = threading.Lock(), threading.Lock()
        d._cancel = threading.Event()
        d._cached_hand_state = {}
        d._wait = Mock()
        d._state = Mock(return_value=dict(body_q=[0.] * 29, base_quat=[1., 0., 0., 0.]))
        d.hands = Mock()
        d.hands.set_primitive.return_value = dict(ok=True)
        palm = np.array([.38, .16, .10])
        d._palm = d._commanded_palm = Mock(return_value=(palm, np.eye(3)))
        d.move_arm = Mock(return_value=dict(ok=True))
        d.cameras, d.kin = Mock(), Mock()
        d.kin.wrist_projection.return_value = (palm, palm - [0, 0, .1], np.eye(3), 300.)
        d.nudge_hand = Mock(return_value=dict(ok=True))
        self.pick = dict(side="left", target_xyz_or_obj3d=palm.tolist(), primitive="p1",
                         enable_fk_trim=False, enable_wrist_align=False)

    def test_empty_table(self):
        # Stage 3 moves the free object away but preserves genuine thumb/table contact.
        for case in CASES:
            name, side, code, _ = case
            if name not in ("target_apple", "target_block"):
                continue
            with self.subTest(name=name):
                result, samples = benchmark(case, empty=True)
                self.assertGreater(result["table_contacts_total"], 0)
                self.assertNotIn("FORCE_HOLD", [stage for _, stage in result["stages"]])
                skill = skill_with(samples)
                with simulated_clock(skill):
                    for _ in range(len(samples) // 3):
                        verdict = skill.verify_grasp(side, code, test_lift_m=0., hold_check_s=.08)
                        self.assertEqual(verdict["samples"], 3)
                        self.assertNotEqual(verdict["verdict"], "GRASPED")

    def test_stale_tactile_telemetry(self):
        for fault in ("duplicate", "regression", "reset", "fresh"):
            with self.subTest(fault=fault):
                frames = [hand_frame(i) for i in range(10, 15)]
                for frame in frames[1:]:
                    if fault == "duplicate":
                        frame["sample_seq"] = 10
                    elif fault == "regression":
                        frame["sample_seq"] = 9
                    elif fault == "reset":
                        frame["episode_id"] = 2
                skill = skill_with(frames)
                with simulated_clock(skill):
                    result = skill.verify_grasp("left", "p1", test_lift_m=0., hold_check_s=.15)
                self.assertEqual(result["ok"], fault == "fresh")
                if fault == "reset":
                    self.assertEqual(result["error"], "Episode reset during grasp verification")
                elif fault != "fresh":
                    self.assertEqual(result["samples"], 1)

    def test_sonic_skew(self):
        bridge = SonicZmqBridge.__new__(SonicZmqBridge)
        bridge._lock = threading.Lock()
        bridge._debug_history = [(10., dict(body_q=[0.] * 29))]
        for sign in (-1, 1):
            self.assertTrue(bridge.get_state_at(10. + sign * .15)["sync_ok"])
            stale = bridge.get_state_at(10. + sign * .151)
            self.assertFalse(stale["sync_ok"] or stale["connected"])

    def test_cross_client_busy(self):
        d = self.d
        d.get_full_status = Mock(return_value=dict(ok=True, engaged=True))
        d._tactile = Mock(return_value=dict(ok=True))
        lifted, resume = threading.Event(), threading.Event()

        def verify(*args, **kwargs):
            lifted.set()
            return dict(ok=resume.wait(5))

        d.verify_grasp = verify
        url = serve(self, ThreadingHTTPServer(("127.0.0.1", 0), make_http_handler(d)))
        a, b = G1RuaRobot(url, 6), G1RuaRobot(url, 2)
        with ThreadPoolExecutor(1) as pool:
            pending = pool.submit(a.pick_object, **self.pick)
            try:
                self.assertTrue(lifted.wait(3))
                before = d._get_arm_state("left")
                self.assertEqual(before["grasp_phase"], "TRIAL_LIFT")
                d.hands.set_primitive.reset_mock()
                d.move_arm.reset_mock()
                raw, status = b._request("/pick_object", self.pick, 2)
                self.assertEqual(status, 409)
                busy = b.pick_object(**self.pick)
                self.assertEqual(busy["error_code"], "BUSY")
                for response in (raw, busy["result"]):
                    self.assertIs(response["execution_granted"], False)
                    self.assertIsNone(response["action_id"])
                self.assertEqual(d._get_arm_state("left"), before)
                d.hands.set_primitive.assert_not_called()
                d.move_arm.assert_not_called()
            finally:
                resume.set()
            completed = pending.result()["result"]
        self.assertTrue(completed["ok"], completed)
        self.assertEqual(completed["action_id"], before["action_id"])
        self.assertEqual(completed["epoch"], before["epoch"])
        self.assertEqual(completed["grasp_phase"], "LIFTED_HOLDING")

    def test_trial_slip_blocks_release(self):
        d = self.d
        # Lose both opposed contacts after the three pre-lift samples.
        d.hands.get_state.side_effect = [hand_frame(i, holding=i < 3) for i in range(20)]
        with simulated_clock(d):
            result = d.pick_object(**self.pick)
        self.assertEqual(result["failed_stage"], "verify_trial")
        self.assertEqual(result["stages"][-1]["result"]["verdict"], "SLIPPED")
        before = d._get_arm_state("left")
        self.assertEqual(before["grasp_phase"], "LIFTED_UNCERTAIN")
        self.assertFalse(before["support_confirmed"])
        self.assertEqual(d.hands.set_primitive.call_args.kwargs["progress"], 1.)
        d.hands.set_primitive.reset_mock()
        blocked = d.safe_recover("left")
        self.assertFalse(blocked["ok"])
        self.assertTrue(blocked["release_blocked"])
        self.assertEqual(d._get_arm_state("left"), before)
        d.hands.set_primitive.assert_not_called()

    def test_recovery_token_cannot_be_replayed(self):
        d = self.d
        d._tactile = Mock(return_value=dict(ok=False, error="EMPTY_GRASP"))
        failed = d.pick_object(**self.pick)
        self.assertEqual(failed["grasp_phase"], "CLOSED_ON_SUPPORT")
        token = dict(action_id=failed["action_id"], epoch=failed["epoch"])
        self.assertTrue(d.safe_recover("left", **token)["ok"])
        self.assertEqual(d._get_arm_state("left")["grasp_phase"], "IDLE")
        d.hands.set_primitive.reset_mock()
        d.move_arm.reset_mock()
        replay = d.safe_recover("left", **token, force_open=True)
        self.assertFalse(replay["ok"])
        self.assertEqual(replay["error"], "Stale recovery action_id/epoch")
        d.hands.set_primitive.assert_not_called()
        d.move_arm.assert_not_called()

    def test_only_fresh_preshape_contact_stops_alignment(self):
        d = self.d
        d._cached_hand_state = dict(primitive_status={"left": dict(stage="PRE_SHAPE")},
                                    left_touch_net=[0, 20, 0, 0, 0])
        d._hand_cache_ts = 10.
        with patch("time.monotonic", return_value=10.401):
            self.assertFalse(_unexpected_contact_detected(d, "left", d.cfg["wrist_servo"]))
        with patch("time.monotonic", return_value=10.01):
            result = d.wrist_align("left", "blue")
        self.assertFalse(result["ok"] or result["aligned"])
        self.assertEqual(result["error"], "CONTACT_UNVERIFIED")
        self.assertTrue(result["contact_stop"])
        self.assertEqual(result["steps_taken"], 0)
        d.cameras.get_latest.assert_not_called()
        d.nudge_hand.assert_not_called()

    def test_single_border_clip_without_prior(self):
        image = np.zeros((480, 640, 3), np.uint8)
        image[220:260, 590:, 0] = 255
        self.d.cameras.get_latest.return_value = dict(left_wrist_bgr=image)
        result = self.d.wrist_align("left", "blue", target_xyz_pelvis=None)
        self.assertFalse(result["ok"] or result["aligned"])
        self.assertEqual(result["observations"][0]["clipped_axes"], [0])
        self.assertEqual(result["error"], "Wrist target border-clipped without 3D prior")
        self.d.nudge_hand.assert_not_called()

    def test_no_best_effort_at_42_pixels(self):
        d = self.d
        # Repeated fresh frames keep the blue centroid 42 px right of the anchor.
        d.cfg = dict(CONFIG, wrist_servo=dict(CONFIG["wrist_servo"], anchor_px={"left": [319.5, 239.5]}))
        image = np.zeros((480, 640, 3), np.uint8)
        image[220:260, 342:382, 0] = 255
        d.cameras.get_latest.side_effect = [dict(left_wrist_bgr=image, timestamp=i) for i in range(4)]
        self.pick.update(enable_wrist_align=True, target_color="blue")
        result = d.pick_object(**self.pick, enable_relocalize=False)
        self.assertFalse(result["ok"])
        self.assertEqual(result["failed_stage"], "wrist_align")
        stages = {s["stage"]: s["result"] for s in result["stages"]}
        wrist = stages["wrist_align"]
        self.assertEqual(wrist["error"], "Wrist alignment did not converge")
        self.assertEqual(wrist["final_err_px"], 42.)
        self.assertFalse(wrist["aligned"])
        self.assertNotIn("best_effort", wrist)
        self.assertNotIn("close", stages)
        self.assertEqual([call.kwargs["progress"] for call in d.hands.set_primitive.call_args_list], [0., .22])

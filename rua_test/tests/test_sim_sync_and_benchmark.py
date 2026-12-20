"""Physics-step boundaries, reset acknowledgements and offline grasp regressions."""

from concurrent.futures import ThreadPoolExecutor
import socket
import threading
import unittest
from unittest.mock import Mock, patch

import mujoco as mj
import numpy as np
import yaml

from g1_edu_u8.revo2_hand import stark1000_to_rad
from gear_sonic.utils.mujoco_sim.base_sim import DefaultEnv
from gear_sonic.utils.mujoco_sim.revo2_hand_bridge import Revo2HandZmqBridge, contact_force_breakdown
from rua_test.core.hand_client import UnifiedHandClient
from rua_test.rua_daemon import RuaControllerDaemon
from rua_test.tests.sim_physics_fixture import WBC_CONFIG, run_benchmark

PREGRASP = [0, 860, 0, 0, 0, 0]


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class TestSimulationSync(unittest.TestCase):
    def make_env(self):
        config = yaml.safe_load(WBC_CONFIG.read_text())
        env = DefaultEnv(dict(config, enable_waist=True, REVO2_ZMQ_PORT=free_port()))
        self.addCleanup(env.revo2_bridge.close)
        client = UnifiedHandClient(sim_port=env.revo2_bridge.port)
        self.addCleanup(client.close)
        return env, client

    def test_frozen_request_and_reset_do_not_change_applied_target(self):
        bridge = Revo2HandZmqBridge(port=free_port())
        self.addCleanup(bridge.close)
        sample = (1., np.zeros(6), np.zeros(6), {}, {}, {})
        bridge.update_state(*sample)
        pending = bridge._handle_request(dict(cmd="set_targets", unit="1000", left=PREGRASP))["state"]
        self.assertEqual((pending["sim_time"], pending["sample_seq"], pending["command_seq"]), (1., 1, 1))
        expected = stark1000_to_rad(PREGRASP).tolist()
        self.assertEqual(pending["left_q_requested"], expected)
        self.assertEqual(pending["left_q_applied"], [0.] * 6)
        self.assertEqual(pending["left_q_target"], [0.] * 6)
        self.assertEqual(pending["applied_command_seq"], 0)
        left, right, active, seq = bridge.get_targets_with_seq()
        self.assertTrue(active)
        self.assertEqual(len(bridge.get_targets()), 3)
        bridge.update_state(*sample, left_q_applied=left, right_q_applied=right, applied_command_seq=seq)
        reset = bridge._handle_request(dict(cmd="reset"))["state"]
        self.assertEqual(reset["left_q_requested"], [0.] * 6)
        self.assertEqual(reset["command_seq"], 2)
        self.assertEqual(reset["left_q_applied"], expected)
        self.assertEqual(reset["left_q_target"], expected)
        self.assertEqual(reset["applied_command_seq"], 1)
        self.assertEqual(pending["left_q_requested"], expected)
        self.assertEqual(pending["left_q_target"], [0.] * 6)

    def test_step_publishes_previous_control_and_velocity(self):
        env, client = self.make_env()
        model, data = env.mj_model, env.mj_data
        bottle = model.body("target_bottle").id
        adr = model.jnt_qposadr[model.body_jntadr[bottle]]
        data.qpos[adr] += .1
        client.command(left_1000=PREGRASP)
        request = env.revo2_bridge._handle_request(dict(cmd="reset_objects"))
        self.assertTrue(request["reset_requested"])
        self.assertEqual(request["episode_id"], 1)
        env.sim_step()
        first = client.get_state()
        self.assertEqual(first["episode_id"], 2)
        self.assertEqual(first["sample_seq"], 1)
        self.assertEqual(first["sim_time"], 0.)
        self.assertAlmostEqual(data.qpos[adr], model.qpos0[adr], places=4)
        self.assertEqual(first["left_q_applied"], [0.] * 6)
        self.assertEqual(first["applied_command_seq"], 0)
        applied = data.ctrl[env.left_hand_act_index].tolist()
        self.assertEqual(applied, stark1000_to_rad(PREGRASP).tolist())
        dq = data.qvel[env.left_hand_dof_adr].tolist()
        self.assertGreater(dq[1], 0)
        client.command(left_1000=[0] * 6)
        env.sim_step()
        second = client.get_state()
        self.assertEqual(second["sim_time"], .005)
        self.assertEqual(second["episode_id"], 2)
        self.assertEqual(second["sample_seq"], 2)
        self.assertEqual(second["left_dq_active"], dq)
        self.assertEqual(second["left_q_applied"], applied)
        self.assertEqual(second["left_q_requested"], [0.] * 6)
        self.assertEqual(second["applied_command_seq"], 1)
        self.assertEqual(second["command_seq"], 2)
        for key in ("right_q_applied", "right_q_requested", "right_dq_active"):
            self.assertEqual(len(second[key]), 6)
        self.assertIn("external_touch_forces_N", second)

    def test_reset_waits_for_physics_and_disarms(self):
        env, client = self.make_env()
        bridge = env.revo2_bridge
        requested = threading.Event()
        handle = bridge._handle_request

        def notify(request):
            response = handle(request)
            if request["cmd"] == "reset_objects":
                requested.set()
            return response

        bridge._handle_request = notify
        for controller in client._controllers.values():
            controller.sm.set_command("p1", 1.)
            controller.sm.stage = "FORCE_HOLD"
        with ThreadPoolExecutor(1) as executor:
            reset = executor.submit(client.reset_sim_objects, wait=True)
            self.assertTrue(requested.wait(1))
            self.assertFalse(reset.done())
            self.assertTrue(all(not c.sm.armed for c in client._controllers.values()))
            env.sim_step()
            self.assertEqual(reset.result(timeout=2), dict(ok=True, mode="sim", reset_objects=True,
                                                          prev_episode_id=1, episode_id=2))
        timeout = client.reset_sim_objects(timeout_s=.03)
        self.assertFalse(timeout["ok"])
        self.assertFalse(timeout["reset_objects"])
        self.assertEqual(timeout["episode_id"], timeout["prev_episode_id"])
        self.assertEqual(timeout["error"], "Timed out waiting for simulator episode reset")

    def test_daemon_discards_in_flight_pre_reset_touch(self):
        daemon = RuaControllerDaemon.__new__(RuaControllerDaemon)
        daemon.mode = "sim"
        daemon._lock = threading.Lock()
        daemon._hand_lock = threading.Lock()
        daemon._observe_lock = threading.Lock()
        daemon._hand_cache_epoch = 0
        daemon._running = True
        stale = dict(episode_id=1, left_touch=[2.] * 5)
        daemon._cached_hand_state = stale
        daemon.hands = Mock()
        daemon._hand_call = Mock(return_value=dict(ok=False, reset_objects=False))
        self.assertFalse(daemon.reset_sim_objects()["ok"])
        self.assertEqual(daemon.get_cached_hand_state(), stale)

        def finish_reset_during_poll():
            daemon._running = False
            daemon._hand_call.return_value = dict(ok=True, reset_objects=True, episode_id=2)
            daemon.reset_sim_objects()
            return stale

        daemon.hands.get_state.side_effect = finish_reset_during_poll
        daemon._hand_poll_loop()
        self.assertEqual(daemon.get_cached_hand_state(), {})

    def test_loop_ignores_duplicate_and_out_of_order_samples_and_disarms(self):
        for final in ((2, 6, 1.4), (1, 6, .1)):
            with self.subTest(final=final):
                client = UnifiedHandClient(sim_port=free_port())
                self.addCleanup(client.close)
                controller = client._controllers["left"]
                controller.sm.set_command("p1", 1.)
                frames = iter([(1, 3, 1.), (1, 3, 1.1), (1, 2, 1.2), (1, 4, 1.), (1, 5, 1.3), final])
                writes = []

                def request(cmd, **kwargs):
                    if cmd == "set_targets":
                        writes.append(kwargs)
                        return {}
                    ep, seq, now = next(frames)
                    if (ep, seq, now) == final:
                        client._stop.set()
                    return dict(episode_id=ep, sample_seq=seq, sim_time=now,
                                left_q_active=[0.] * 6, touch_forces_N={})

                with patch.object(client, "_sim_request", request), patch.object(
                        controller, "step", wraps=controller.step) as step:
                    client._sim_primitive_loop()
                self.assertEqual([c.args[0] for c in step.call_args_list], [1., 1.3])
                self.assertEqual(len(writes), 2)
                self.assertFalse(controller.sm.armed)


class TestPhysicsReferee(unittest.TestCase):
    def test_contact_categories_and_force_components(self):
        # One contact in each direction with a different body, including the other hand.
        model = mj.MjModel.from_xml_string("""
        <mujoco><worldbody>
          <body name="pelvis"><freejoint/><geom size=".03" pos="0 0 1"/>
            <body name="left_index_distal" pos="0 0 .04"><joint type="slide"/><geom size=".05"/></body>
            <body name="right_base_link" pos=".09 0 .04"><joint type="slide"/><geom size=".05"/></body>
          </body>
          <body name="work_table" pos="0 0 -.05"><geom size=".05"/></body>
          <body name="target_bottle" pos="-.09 0 .04"><geom size=".05"/></body>
          <body name="other" pos="0 .09 .04"><geom size=".05"/></body>
        </worldbody></mujoco>""")
        data = mj.MjData(model)
        data.qvel[1] = .1
        mj.mj_forward(model, data)
        result = contact_force_breakdown(model, data, "left", "target_bottle")
        self.assertEqual(result["by_body"], {"left_index_distal": result["totals"]})
        categories = {"target_bottle": "target", "work_table": "work_table",
                      "right_base_link": "self_robot", "other": "other_external"}
        self.assertEqual(data.ncon, 4)
        for ci, pair in enumerate(model.geom_bodyid[data.contact.geom]):
            other, = {model.body(int(i)).name for i in pair} - {"left_index_distal"}
            forces = result["totals"][categories[other]]
            f = np.empty(6)
            mj.mj_contactForce(model, data, ci, f)
            self.assertEqual(forces["count"], 1)
            self.assertGreater(forces["normal_N"], 0.)
            self.assertAlmostEqual(forces["normal_N"], f[0])
            self.assertAlmostEqual(forces["tangential_N"], np.linalg.norm(f[1:3]))
        right = contact_force_breakdown(model, data, "right")
        self.assertEqual(right["totals"]["self_robot"]["count"], 1)
        self.assertEqual(right["totals"]["work_table"]["count"], 0)

    def test_production_p1_lifts_bottle_deterministically(self):
        params = dict(target_body_name="target_bottle", side="left", primitive="p1",
                      offset_mm=[-15, 25, 0], idle_pose="pregrasp")
        result = run_benchmark(**params)
        self.assertEqual(result, run_benchmark(**params))
        self.assertEqual(result["dt"], .005)
        self.assertEqual(result["gravity"], [0., 0., -9.81])
        self.assertEqual(result["hand_stride"], 4)
        self.assertEqual(result["pre_close_target_1000"], PREGRASP)
        self.assertGreaterEqual(result["min_lift_1s_m"], .110)
        self.assertEqual(result["table_contacts_pre"], 0)
        self.assertFalse(result["unintended_support"])
        self.assertTrue(result["not_thrown"])
        self.assertGreater(result["contact_summary"]["target"]["mean_normal_N"], 0)
        self.assertEqual(len(result["distal_touch_N"]["mean"]), 5)

    def test_open_loop_replay_is_sampled_at_hand_rate(self):
        replay = Mock(return_value=PREGRASP)
        result = run_benchmark(offline_hand_trajectory=replay)
        self.assertEqual(result, run_benchmark(offline_hand_trajectory=[PREGRASP]))
        np.testing.assert_allclose([call.args[0] for call in replay.call_args_list], np.arange(375) * .02)
        self.assertTrue(result["unintended_support"])
        self.assertLess(result["min_lift_1s_m"], .01)

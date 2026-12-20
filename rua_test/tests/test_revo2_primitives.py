"""Offline behavior and wire compatibility tests. No Orin or physical hands required."""
import asyncio
from http.server import ThreadingHTTPServer
import inspect
import json
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time
import unittest
from unittest.mock import patch

import numpy as np
import yaml

from G1_deploy import g1_onboard_server as orin
from g1_edu_u8.revo2_hand import (
    PRIMITIVE_ALIASES, PRIMITIVE_SPECS, HandPrimitiveStateMachine,
    SimHandPrimitiveController, resolve_primitive_name, stark1000_to_rad,
)
from gear_sonic.utils.mujoco_sim.revo2_hand_bridge import Revo2HandZmqBridge
from rua_test.core.hand_client import UnifiedHandClient
from rua_test.rua_cli import call_daemon
from rua_test.rua_daemon import RuaControllerDaemon, make_http_handler

RUA = Path(__file__).resolve().parents[1]
POSE = [200, 860, 400, 400, 400, 400]


def step(sm, t, normal=0, pos=POSE, shear=0):
    return sm.step(t, pos, [normal] * 5, [shear] * 5, [0] * 5, ["Idle"] * 6, [0] * 6)


class TestPrimitives(unittest.TestCase):
    def test_orin_parity(self):
        self.assertEqual(PRIMITIVE_SPECS, orin.PRIMITIVE_SPECS)
        self.assertEqual(PRIMITIVE_ALIASES, orin.PRIMITIVE_ALIASES)
        self.assertEqual(len(PRIMITIVE_SPECS), 7)
        for name in PRIMITIVE_ALIASES:
            alias = name.upper().replace("_", "-")
            self.assertEqual(resolve_primitive_name(alias), orin.resolve_primitive_name(alias))
        with self.assertRaises(ValueError):
            resolve_primitive_name("p7")
        self.assertEqual(inspect.getsource(HandPrimitiveStateMachine), inspect.getsource(orin.HandPrimitiveStateMachine))

    def test_disarmed(self):
        sim = SimHandPrimitiveController("right")
        for i in range(100):
            self.assertIsNone(sim.step(i / 50, [0] * 6, [2] * 5))
        self.assertEqual(sim.sm.stage, "DISARMED")

    def test_anti_push_and_empty_air(self):
        sm = HandPrimitiveStateMachine("left")
        sm.set_command("p1", 0.25)
        self.assertEqual(step(sm, 0)["positions"], [0, 0, 320, 320, 320, 320])
        sm.set_command("p1", 1)
        self.assertEqual(step(sm, 1)["positions"], [0, 0, 880, 880, 880, 880])
        self.assertEqual(step(sm, 1.24)["positions"][:2], [0, 0])
        self.assertEqual(step(sm, 1.335)["positions"][:2], [0, 430])
        self.assertEqual(step(sm, 1.50)["positions"][:2], [240, 860])
        self.assertEqual(step(sm, 5)["stage"], "ENCLOSE")

    def test_pregrasp_aux_lock(self):
        for machine in (HandPrimitiveStateMachine, orin.HandPrimitiveStateMachine):
            sm = machine("left")
            sm.set_command("p1", .22, idle_pose="pregrasp")
            stages = set()
            for tick in range(60):
                if tick == 10:
                    sm.set_command("p1", 1., idle_pose="pregrasp")
                cmd = step(sm, tick / 50, normal=20 if tick >= 30 else 0)
                stages.add(cmd["stage"])
                self.assertEqual(cmd["positions"][1], 860)
            self.assertEqual(stages, {"PRE_SHAPE", "ENCLOSE", "FORCE_HOLD"})

    def test_pd_hold_and_clamp(self):
        sim = SimHandPrimitiveController("right", max_close_1000=900)
        sim.sm.set_command("p1", 1, force_scale=0.5)
        q = stark1000_to_rad([200, 860, 880, 880, 880, 880])
        for i in range(100):
            target = sim.step(i / 50, q, [0.6] * 5)
        self.assertEqual(sim.sm.stage, "FORCE_HOLD")
        self.assertEqual(sim.sm.last_cmd_currents[0], 170)
        self.assertEqual(target, [234, 860, 900, 900, 900, 900])
        self.assertEqual(sim.states[2], "Stall")
        sim.sm.set_command("p1", 1, force_scale=1.5)
        self.assertEqual(sim.step(2, q, [0.6] * 5)[0], 244)  # +10/tick, not a step to 302

    def test_c_aperture_and_reverse_release(self):
        sm = HandPrimitiveStateMachine("right")
        sm.set_command("p2", 0.22)
        self.assertEqual(step(sm, 0)["positions"], [0, 880, 120, 120, 100, 80])
        sm.set_command("p2", 1)
        step(sm, 0.2)
        self.assertEqual(step(sm, 0.5, 20)["stage"], "FORCE_HOLD")
        sm.set_command("p0", 1)
        self.assertEqual(step(sm, 0.6)["positions"], [0, *POSE[1:]])
        self.assertEqual(step(sm, 0.7)["stage"], "RELEASE")
        self.assertEqual(step(sm, 0.73)["stage"], "IDLE")

    def test_isolation(self):
        for code, channels in (("p3", [0, 2, 3]), ("p4", [0]), ("p5", [2, 3, 4, 5])):
            sim = SimHandPrimitiveController("left")
            sim.sm.set_command(code, 1)
            for i in range(70):
                target = sim.step(i / 50, stark1000_to_rad(POSE), [1] * 5)
            self.assertEqual([i for i, v in enumerate(sim.sm.last_cmd_currents) if v], channels)
            spec = PRIMITIVE_SPECS[sim.sm.primitive]
            for ch in spec["pos_lock_channels"]:
                self.assertEqual(target[ch], spec["enclose_pos"][ch])

    def test_probe_and_watchdog(self):
        for name, force, current in (("soft", 11, 95), ("medium", 18, 270), ("hard", 35, 420)):
            sm = HandPrimitiveStateMachine("right")
            sm.set_command("p6", 1)
            step(sm, 0)
            self.assertEqual(step(sm, 0.21, 10)["stage"], "PROBE")
            for i in range(10):
                cmd = step(sm, 0.23 + i / 50, force)
            self.assertEqual(sm.stiffness_class, name)
            self.assertEqual(cmd["currents"][0], current)
            stop = [490, 860, 950, 950, 950, 950]
            self.assertLessEqual(max(step(sm, 0.5, pos=stop)["currents"].values()), 110)
            self.assertEqual(step(sm, 0.74, pos=stop)["stage"], "FORCE_HOLD")
            self.assertEqual(step(sm, 0.76, pos=stop)["stage"], "ENCLOSE")

    def test_slip_reflex(self):
        sm = HandPrimitiveStateMachine("left")
        sm.set_command("p1", 1)
        step(sm, 0)
        step(sm, 0.5, 20)
        for i in range(10):
            cmd = step(sm, 0.52 + i / 50, 20, shear=40 * (-1)**i)
        self.assertEqual(sm.slip_events, 1)
        self.assertEqual(cmd["currents"][0], 405)


class OfflineWorker(orin.Revo2HardwareWorker):
    """Exercise the actual onboard handlers and response builder without SDK I/O."""

    def __init__(self):
        self._sm = {s: orin.HandPrimitiveStateMachine(s) for s in ("left", "right")}
        self._wake_event = None

    def get_state(self):
        state = {"primitive_status": {s: sm.status_dict() for s, sm in self._sm.items()}}
        for side in self._sm:
            state.update({f"{side}_touch_net": [0.0] * 5, f"{side}_pos_1000": [0] * 6,
                          f"{side}_currents": [0] * 6})
        return state

    async def _async_get_state(self):
        return self.get_state()

    def set_primitive(self, **kwargs):
        return asyncio.run(self._async_set_primitive(**kwargs))


def schema(value):
    if isinstance(value, dict):
        return {k: schema(v) for k, v in value.items()}
    if isinstance(value, list):
        return [schema(v) for v in value]
    return type(value)


class TestTransport(unittest.TestCase):
    def setUp(self):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        self.bridge = Revo2HandZmqBridge(port=port)
        self.addCleanup(self.bridge.close)
        self.requests = []
        self.paused = False
        handle = self.bridge._handle_request

        def record(request):
            if request["cmd"] == "set_targets":
                self.requests.append(request)
            response = handle(request)
            if not self.paused:
                response["state"]["sim_time"] = time.monotonic()
            return response

        self.bridge._handle_request = record
        self.cfg = yaml.safe_load((RUA / "config.yaml").read_text())
        self.client = UnifiedHandClient(sim_port=port, sim_tactile_primitives=self.cfg["sim_tactile_primitives"])
        self.addCleanup(self.client.close)

    def serve(self, handler):
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True).start()
        return server.server_port

    def daemon_url(self):
        daemon = RuaControllerDaemon.__new__(RuaControllerDaemon)
        daemon.cfg, daemon.mode, daemon.hands = self.cfg, "sim", self.client
        daemon._hand_lock, daemon._lock = threading.Lock(), threading.Lock()
        return f"http://127.0.0.1:{self.serve(make_http_handler(daemon))}"

    def test_http_parity(self):
        # Capture the nested handler from main without opening a production port.
        with patch.object(orin, "Revo2HardwareWorker", OfflineWorker), patch.object(
            orin, "ThreadingHTTPServer"
        ) as factory, patch.object(sys, "argv", ["server", "--hands-only"]), patch.object(orin.signal, "signal"):
            orin.main()
        port = self.serve(factory.call_args.args[1])
        real = UnifiedHandClient(mode="real", real_host="127.0.0.1", real_port=port)
        url = self.daemon_url()
        self.assertEqual(call_daemon(url, "/hand/primitives"), real.list_primitives())
        body = dict(side="right", primitive="bottle", progress=0.96, use_force_hold=False,
                    idle_pose="pregrasp", force_scale=1.1)
        self.assertEqual(call_daemon(url, "/hand/primitive", body), real.set_primitive(**body))
        batch = dict(left={"primitive": "egg", "progress": 0.8}, right={"primitive": "P0"})
        expected = real.set_primitives_batch(**batch)
        result = call_daemon(url, "/hand/primitive", batch)
        self.assertTrue(result["ok"])
        self.assertEqual(schema(result), schema(expected))
        self.assertEqual(result["left"]["primitive"], "soft_adaptive")

    def test_loop_and_manual_override(self):
        self.assertFalse(self.client.get_state()["primitive_status"]["right"]["armed"])
        time.sleep(0.06)
        self.assertEqual(self.requests, [])
        self.client.set_primitive("both", "p1")
        time.sleep(0.24)
        count = len(self.requests)
        self.assertTrue(9 <= count <= 14, count)
        self.assertTrue(all(r["unit"] == "1000" for r in self.requests))
        self.client.command(right_1000=POSE)
        marker = len(self.requests)
        time.sleep(0.08)
        self.assertGreater(len(self.requests), marker)
        self.assertTrue(all("right" not in r for r in self.requests[marker:]))
        self.assertEqual(self.client.get_state()["primitive_status"]["right"]["stage"], "DISARMED")
        self.client.close()
        self.assertFalse(self.client._thread.is_alive())
        print(f"\nStartup writes 0, {count} writes in 0.24 s, manual takeover OK")

    def test_paused_bridge_and_disconnect(self):
        self.paused = True
        self.client.set_primitive("right", "p1")
        time.sleep(0.10)
        self.assertEqual(len(self.requests), 1)
        self.bridge.close()
        time.sleep(0.05)
        start = time.monotonic()
        with self.assertLogs(level="WARNING"):
            self.client.close()
        elapsed = time.monotonic() - start
        self.assertFalse(self.client._thread.is_alive())
        self.assertLess(elapsed, 2.0)
        print(f"\nDisconnected bridge shutdown {elapsed:.3f} s")

    def test_cli_wait_and_legacy_grasp(self):
        url = self.daemon_url()
        def cli(*args):
            return json.loads(subprocess.check_output([sys.executable, RUA / "rua_cli.py", "--url", url, *args]))
        self.assertEqual(len(cli("primitives")["primitives"]), 7)
        res = cli("primitive", "--side", "right", "--name", "p1", "--progress", "1", "--wait-s", "0.08")
        self.assertEqual(res["primitive_status"]["right"]["stage"], "ENCLOSE")
        forces = {f"right_{f}_touch": 2 for f in ("thumb", "index")}
        self.bridge.update_state(1, np.zeros(6), stark1000_to_rad(POSE), {}, {}, forces)
        result = call_daemon(url, "/grasp_tactile", dict(side="right", style="pinch"))
        self.assertTrue(result["grasped"])
        self.assertEqual(result["num_fingers_in_contact"], 2)
        self.assertFalse(self.client.get_state()["primitive_status"]["right"]["armed"])

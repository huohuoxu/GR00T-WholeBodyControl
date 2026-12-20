"""Phase 6 loopback tests with a simulated daemon and rendered RGB-D."""
import base64
from concurrent.futures import ThreadPoolExecutor
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, patch
from urllib.request import Request, urlopen

import cv2
import numpy as np

from rua_test.agent_api import (G1RuaRobot, TOOL_SCHEMAS, dispatch_tool_call,
                                get_mcp_tools, get_openai_tools)
from rua_test.agent_api.demo_rua_episode import run
from rua_test.core.camera_client import UnifiedCameraClient
from rua_test.rua_daemon import RuaControllerDaemon, make_http_handler
from rua_test.skills.perception_3d import TabletopPerception
from rua_test.tests.perception_scene import config, render_scene
from rua_test.web_console.server import make_server

XYZ = [.38, .16, .03]
SIDE = {"side": "left"}
AXIS = dict(SIDE, axis_xyz=[1, 0, 0], distance_m=.05)
ARGS = {
    "engage": {}, "observe": {}, "locate_3d": {"point_uv": [300, 200]}, "get_robot_state": {},
    "walk_to": dict(dx_m=.1, dy_m=0), "walk_to_reach": dict(target_xyz_pelvis=XYZ),
    "set_torso_height": dict(height_m=.65), "look": dict(waist_pitch_rad=.1),
    "move_hand_to": dict(SIDE, xyz=XYZ), "nudge_hand": dict(SIDE, dx=.02),
    "wrist_align": dict(SIDE, target_color="blue"), "pick_object": dict(SIDE, target_xyz_or_obj3d=XYZ),
    "place_on": dict(SIDE, target_xyz=XYZ), "pull_along": AXIS, "push_along": AXIS,
    "grasp": SIDE, "release": SIDE, "verify_grasp": SIDE, "safe_recover": SIDE, "abort": {},
    "soft_stop": {}, "turn": dict(deg=15), "home_arms": {}, "reset_sim_objects": {},
}


def serve(test, server):
    thread = threading.Thread(target=server.serve_forever, args=(.02,), daemon=True)
    thread.start()
    test.addCleanup(thread.join)
    test.addCleanup(server.server_close)
    test.addCleanup(server.shutdown)
    return f"http://127.0.0.1:{server.server_port}"


def simulated_daemon():
    daemon = Mock(spec=RuaControllerDaemon)
    daemon._lock = threading.Lock()
    daemon._cancel = threading.Event()
    daemon.get_full_status.return_value = dict(ok=True, engaged=True, mode="sim", sonic_connected=True,
        base_quat_wxyz=[1, 0, 0, 0], camera_age_s=.02, has_depth=True, fk=dict(left_palm_xyz=XYZ),
        hands=dict(left_touch_net=[20]*5, primitive_status=dict(left=dict(stage="FORCE_HOLD"))))
    for name in (*ARGS, "move_arm", "walk", "squat", "hand_primitive"):
        if hasattr(daemon, name):
            getattr(daemon, name).return_value = dict(ok=True)
    daemon.engage.return_value = daemon.get_full_status.return_value
    daemon.abort.return_value = dict(ok=True, aborted=True, state=daemon.get_full_status.return_value)
    daemon.cameras = UnifiedCameraClient.__new__(UnifiedCameraClient)
    daemon.cameras._lock = threading.Lock()
    daemon.cameras._frames = dict(ego_view_bgr=np.zeros((480, 848, 3), np.uint8),
                                  left_wrist_bgr=np.zeros((480, 640, 3), np.uint8),
                                  right_wrist_bgr=np.zeros((480, 640, 3), np.uint8),
                                  ego_depth_mm=np.full((480, 848), 700, np.uint16))
    return daemon


class TestTools(unittest.TestCase):
    def setUp(self):
        self.daemon = simulated_daemon()
        self.url = serve(self, ThreadingHTTPServer(("127.0.0.1", 0), make_http_handler(self.daemon)))
        self.robot = G1RuaRobot(self.url, 3)

    def test_schemas_and_every_route(self):
        self.assertEqual(set(ARGS), set(TOOL_SCHEMAS))
        openai, mcp = get_openai_tools(), get_mcp_tools()
        self.assertEqual(len(openai), len(ARGS))
        self.assertEqual(len(mcp), len(ARGS))
        json.dumps([openai, mcp], allow_nan=False)
        aliases = dict(get_robot_state="get_full_status", walk_to="walk", set_torso_height="squat",
                       move_hand_to="move_arm", grasp="hand_primitive", release="hand_primitive")
        for entry, peer in zip(openai, mcp):
            tool = entry["function"]
            name = tool["name"]
            with self.subTest(name=name):
                self.assertEqual(entry["type"], "function")
                self.assertEqual(tool, TOOL_SCHEMAS[name])
                self.assertTrue(tool["description"])
                schema = tool["parameters"]
                self.assertEqual(peer, dict(name=name, description=tool["description"], inputSchema=schema))
                self.assertEqual(schema["type"], "object")
                self.assertFalse(schema["additionalProperties"])
                self.assertLessEqual(set(schema["required"]), set(ARGS[name]))
                self.assertLessEqual(set(ARGS[name]), set(schema["properties"]))
                method = getattr(self.daemon, aliases.get(name, name))
                method.reset_mock()
                reply = dispatch_tool_call(self.robot, name, json.dumps(ARGS[name]))
                self.assertTrue(reply["ok"], reply)
                self.assertEqual(reply["tool"], name)
                self.assertEqual(reply["recovery_hint"], "NONE")
                self.assertEqual(reply["state_summary"], dict(engaged=True, sonic_connected=True, mode="sim"))
                method.assert_called_once()
                if name in ("grasp", "release"):
                    self.assertEqual(method.call_args.args[0]["primitive"], "p1" if name == "grasp" else "p0")
        self.daemon.walk.assert_called_once_with(vx=.2, vy=0., duration_s=.5)
        self.daemon.squat.assert_called_once_with(height_m=.65)
        self.daemon.turn.assert_called_once_with(delta_deg=15.)

    def test_invalid_calls_do_not_move(self):
        for tool, args in (("_call", {}), ("pick_object", {}), ("nudge_hand", dict(SIDE, dx=True)),
                           ("move_hand_to", dict(SIDE, xyz=[1, 2])), ("grasp", dict(side="both")),
                           ("walk_to", dict(dx_m=1, dy_m=1)), ("release", "{"), ("abort", {"x": 1}),
                           ("pick_object", dict(SIDE, target_xyz_or_obj3d={"center_xyz_m": [1, 2, None]})),
                           ("nudge_hand", dict(SIDE, dx=float("nan")))):
            self.assertEqual(dispatch_tool_call(self.robot, tool, args)["error_code"], "INVALID_ARGUMENT")
        self.assertEqual(self.robot.release(None)["error_code"], "INVALID_ARGUMENT")
        self.assertFalse(self.daemon.method_calls)

    def test_normalized_errors(self):
        for code, raw in (
            ("UNREACHABLE", dict(error="Target outside IK reach after bounded approach")),
            ("EMPTY_GRASP", dict(error="hold", stages=[dict(result=dict(verdict="EMPTY_GRASP"))])),
            ("PARTIAL_CONTACT", dict(verdict="PARTIAL_CONTACT")),
            ("SLIPPED", dict(error="SLIPPED")), ("ABORTED", dict(aborted=True)),
            ("BUSY", dict(error="Another movement is in progress")),
            ("DISCONNECTED", dict(error="SONIC disconnected")),
            ("PERCEPTION_FAILED", dict(failed_stage="wrist_align", error="Missing wrist frame")),
        ):
            self.daemon.pick_object.return_value = dict(ok=False, **raw)
            reply = self.robot.pick_object("left", XYZ)
            self.assertEqual(reply["error_code"], code)
            self.assertNotEqual(reply["recovery_hint"], "NONE")
            self.assertTrue(reply["error"])
        self.daemon.pick_object.side_effect = ValueError("Object outside workspace. Walk and locate again.")
        self.assertEqual(self.robot.pick_object("left", XYZ)["error_code"], "UNREACHABLE")
        with patch.object(self.robot._http, "open", side_effect=ConnectionRefusedError("offline")):
            self.assertEqual(self.robot.observe()["error_code"], "DISCONNECTED")

    def test_demo_episode(self):
        d = self.daemon
        d.observe.side_effect = [dict(ok=True, observe_id=i, visual_color_Candidates_3d=[
            dict(color=color, pixel_uv=[i, 200], area_px=2000)]) for i, color in enumerate(
                ("blue", "blue", "purple"), 1)]
        def located(xyz, h):
            return dict(ok=True, object_3d=dict(center_xyz_m=xyz, table_z_m=-.07, extent_xyz_m=[.06, .12, h]))
        d.locate_3d.side_effect = [located([.58, .16, .03], .18), located(XYZ, .18),
                                   located([.42, -.04, -.06], .02)]
        d.pick_object.return_value = dict(ok=True, plan=dict(grasp_xyz=XYZ, lift_xyz=[.38, .16, .17]),
            stages=[dict(stage="lift", result=dict(clamped_xyz=[.38, .18, .17]))])
        d.verify_grasp.return_value = dict(ok=True, verdict="GRASPED")
        with patch("rua_test.agent_api.demo_rua_episode.time.sleep"):
            self.assertTrue(run(self.robot)["ok"])
        self.assertEqual([m[0] for m in d.method_calls if m[0] != "get_full_status"],
                         ["engage", "observe", "locate_3d", "walk_to_reach", "observe", "locate_3d",
                          "observe", "locate_3d", "pick_object", "verify_grasp", "place_on"])
        for i, call in enumerate(d.locate_3d.call_args_list, 1):
            self.assertEqual(call.kwargs["observe_id"], i)
            self.assertTrue(call.kwargs["use_last_observe"])
        self.assertEqual(d.pick_object.call_args.kwargs["target_xyz_or_obj3d"]["center_xyz_m"], XYZ)
        np.testing.assert_allclose(d.place_on.call_args.kwargs["target_xyz"], [.42, -.02, .053])

    def test_demo_rejects_real(self):
        self.daemon.get_full_status.return_value["mode"] = "real"
        with self.assertRaises(RuntimeError):
            run(self.robot)
        self.daemon.engage.assert_not_called()


class TestWeb(unittest.TestCase):
    def setUp(self):
        self.daemon = simulated_daemon()
        self.url = serve(self, ThreadingHTTPServer(("127.0.0.1", 0), make_http_handler(self.daemon)))
        self.web = serve(self, make_server(port=0, daemon_url=self.url))

    def request(self, path, body=None):
        data = None if body is None else json.dumps(body).encode()
        req = Request(self.web + path, data, {"Content-Type": "application/json"})
        with urlopen(req, timeout=3) as response:
            return json.load(response)

    def test_page_status_and_action(self):
        with urlopen(self.web, timeout=2) as response:
            page = response.read().decode()
        for label in ("ABORT E-STOP", "Pick Target", "Walk to Target", "left_wrist", "right_wrist",
                      "Reset Sim Objects", "Wrist Align", "Auto Recover", 'id="useWrist"',
                      'id="autoRecover"', 'id="resetSim"'):
            self.assertIn(label, page)
        # heldArm must only be latched in the pick_object success callback, never eagerly before send().
        before_send = page.split("send('/api/action'")[0]
        self.assertNotIn("heldArm=side", before_send)
        self.assertIn("if(tool==='pick_object'){\n      heldArm=side;", page)
        self.assertIn("if(heldArm===side)heldArm=null;", page)
        state = self.request("/api/status")
        self.assertEqual(state["base_tilt_deg"], 0)
        self.assertTrue(state["sonic_connected"])
        self.assertTrue(self.request("/api/action", dict(tool="turn", arguments=dict(deg=-15)))["ok"])
        self.daemon.turn.assert_called_once_with(delta_deg=-15.)
        reply = self.request("/api/action", dict(tool="_request"))
        self.assertEqual(reply["error_code"], "INVALID_ARGUMENT")

    def test_click_overlay(self):
        frames, pose, truth = render_scene(multi=True)
        bottle = truth["bottle"]
        u, v = bottle["point"]
        with tempfile.TemporaryDirectory() as directory:
            skill = TabletopPerception(config(), "sim", directory)

            def locate(snapshot, state, args):
                return skill.locate_3d(snapshot, state, **dict(args, backend="fallback"))

            d = self.daemon
            d.cameras._frames.update(frames)
            d.cameras._received_at = time.monotonic()
            d.sonic = Mock()
            d.sonic.get_robot_state.return_value = pose
            d.perception = Mock()
            d.perception.locate.side_effect = locate
            d.locate_3d.side_effect = lambda **kw: RuaControllerDaemon.locate_3d(d, **kw)
            reply = self.request("/api/click_3d", dict(u=u, v=v))
            self.assertTrue(reply["ok"], reply)
            result = reply["result"]
            self.assertTrue(Path(result["preview_path"]).is_file())
        args = self.daemon.locate_3d.call_args.kwargs
        self.assertEqual(args["point_uv"], [u, v])
        self.assertTrue(args["save_preview"] and args["return_jpeg"])
        obj = result["object_3d"]
        np.testing.assert_allclose(obj["center_xyz_m"], bottle["center"], atol=.02)
        self.assertEqual(obj["recommended_primitive"], "p1")
        x, y, x2, y2 = result["bbox_xyxy"]
        self.assertTrue(x <= u <= x2 and y <= v <= y2)
        image = cv2.imdecode(np.frombuffer(base64.b64decode(result["jpeg_b64"]), np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(image.shape, (480, 848, 3))
        self.assertGreater(int(image[v, u, 2]), 180)  # Yellow crosshair on a blue bottle.

    def test_abort_bypasses_blocked_action(self):
        started, release = threading.Event(), threading.Event()
        def blocking(**kwargs):
            started.set()
            release.wait(4)
            return dict(ok=True)
        def abort():
            self.daemon._cancel.set()
            return dict(ok=True, aborted=True)
        self.daemon.walk.side_effect = blocking
        self.daemon.abort.side_effect = abort
        with ThreadPoolExecutor(1) as pool:
            task = pool.submit(self.request, "/api/action", dict(tool="walk_to", arguments=ARGS["walk_to"]))
            try:
                self.assertTrue(started.wait(1))
                busy = self.request("/api/action", dict(tool="engage"))
                self.assertEqual(busy["error_code"], "BUSY")
                self.assertTrue(self.request("/api/abort", {})["result"]["aborted"])
                self.assertFalse(task.done())
            finally:
                release.set()
            self.assertEqual(task.result()["error_code"], "ABORTED")

    def test_native_jpegs(self):
        for view in ("head", "left_wrist", "right_wrist", "depth"):
            with urlopen(self.url + "/cam/" + view + ".jpg", timeout=2) as response:
                self.assertEqual(response.headers.get_content_type(), "image/jpeg")
                image = cv2.imdecode(np.frombuffer(response.read(), np.uint8), cv2.IMREAD_COLOR)
            self.assertEqual(image.shape, (480, 640 if "wrist" in view else 848, 3))
        self.daemon.render_current_hud_bgr.assert_not_called()

    def read_frame(self, response):
        self.assertEqual(response.readline(), b"--frame\r\n")
        self.assertEqual(response.readline(), b"Content-Type: image/jpeg\r\n")
        size = int(response.readline().split(b":")[1])
        self.assertEqual(response.readline(), b"\r\n")
        image = cv2.imdecode(np.frombuffer(response.read(size), np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(response.readline(), b"\r\n")
        return image

    def test_stream_recovers_from_missing_camera(self):
        frames = self.daemon.cameras._frames
        rgb = frames.pop("left_wrist_bgr")
        with urlopen(self.web + "/stream/left_wrist.mjpg", timeout=3) as response:
            for expected in (13, 0):
                frame = self.read_frame(response)
                self.assertAlmostEqual(int(frame[0, 0, 2]), expected, delta=2)
                frames["left_wrist_bgr"] = rgb

    def test_stream_rate(self):
        frames = self.daemon.cameras
        original = frames.get_view
        def next_view(view):
            frames._frames["ego_view_bgr"] += 1
            return original(view)
        frames.get_view = next_view
        samples, values = [], []
        with urlopen(self.web + "/stream/head.mjpg", timeout=3) as response:
            self.assertEqual(response.headers.get_content_type(), "multipart/x-mixed-replace")
            for _ in range(31):
                image = self.read_frame(response)
                samples.append(time.monotonic())
                values.append(int(image[0, 0, 0]))
        fps = (len(samples)-1) / (samples[-1] - samples[0])
        print(f"Loopback 848x480 MJPEG: {len(samples)} frames at {fps:.2f} fps", flush=True)
        self.assertEqual(len(set(values)), len(samples))
        self.assertGreaterEqual(fps, 15.)


class TestBestEffort(unittest.TestCase):
    def test_pick_defers_only_small_nonconvergence_to_touch(self):
        d = RuaControllerDaemon.__new__(RuaControllerDaemon)
        d.cfg = config()
        d.safety = d.cfg["safety"]
        d._state = Mock()
        d._palm = d._commanded_palm = Mock(return_value=(np.array(XYZ), None))
        d.move_arm = d._open_hand = d._tactile = Mock(return_value=dict(ok=True))
        d.hands, d._hand_call = Mock(), Mock(return_value=dict(ok=True))
        d.verify_grasp = Mock(return_value=dict(ok=False, error="SLIPPED"))
        exhausted = "Wrist alignment did not converge"
        for residual, error, close in ((42., exhausted, True), (120., exhausted, True),
                (120.01, exhausted, False), (None, exhausted, False),
                (38., "Missing, stale or invalid wrist frame", False),
                (32., "Wrist correction blocked by workspace or table", False)):
            with self.subTest(residual=residual, error=error):
                d._hand_call.reset_mock()
                strict = dict(ok=False, aligned=False, final_err_px=residual, error=error)
                d.wrist_align = Mock(return_value=strict)
                result = d.pick_object("left", XYZ, "p1", enable_wrist_align=True, enable_fk_trim=False)
                self.assertFalse(strict["ok"])
                self.assertEqual(d._hand_call.called, close)
                self.assertEqual(result["failed_stage"], "verify_hold" if close else "wrist_align")
                stage = result["stages"][4]["result"]
                self.assertFalse(stage["aligned"])
                self.assertEqual(stage.get("best_effort", False), close)
                if close:
                    self.assertEqual(result["error"], "SLIPPED")


class TestSimResetAndRecovery(unittest.TestCase):
    def test_reset_non_robot_objects_preserves_g1_state(self):
        import mujoco as mj
        from gear_sonic.utils.mujoco_sim.base_sim import DefaultEnv
        from rua_test.core.kinematics_ik import DEFAULT_MJCF_PATH

        scene = DEFAULT_MJCF_PATH.with_name("scene_g1_edu_u8_rua_bench.xml")
        env = DefaultEnv.__new__(DefaultEnv)
        env.mj_model = mj.MjModel.from_xml_path(str(scene))
        env.mj_data = mj.MjData(env.mj_model)
        mj.mj_forward(env.mj_model, env.mj_data)

        pelvis_id = mj.mj_name2id(env.mj_model, mj.mjtObj.mjOBJ_BODY, "pelvis")
        robot_root = int(env.mj_model.body_rootid[pelvis_id])
        # Perturb G1 floating base + an arm joint so we verify they are untouched.
        env.mj_data.qpos[0] += 0.12
        env.mj_data.qvel[0] = 0.05
        arm_jid = mj.mj_name2id(env.mj_model, mj.mjtObj.mjOBJ_JOINT, "left_shoulder_pitch_joint")
        arm_qadr = int(env.mj_model.jnt_qposadr[arm_jid])
        arm_dadr = int(env.mj_model.jnt_dofadr[arm_jid])
        env.mj_data.qpos[arm_qadr] = -0.45
        env.mj_data.qvel[arm_dadr] = 0.25

        # Knock over a free tabletop bottle and open the drawer slide.
        bottle_bid = mj.mj_name2id(env.mj_model, mj.mjtObj.mjOBJ_BODY, "target_bottle")
        bottle_jid = int(env.mj_model.body_jntadr[bottle_bid])
        b_qadr = int(env.mj_model.jnt_qposadr[bottle_jid])
        b_dadr = int(env.mj_model.jnt_dofadr[bottle_jid])
        env.mj_data.qpos[b_qadr : b_qadr + 7] = [0.2, 0.9, 0.15, 0.707, 0.707, 0.0, 0.0]
        env.mj_data.qvel[b_dadr : b_dadr + 6] = [1.0, -0.5, 0.2, 0.1, 0.2, 0.3]

        drawer_jid = mj.mj_name2id(env.mj_model, mj.mjtObj.mjOBJ_JOINT, "drawer_slide")
        d_qadr = int(env.mj_model.jnt_qposadr[drawer_jid])
        d_dadr = int(env.mj_model.jnt_dofadr[drawer_jid])
        env.mj_data.qpos[d_qadr] = 0.14
        env.mj_data.qvel[d_dadr] = 0.4

        saved_robot_qpos = env.mj_data.qpos.copy()
        saved_robot_qvel = env.mj_data.qvel.copy()

        count = env.reset_non_robot_objects()
        self.assertGreaterEqual(count, 2)
        np.testing.assert_allclose(env.mj_data.qpos[b_qadr : b_qadr + 7], env.mj_model.qpos0[b_qadr : b_qadr + 7])
        np.testing.assert_allclose(env.mj_data.qvel[b_dadr : b_dadr + 6], 0.0)
        self.assertAlmostEqual(float(env.mj_data.qpos[d_qadr]), float(env.mj_model.qpos0[d_qadr]))
        self.assertAlmostEqual(float(env.mj_data.qvel[d_dadr]), 0.0)

        # Every robot joint (pelvis + 29 body + Revo2 finger joints) must be bit-for-bit preserved.
        for jid in range(env.mj_model.njnt):
            if int(env.mj_model.body_rootid[int(env.mj_model.jnt_bodyid[jid])]) != robot_root:
                continue
            qadr = int(env.mj_model.jnt_qposadr[jid])
            dadr = int(env.mj_model.jnt_dofadr[jid])
            jtype = int(env.mj_model.jnt_type[jid])
            nq, nv = (7, 6) if jtype == mj.mjtJoint.mjJNT_FREE else ((4, 3) if jtype == mj.mjtJoint.mjJNT_BALL else (1, 1))
            np.testing.assert_array_equal(env.mj_data.qpos[qadr : qadr + nq], saved_robot_qpos[qadr : qadr + nq])
            np.testing.assert_array_equal(env.mj_data.qvel[dadr : dadr + nv], saved_robot_qvel[dadr : dadr + nv])

    def test_reset_sim_objects_rejects_real_mode_and_clears_observe_in_sim(self):
        d = RuaControllerDaemon.__new__(RuaControllerDaemon)
        d.mode = "real"
        d.hands = Mock()
        d._hand_call = Mock()
        res_real = d.reset_sim_objects()
        self.assertFalse(res_real["ok"])
        d._hand_call.assert_not_called()

        d.mode = "sim"
        d._lock = threading.Lock()
        d._observe_lock = threading.Lock()
        d._last_observe = {"observe_id": 7}
        d._hand_call.return_value = {"ok": True, "reset_objects": True}
        res_sim = d.reset_sim_objects()
        self.assertTrue(res_sim["ok"])
        self.assertTrue(res_sim["reset_objects"])
        self.assertIsNone(d._last_observe)
        self.assertEqual(d.action_banner, "SIM OBJECTS RESET")

    def test_zmq_bridge_reset_objects_roundtrip(self):
        import socket
        from gear_sonic.utils.mujoco_sim.revo2_hand_bridge import Revo2HandZmqBridge
        from g1_edu_u8.revo2_hand.unified_client import UnifiedHandClient

        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]

        bridge = Revo2HandZmqBridge(host="127.0.0.1", port=port)
        self.addCleanup(bridge.close)
        client = UnifiedHandClient(mode="sim", sim_host="127.0.0.1", sim_port=port)
        self.addCleanup(client.close)

        self.assertFalse(bridge.pop_reset_objects_request())
        reply = client.reset_sim_objects()
        self.assertTrue(reply["ok"])
        self.assertTrue(reply["reset_objects"])
        self.assertTrue(bridge.pop_reset_objects_request())
        self.assertFalse(bridge.pop_reset_objects_request())

        real_client = UnifiedHandClient.__new__(UnifiedHandClient)
        real_client.mode = "real"
        with self.assertRaises(RuntimeError):
            real_client.reset_sim_objects()

"""Phase 4 regressions. Only SONIC, hand transport and elapsed time are mocked."""
from http.server import ThreadingHTTPServer
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

import mujoco as mj
import numpy as np

from gear_sonic.utils.mujoco_sim.configs import SimLoopConfig
from rua_test.core.kinematics_ik import (
    DEFAULT_MJCF_PATH, REPO_ROOT, G1KinematicsIK, clamp_palm, rpy_to_rotmat, trajectory_duration,
)
from rua_test.core.sonic_zmq_bridge import DEFAULT_UPPER17_MUJOCO
from rua_test.rua_cli import call_daemon
from rua_test.rua_daemon import RuaControllerDaemon, make_http_handler
from rua_test.skills import compute_pregrasp_pose
from rua_test.skills.perception_worker import PerceptionWorker
from rua_test.tests.perception_scene import config

SCENE = DEFAULT_MJCF_PATH.with_name("scene_g1_edu_u8_rua_bench.xml")
HOME = np.r_[np.zeros(12), DEFAULT_UPPER17_MUJOCO]
FREE = ("target_bottle", "target_apple", "target_block", "target_cup")
SETTLED_X = .12
BOTTLE = dict(center_xyz_m=[.575 - SETTLED_X, .105, .022], recommended_primitive="p1", table_z_m=-.073)


class TestBenchmark(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kin = G1KinematicsIK(SCENE)
        cls.model = cls.kin.model

    def test_benchmark_physics(self):
        cfg = SimLoopConfig(wbc_version="edu_u8_rua_bench").load_wbc_yaml()
        self.assertEqual(REPO_ROOT / cfg["ROBOT_SCENE"], SCENE)
        for key in ("ego_view", "ego_depth", "left_wrist", "right_wrist"):
            cam = cfg["CAMERA_CONFIGS"][key]
            self.assertEqual((cam["width"], cam["height"]), (848 if key.startswith("ego") else 640, 480))
        m = self.model
        d = mj.MjData(m)
        mj.mj_forward(m, d)
        self.assertEqual(m.joint("drawer_slide").type[0], mj.mjtJoint.mjJNT_SLIDE)
        self.assertAlmostEqual(d.geom("table_top").xpos[0] - m.geom("table_top").size[0], .51)
        for name, x in zip(("work_table", *FREE, "target_tray", "cabinet"),
                           (.75, .575, .738, .760, .755, .615, .842)):
            self.assertAlmostEqual(d.body(name).xpos[0], x, msg=name)
        self.assertAlmostEqual(d.geom("table_top").xpos[2] + m.geom("table_top").size[2], .72)
        for name, mass, height in zip(FREE, (.16, .15, .06, .045), (.19, .068, .036, .10)):
            self.assertAlmostEqual(m.body(name).mass[0], mass)
            self.assertAlmostEqual(d.body(name).xpos[2] - height / 2, .72)
        for contact in d.contact:
            if any(m.body(m.geom_bodyid[g]).name in FREE for g in contact.geom):
                self.assertGreaterEqual(contact.dist, -1e-9)
        mj.mj_step(m, d, nstep=round(1. / m.opt.timestep))
        mj.mj_forward(m, d)
        self.assertAlmostEqual(d.time, 1.)
        for name in FREE:
            drift = d.body(name).xpos - m.body(name).pos
            print(f"{name} drift after 1 s (mm) {np.round(drift * 1000, 6)}")
            self.assertLess(abs(drift[2]), .005)
            self.assertLess(np.linalg.norm(drift[:2]), .005)
            self.assertLess(np.linalg.norm(d.body(name).cvel), .01)
        self.assertAlmostEqual(d.joint("drawer_slide").qpos[0], 0.)

    def test_mesh_clearance(self):
        # Translate the pelvis to center each target in its arm's reach zone.
        # Move unrelated loose items out of the swept volume for these isolated trials.
        k, m = self.kin, self.model
        for name, code in zip((*FREE, "table_drawer"), ("p1", "p2", "p3", "p6", "p5")):
            d = mj.MjData(m)
            mj.mj_forward(m, d)
            center = d.geom("drawer_handle").xpos if code == "p5" else d.body(name).xpos
            side = "right" if code == "p5" else "left"
            target = [.38, -.16 if side == "right" else .16, center[2] - d.qpos[2]]
            d.qpos[:2] = center[:2] - target[:2]
            for other in FREE:
                if other != name:
                    d.joint(m.body(other).jntadr[0]).qpos[0] += 1.
            plan = compute_pregrasp_pose(side, target, code, table_z=-.073)
            for point in np.linspace(plan["pre_grasp_xyz"], plan["grasp_xyz"], 12):
                ik = k.solve_arm_ik(side, point, HOME, allow_waist=True,
                                    palm_mode=plan["palm_mode"], target_rot=plan["target_rot"])
                self.assertTrue(ik["ok"], (name, ik))
                d.qpos[k.body_qpos_adrs[12:]] = ik["upper_body_mj17"]
                mj.mj_forward(m, d)
                for contact in d.contact:
                    pair = [m.body(m.geom_bodyid[g]).name for g in contact.geom]
                    if "work_table" in pair or name in pair:
                        self.assertFalse(any(n.startswith(side) for n in pair), (code, point, pair))

    def test_gemini_visibility(self):
        m = self.model
        d = mj.MjData(m)
        cam = m.camera("head_camera").id
        f = 240 / math.tan(math.radians(m.cam_fovy[cam]) / 2)
        with mj.Renderer(m, height=480, width=848) as renderer:
            renderer.enable_segmentation_rendering()
            for pelvis_x, pose in ((0., np.zeros(29)), (0., HOME), (.10, HOME), (SETTLED_X, HOME), (.14, HOME)):
                d.qpos[0] = pelvis_x
                d.qpos[self.kin.body_qpos_adrs] = pose
                mj.mj_forward(m, d)
                renderer.update_scene(d, camera="head_camera")
                ids, types = renderer.render().transpose(2, 0, 1)
                for name in (*FREE, "target_tray", "table_drawer"):
                    body = m.body(name)
                    mask = (types == mj.mjtObj.mjOBJ_GEOM) & (m.geom_bodyid[ids] == body.id)
                    center = d.body(name).xpos
                    if name == "table_drawer":
                        center = d.geom("drawer_handle").xpos
                        mask &= ids == m.geom("drawer_handle").id
                    x, y, z = (center - d.cam_xpos[cam]) @ d.cam_xmat[cam].reshape(3, 3)
                    self.assertLess(z, 0.)
                    u, v = round(423.5 - f*x/z), round(239.5 + f*y/z)
                    self.assertTrue(0 <= u < 848 and 0 <= v < 480 and mask[v, u], name)
                    rows, cols = np.where(mask)
                    self.assertGreater(len(rows), 400)
                    self.assertGreater(min(rows.min(), cols.min(), 479-rows.max(), 847-cols.max()), 5)
                    if pose is HOME:
                        print(f"pelvis x={pelvis_x} {name} center ({u}, {v}), visible pixels {len(rows)}")


class TestPlanning(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kin = G1KinematicsIK()
        cls.cfg = config()

    def test_ik_sweep(self):
        samples = [(.28, .14, .03), (.34, .20, .09), (.40, .19, .14),
                   (.31, .25, .24), (.37, .12, .31), (.4, .16, .02)]
        k = self.kin
        errors, angles, speeds = [], [], []
        for mode in ("side_envelope", "top_angled", "front_hook", "custom_rot"):
            rot = rpy_to_rotmat(.12, .14, -.1) if mode == "custom_rot" else None
            for x, y, z in samples:
                left, right = [x, y, z], [x, -y, z]
                results = [
                    k.solve_arm_ik(side, point, HOME, palm_mode=mode, target_rot=rot, allow_waist=True)
                    for side, point in (("left", left), ("right", right))]
                results.append(k.solve_bimanual_ik(left, right, HOME, palm_mode=mode, left_rot=rot, right_rot=rot))
                for result in results:
                    self.assertTrue(result["ok"], (mode, left, result))
                    goal = result["upper_body_mj17"]
                    self.assertTrue(np.all(goal >= k.body_jnt_min[12:]) and np.all(goal <= k.body_jnt_max[12:]))
                    errors.extend(v for key, v in result.items() if key.endswith("pos_err_m"))
                    angles.extend(v for key, v in result.items() if key.endswith("rot_err_rad"))
                    t = trajectory_duration(HOME[12:], goal, .05, k.safety)
                    speeds.append(np.max(np.abs(goal - HOME[12:])) * math.pi / (2*t))
        print(f"{len(speeds)} solves, {len(errors)} palm targets, maxima "
              f"{max(errors)*1000:.6f} mm, {max(angles):.7f} rad, {max(speeds):.9f} rad/s")
        self.assertLess(max(errors), .01)
        self.assertLess(max(angles), .025)
        self.assertLessEqual(max(speeds), 1.2)

    def test_ik_guards(self):
        k = self.kin
        result = k.solve_arm_ik("right", [.34, -.2, -.5], HOME, min_z_pelvis=.05)
        self.assertTrue(result["ok"], result)
        self.assertGreaterEqual(result["achieved_xyz"][2], .05)
        result = k.solve_arm_ik("left", [.95, .82, .75], HOME)
        self.assertEqual(result["clamped_xyz"], [.54, .48, .55])
        self.assertFalse(result["ok"])
        close = k.solve_bimanual_ik([.35, .02, .08], [.35, -.02, .08], HOME)
        self.assertFalse(close["ok"])
        self.assertIn("separation", close["error"])
        self.assertIsNotNone(k.check_path(HOME, [1, 0, 0, 0], HOME[12:], ["left"], .05))
        with self.assertRaises(ValueError):
            k.solve_arm_ik("right", [.3, -.2, .08], HOME, palm_mode="custom_rot", target_rot=np.zeros((3, 3)))
        with self.assertRaises(ValueError):
            k.solve_arm_ik("left", [.3, .2, .08], HOME, min_z_pelvis=.6)

    def test_pregrasp_geometry(self):
        for side, sign in (("left", 1), ("right", -1)):
            for code in ("p1", "p2", "p3", "p4", "p5", "p6"):
                obj = dict(center_xyz_m=[.37, sign*.18, -.06], table_z_m=-.075, recommended_primitive=code)
                p = compute_pregrasp_pose(side, obj, cfg=self.cfg)
                pre, grasp, lift = [np.array(p[k]) for k in ("pre_grasp_xyz", "grasp_xyz", "lift_xyz")]
                for waypoint in (pre, grasp, lift):
                    np.testing.assert_allclose(waypoint, clamp_palm(side, waypoint, self.kin.safety))
                    self.assertGreaterEqual(waypoint[2], p["min_z_pelvis"])
                self.assertAlmostEqual(lift[2] - grasp[2], .14)
                offset = pre - grasp
                self.assertLess(offset[0], 0)
                if code in ("p1", "p4", "p6"):
                    self.assertEqual(p["palm_mode"], "side_envelope")
                    self.assertTrue(.08 <= np.linalg.norm(offset) <= .10)
                    self.assertGreater(sign*offset[1], .05)
                    self.assertEqual(offset[2], 0)
                elif code == "p5":
                    self.assertEqual(p["palm_mode"], "front_hook")
                    self.assertEqual(offset[1], 0)
                else:
                    self.assertEqual(p["palm_mode"], "top_angled")
                    self.assertTrue(.09 <= offset[2] <= .11)
        edge = compute_pregrasp_pose("left", [.9, .7, .51], "p1")
        self.assertEqual(edge["lift_xyz"], [.54, .48, .55])


class TestDaemon(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kin = G1KinematicsIK()

    def setUp(self):
        d = self.daemon = RuaControllerDaemon.__new__(RuaControllerDaemon)
        d.cfg = config()
        d.safety = d.cfg["safety"]
        d.kin = self.kin
        d.engaged, d.upper_active = True, False
        d._lock, d._cancel = threading.Lock(), threading.Event()
        d.sonic, d.hands = Mock(), Mock()
        self.state = dict(connected=True, body_q=HOME.copy(), base_quat=[1, 0, 0, 0], yaw_rel_init_rad=0.)
        d.sonic.get_robot_state.return_value = self.state
        d.hands.set_primitive.return_value = {"ok": True}
        d.hands.get_state.return_value = dict(primitive_status=dict(
            left=dict(primitive="cylinder_power", stage="FORCE_HOLD", net_normal=[30]*5)))
        d.get_full_status = lambda: dict(fk=d.kin.get_fk_summary(self.state["body_q"]))
        self.paths = []

        def execute(path, duration, banner):
            self.paths.append(path)
            self.state["body_q"][12:] = path[-1]

        d._schedule_upper_body = execute
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), make_http_handler(d))
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, args=(.02,), daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    def cli(self, command):
        proc = subprocess.run([sys.executable, str(REPO_ROOT / "rua_test/rua_cli.py"),
                               "--url", self.url, *command.split()], capture_output=True, text=True, timeout=15)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        return json.loads(proc.stdout)

    def test_locate_uses_observed_rgbd_and_pose(self):
        k = G1KinematicsIK(SCENE)
        data = mj.MjData(k.model)
        data.qpos[0] = SETTLED_X
        data.qpos[k.body_qpos_adrs] = HOME
        mj.mj_forward(k.model, data)
        with mj.Renderer(k.model, height=480, width=848) as renderer:
            renderer.update_scene(data, camera="head_camera")
            bgr = renderer.render()[:, :, ::-1].copy()
            renderer.enable_depth_rendering()
            depth = np.rint(renderer.render() * 1000).clip(0, 65535).astype(np.uint16)

        d = self.daemon
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        d.runtime_dir, d.mode = Path(tmp.name), "sim"
        d._hand_lock, d._observe_lock = threading.Lock(), threading.Lock()
        d._observe_id, d._last_observe = 0, None
        d.cameras = Mock()
        intrinsics = dict(fx=500., fy=500., cx=424., cy=240.)
        d.cameras.get_latest.return_value = dict(ego_view_bgr=bgr, ego_depth_mm=depth,
                                                  head_intrinsics=intrinsics,
                                                  left_wrist_bgr=None, right_wrist_bgr=None)
        d._render_panel = Mock(return_value=bgr)
        d.perception = PerceptionWorker(d.cfg, d.mode, d.runtime_dir)
        self.addCleanup(d.perception.unload)
        missing = call_daemon(self.url, "/locate_3d", dict(use_last_observe=True))
        self.assertFalse(missing["ok"])
        obs = call_daemon(self.url, "/observe")
        blue = max((v for v in obs["visual_color_Candidates_3d"] if v["color"] == "blue"),
                   key=lambda v: v["area_px"])
        prompt = dict(point_uv=blue["pixel_uv"], backend="fallback")
        cached = dict(prompt, use_last_observe=True, observe_id=obs["observe_id"])

        # Simulate camera and telemetry producers reusing their buffers before SAM starts.
        original_bgr, original_depth = bgr.copy(), depth.copy()
        bgr.fill(0)
        depth.fill(0)
        intrinsics["fx"] = 200.
        self.state["body_q"][12] += .2
        self.state["base_quat"][:] = [.98, .2, 0, 0]
        with patch.object(d.perception, "locate", wraps=d.perception.locate) as locate:
            result = call_daemon(self.url, "/locate_3d", cached)
            self.assertTrue(result["ok"], result)
            frames, pose, request = locate.call_args.args
            self.assertEqual(request, prompt)
            np.testing.assert_array_equal(frames["ego_view_bgr"], original_bgr)
            np.testing.assert_array_equal(frames["ego_depth_mm"], original_depth)
            self.assertEqual(frames["head_intrinsics"]["fx"], 500.)
            np.testing.assert_array_equal(pose["body_q"], HOME)
            np.testing.assert_array_equal(pose["base_quat"], [1, 0, 0, 0])
        d.cameras.get_latest.assert_called_once()
        d.sonic.get_robot_state.assert_called_once()
        self.assertAlmostEqual(result["object_3d"]["extent_xyz_m"][2], .19, delta=.025)
        live = call_daemon(self.url, "/locate_3d", prompt)
        self.assertFalse(live["ok"])
        self.assertIn("DEPTH", live["error"])
        newer = call_daemon(self.url, "/observe")
        self.assertEqual(newer["observe_id"], obs["observe_id"] + 1)
        stale = call_daemon(self.url, "/locate_3d", cached)
        self.assertFalse(stale["ok"])
        self.assertIn("observe_id", stale["error"])

    def test_cli_http_sequence(self):
        bottle_xyz = " ".join(map(str, BOTTLE["center_xyz_m"]))
        reach = self.cli(f"walk_to_reach --xyz {bottle_xyz}")
        self.assertTrue(reach["already_reachable"])
        self.assertEqual(reach["steps_taken"], 0)
        pick = self.cli(f"pick_object --side left --primitive p1 --xyz {bottle_xyz} --table-z -.073")
        self.assertEqual([s["stage"] for s in pick["stages"]],
                         ["open", "raise", "pre_grasp", "pre_shape", "approach", "close", "hold",
                          "trial_lift", "verify_trial", "lift", "verify_hold"])
        self.assertEqual(pick["stages"][-1]["result"]["status"]["stage"], "FORCE_HOLD")
        self.assertGreater(len(self.paths[2]), 1)
        self.check_hand_approach(pick["plan"])
        release_x = .615 - SETTLED_X - pick["plan"]["desired_obj_in_palm_m"][2]
        place = self.cli(f"place_on --side left --xyz {release_x} -.042 .045 --table-z -.065")
        self.assertEqual([s["stage"] for s in place["stages"]],
                         ["above", "lower", "release", "backoff", "retract"])
        self.assertEqual([c.args[1] for c in self.daemon.hands.set_primitive.call_args_list],
                         ["open", "cylinder_power", "cylinder_power", "open"])
        nudge = self.cli("nudge_hand --side left --dx -1")
        self.assertAlmostEqual(nudge["clamped_xyz"][0], place["computed_release_xyz"][0] - .08, places=3)
        for name, axis in (("pull_along", "-1"), ("push_along", "1")):
            move = self.cli(f"{name} --side left --axis {axis} 0 0 --distance .06")
            self.assertGreaterEqual(move["waypoint_count"], 3)
            self.assertAlmostEqual(move["distance_m"], .06)

    def check_hand_approach(self, plan):
        k = G1KinematicsIK(SCENE)
        m, d = k.model, k.data
        d.qpos[0] = SETTLED_X
        start = HOME[12:]
        for i, goal in enumerate(np.vstack(self.paths[:3])):
            if i == len(self.paths[0]) + len(self.paths[1]):
                # Only the approach uses the opposed P1 thumb.
                k.hand_geom_clearance("left", np.r_[HOME[:12], start], [1, 0, 0, 0],
                                      plan["preshape_pos_1000"])
                d.qpos[:3] = [SETTLED_X, 0, m.qpos0[2]]
            for sample in np.linspace(start, goal, 12):
                d.qpos[k.body_qpos_adrs[12:]] = sample
                mj.mj_forward(m, d)
                for contact in d.contact:
                    names = [m.body(m.geom_bodyid[g]).name for g in contact.geom]
                    if "work_table" in names or "target_bottle" in names:
                        self.assertFalse(any(n.startswith("left_") for n in names), names)
            start = goal

    def test_walk_segments_and_limits(self):
        def turn(delta_deg):
            self.state["yaw_rel_init_rad"] += math.radians(delta_deg)
            return {"ok": True}
        self.daemon.turn = turn
        self.daemon.walk = Mock(return_value={"ok": True})
        result = call_daemon(self.url, "/walk_to_reach", dict(target_xyz_pelvis=[0, 1.85, .12]))
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["steps_taken"], 3)
        self.assertTrue(result["final_reachability"]["estimated"])
        self.assertIn("turn_deg", result["steps"][0])
        for step in result["steps"][1:]:
            self.assertLessEqual(math.hypot(step["vx"], step["vy"]), .35000001)
            self.assertLessEqual(step["duration_s"], 3.)
        bad = self.daemon.walk_to_reach([.9, 0., 2.])
        self.assertFalse(bad["ok"])
        self.assertEqual(bad["steps_taken"], 0)

    def test_waist_assisted_nudge(self):
        nudge = self.cli("nudge_hand --side right --dx .15")
        self.assertAlmostEqual(nudge["clamped_xyz"][0], .2827, places=4)
        self.assertGreaterEqual(nudge["measured_fk_after"]["left_palm_xyz"][0], .14)
        for goal in self.paths[0]:
            fk = self.kin.get_fk_summary(np.r_[HOME[:12], goal])
            for side in ("left", "right"):
                pos = fk[side + "_palm_xyz"]
                np.testing.assert_allclose(pos, clamp_palm(side, pos, self.daemon.safety))

    def test_segment_peak_velocity(self):
        d = self.daemon
        path = np.vstack((HOME[12:] + .8, HOME[12:] - .5))
        with patch.object(d._cancel, "wait", return_value=False):
            RuaControllerDaemon._schedule_upper_body(d, path, .01, "TEST")
        prev = HOME[12:]
        for goal, duration in [(d.ub_q_goal, d.ub_dur), *d._segments]:
            self.assertLessEqual(math.pi * np.max(np.abs(goal-prev)) / (2 * duration), 1.2)
            prev = goal

    def test_failed_hold_and_unsafe_path(self):
        self.daemon.hands.get_state.return_value["primitive_status"]["left"]["net_normal"] = [0]*5
        with patch("rua_test.skills.manipulation.time.monotonic", side_effect=[0., 4.]):
            result = self.daemon.pick_object("left", BOTTLE)
        self.assertEqual(result["failed_stage"], "hold")
        self.assertEqual(len(self.paths), 3)
        bad = self.daemon.move_bimanual([.34, .01, .1], [.34, -.01, .1])
        self.assertFalse(bad["ok"])
        self.assertEqual(len(self.paths), 3)
        bad = call_daemon(self.url, "/push_along", dict(side="left", axis_xyz=[0]*3, distance_m=.1))
        self.assertEqual(bad["http_status"], 400)
        self.daemon.move_arm = Mock(return_value={"ok": True})
        self.assertEqual(self.daemon.pull_along("left", [0, 0, 4], 1.)["distance_m"], .30)
        self.assertLess(self.daemon.push_along("left", [1, 0, 0], 1.)["distance_m"], .13)

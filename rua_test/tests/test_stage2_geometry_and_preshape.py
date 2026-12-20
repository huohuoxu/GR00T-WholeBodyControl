"""Full-hand Stage 2 regression paths. Run with MUJOCO_GL=egl."""
import unittest
from unittest.mock import Mock, patch

import mujoco as mj
import numpy as np
import yaml

from g1_edu_u8.revo2_hand import SimHandPrimitiveController, stark1000_to_rad
from g1_edu_u8.revo2_hand.primitives import resolve_primitive_name
from rua_test.core.kinematics_ik import G1KinematicsIK
from rua_test.core.sonic_zmq_bridge import DEFAULT_UPPER17_MUJOCO
from rua_test.skills.manipulation import ManipulationSkills, compute_pregrasp_pose
from rua_test.tests.sim_physics_fixture import PELVIS_Z, ROOT, WBC_CONFIG, _references, run_benchmark

CASES = (
    ("target_bottle", "left", "p1", [.056, .056, .190]),
    ("target_cup", "left", "p1", [.062, .062, .100]),
    ("target_cup", "left", "p6", [.062, .062, .100]),
    ("target_apple", "right", "p2", [.068] * 3),
    ("target_block", "right", "p3", [.036] * 3),
)
TABLE = .720 - PELVIS_Z
QUAT = [1., 0., 0., 0.]
HOME = np.r_[np.zeros(12), DEFAULT_UPPER17_MUJOCO]

# Frozen at 5 ms / 1g with the pre-Stage-3 controller. Columns are minimum
# lift over the last second, final lift, max slip, pre-contact displacement
# (all mm). Every row had zero table ticks, no support and no throw.
BASELINE_MM = {
    ("target_bottle", "p1"): (139.487508, 139.487508, 1.109229, .287452),
    ("target_cup", "p1"): (145.251419, 145.251419, .410259, .287362),
    ("target_cup", "p6"): (157.727257, 159.615717, 3.288875, .287362),
    ("target_apple", "p2"): (137.177450, 137.177450, .623865, .309047),
    ("target_block", "p3"): (138.522453, 138.522453, .459768, .287219),
}


def trajectory(plan):
    """Open-loop Stark replay. Finish shaping before approach and close only after settle."""
    pre = np.array(plan["preshape_pos_1000"])
    close = np.array(plan["close_pos_1000"])

    def sample(t):
        u = np.clip((t - 2.6) / 1.4, 0., 1.)
        return pre * np.clip(t / .5, 0., 1.) + (close - pre) * (.5 - .5 * np.cos(np.pi * u))

    return sample


class Stage2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ik = G1KinematicsIK(ROOT / yaml.safe_load(WBC_CONFIG.read_text())["ROBOT_SCENE"])
        cls.config = yaml.safe_load((ROOT / "rua_test/config.yaml").read_text())

    def plan(self, name, side, code, extent):
        initial = self.ik.model.body(name).pos
        center = initial - [initial[0] - .38, initial[1] - (.16 if side == "left" else -.16), PELVIS_Z]
        obj = dict(center_xyz_m=center, extent_xyz_m=extent, table_z_m=TABLE)
        plan = compute_pregrasp_pose(side, obj, "auto" if code == "p1" else code, self.config)
        self.assertEqual(plan["resolved_primitive"], resolve_primitive_name(code))
        self.assertEqual(plan["preshape_idle_pose"], "pregrasp")
        self.assertEqual(plan["expected_aux_1000"], plan["preshape_pos_1000"][1])
        return plan

    def test_mimic_and_mesh_coverage(self):
        k, m = self.ik, self.ik.model
        for side in ("left", "right"):
            k.hand_geom_clearance(side, HOME, QUAT, [300, 850, 300, 350, 400, 450])
            _, mimic, meshes = k._hand_geometry(side)
            self.assertEqual(len(meshes), 17)
            self.assertEqual(sum(n.endswith("_touch_link") for _, n, _ in meshes), 5)
            self.assertEqual(len(mimic), 5)
            for finger, ratio in zip(("thumb", "index", "middle", "ring", "pinky"),
                                     (1.0945, 1.131, 1.267, 1.252, 1.271)):
                distal = m.joint(f"{side}_{finger}_distal_joint").id
                proximal = m.joint(f"{side}_{finger}_proximal_joint").id
                row, = np.flatnonzero((m.eq_type == mj.mjtEq.mjEQ_JOINT) &
                                      (m.eq_obj1id == distal) & (m.eq_obj2id == proximal))
                coeff = m.eq_data[row, :5]
                self.assertAlmostEqual(coeff[1], ratio)
                expected = np.polynomial.polynomial.polyval(k.data.joint(proximal).qpos[0], coeff)
                self.assertAlmostEqual(k.data.joint(distal).qpos[0], expected)

    def test_naive_tripod_rejected(self):
        k = self.ik
        result = k.solve_arm_ik("right", [.38, -.16, TABLE + .038], HOME,
                                allow_waist=True, palm_mode="top_angled")
        self.assertTrue(result["ok"])
        q = np.r_[HOME[:12], result["upper_body_mj17"]]
        hand = [0, 840, 0, 0, 180, 180]
        gap = k.hand_geom_clearance("right", q, QUAT, hand, TABLE)
        self.assertLess(gap["min_table_clearance_m"], 0)
        self.assertIn("thumb", gap["lowest_body"])
        self.assertIsNone(gap["min_obj_clearance_m"])
        with k.guard_hand_approach("right", hand, TABLE, None):
            self.assertIn("table clearance", k.check_path(q, QUAT, q[12:], ["right"]))
        self.assertIsNone(k.check_path(q, QUAT, q[12:], ["right"]))

    def test_naive_cup_hits_thumb(self):
        plan = self.plan(*CASES[1])
        geom = plan["obj_geom"]
        grasp = np.add(geom["center_xyz_m"], [-.015, .028, 0])
        pre, goal, _ = _references(self.ik, "left", grasp, plan["pre_offset_m"],
                                   plan["palm_mode"], .14, plan["target_rot"])
        hand = plan["preshape_pos_1000"]
        gap = self.ik.hand_geom_clearance("left", np.r_[HOME[:12], goal], QUAT, hand, obj_geom=geom)
        self.assertLess(gap["min_obj_clearance_m"], -.002)
        self.assertIn("thumb", gap["closest_body"])
        self.assertIsNone(gap["min_table_clearance_m"])
        with self.ik.guard_hand_approach("left", hand, None, geom):
            error = self.ik.check_path(np.r_[HOME[:12], pre], QUAT, goal, ["left"])
        self.assertIn("Target penetration", error)

    def test_sweeps_and_mirrors(self):
        k = self.ik
        for name, primary, code, extent in CASES:
            for side in (primary, "right" if primary == "left" else "left"):
                with self.subTest(name=name, side=side, code=code):
                    plan = self.plan(name, side, code, extent)
                    grasp = np.array(plan["grasp_xyz"])
                    hand, geom = plan["preshape_pos_1000"], plan["obj_geom"]
                    pre, goal, _ = _references(k, side, grasp, plan["pre_offset_m"],
                                               plan["palm_mode"], .14, plan["target_rot"])
                    q0, q1 = np.r_[HOME[:12], pre], np.r_[HOME[:12], goal]
                    static = k.hand_geom_clearance(side, q1, QUAT, hand, TABLE, geom)
                    palm, rotation = k._palm_pose(side)
                    np.testing.assert_allclose(rotation.T @ (geom["center_xyz_m"] - palm),
                                               plan["desired_obj_in_palm_m"], atol=.0005)
                    swept = k.sweep_hand_clearance(side, q0, q1, QUAT, hand, TABLE, geom, steps=101)
                    print(name, code, side, "static", static, "swept", swept)
                    self.assertEqual(swept["samples"], 101)
                    for key in ("min_table_clearance_m", "min_obj_clearance_m"):
                        self.assertLessEqual(swept[key], static[key] + 1e-10)
                    self.assertGreaterEqual(swept["min_table_clearance_m"], .04 if name == "target_bottle" else .004)
                    self.assertGreaterEqual(swept["min_obj_clearance_m"], 0)

    def test_opposition_through_hold(self):
        ctrl = SimHandPrimitiveController("left", **self.config["sim_tactile_primitives"])
        plan = self.plan(*CASES[0])
        q = np.zeros(6)
        stages = set()
        for tick in range(200):
            if tick in (0, 130):
                ctrl.sm.set_command(plan["preshape_primitive"], plan["preshape_progress"] if tick == 0 else 1.,
                                    idle_pose=plan["preshape_idle_pose"])
            target = ctrl.step(tick / 50, q, [0.] * 5 if tick < 145 else [1.] * 5)
            if tick >= 40:
                self.assertGreaterEqual(target[1], 820, tick)
                stages.add(ctrl.sm.stage)
            q = stark1000_to_rad(target)
        self.assertTrue({"PRE_SHAPE", "ENCLOSE", "FORCE_HOLD"} <= stages, stages)

    def test_wait_for_opposition(self):
        skill = ManipulationSkills()
        skill._hand_call = lambda method, *a, **kw: method(*a, **kw)
        skill.hands = Mock()
        skill._wait = Mock()
        skill._set_arm_state("left", grasp_phase="PRE_GRASP", support_confirmed=True)
        plan = self.plan(*CASES[0])
        low = dict(ok=True, left_pos_1000=[0] * 6)
        skill.hands.set_primitive.return_value = low
        skill.hands.get_state.side_effect = [low, dict(left_pos_1000=[0, 790, 0, 0, 0, 0])]
        self.assertTrue(skill._pre_shape("left", plan)["aux_verified"])
        skill._wait.assert_called_once_with(.05)
        skill.hands.get_state.side_effect = [low]
        with patch("rua_test.skills.manipulation.time.monotonic", side_effect=[0., 1.3]):
            self.assertFalse(skill._pre_shape("left", plan)["ok"])

    def test_pick_stops_on_failed_shape_or_alignment(self):
        for failure in ("pre_shape", "wrist_align", None):
            with self.subTest(failure=failure):
                skill = ManipulationSkills()
                skill.cfg, skill.safety = self.config, self.config["safety"]
                skill._wait = skill._state = Mock()
                skill._palm = skill._commanded_palm = Mock(return_value=(np.array([.3, .2, .1]), None))
                skill._hand_call = lambda method, *a, **kw: method(*a, **kw)
                skill.hands = Mock()
                skill.hands.set_primitive.side_effect = [
                    dict(ok=True), dict(ok=failure != "pre_shape", left_pos_1000=[0]*6), dict(ok=True)]
                skill.hands.get_state.return_value = dict(left_pos_1000=[0, 860, 0, 0, 0, 0])
                skill.move_arm = Mock(return_value=dict(ok=True))
                skill.wrist_align = Mock(return_value=dict(ok=failure != "wrist_align",
                                                         error="Missing, stale or invalid wrist frame"))
                skill._tactile = skill.verify_grasp = Mock(return_value=dict(ok=True))
                result = skill.pick_object("left", [.38, .16, .03], "p1", enable_wrist_align=True,
                                           enable_fk_trim=False)
                self.assertEqual(result.get("failed_stage"), failure, result)
                self.assertEqual(result["ok"], failure is None)
                self.assertEqual(skill.move_arm.call_count, {"pre_shape": 2, "wrist_align": 3, None: 5}[failure])
                cmds = skill.hands.set_primitive.call_args_list[1:]
                self.assertEqual([cmd.kwargs["progress"] for cmd in cmds], [.22] if failure else [.22, 1.])
                for cmd in cmds:
                    self.assertEqual(cmd.kwargs["idle_pose"], "pregrasp")

    def test_bench_physics(self):
        for case in CASES:
            name, side, code, _ = case
            with self.subTest(name=name, code=code):
                plan = self.plan(*case)
                offset = np.subtract(plan["grasp_xyz"], plan["obj_geom"]["center_xyz_m"])
                args = dict(target_body_name=name, side=side, primitive=code, offset_mm=offset * 1000,
                            pre_offset_mm=np.array(plan["pre_offset_m"]) * 1000, palm_mode=plan["palm_mode"],
                            target_rot=plan["target_rot"], idle_pose=plan["preshape_idle_pose"])
                production = run_benchmark(**args, offline_hand_trajectory=None)
                result = run_benchmark(**args, offline_hand_trajectory=trajectory(plan))
                print(name, code, "frozen pre-Stage-3 metrics (mm)", BASELINE_MM[name, code])
                for label, metrics in (("controller", production), ("offline", result)):
                    print(name, code, label, {k: v for k, v in metrics.items()
                                              if k not in ("contact_summary", "distal_touch_N")})
                self.assertEqual(result["dt"], .005)
                self.assertEqual(result["gravity"], [0., 0., -9.81])
                self.assertEqual(result["hand_stride"], 4)
                self.assertEqual(result["pre_close_target_1000"], plan["preshape_pos_1000"])
                self.assertEqual(result["table_contacts_pre"], 0)
                self.assertLess(result["pre_contact_obj_disp_m"], .005)
                self.assertGreaterEqual(result["min_lift_1s_m"], .110)
                self.assertFalse(result["unintended_support"])
                self.assertTrue(result["not_thrown"])

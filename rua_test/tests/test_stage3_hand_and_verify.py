"""Stage 3 grasp gates and 5 ms free-object ablation. Run with MUJOCO_GL=egl."""
from contextlib import contextmanager
import unittest
from unittest.mock import Mock, patch

import numpy as np
import yaml

from g1_edu_u8.revo2_hand import SimHandPrimitiveController, rad_to_stark1000, stark1000_to_rad
from gear_sonic.utils.mujoco_sim.revo2_hand_bridge import (
    REVO2_ACTIVE_SUFFIXES, contact_force_breakdown, external_touch_forces,
)
from rua_test.skills.manipulation import ManipulationSkills, compute_pregrasp_pose
from rua_test.skills.tactile_verify import _opposed
from rua_test.tests import sim_physics_fixture as fixture
from rua_test.tests.test_stage2_geometry_and_preshape import BASELINE_MM, CASES, TABLE

CONFIG = yaml.safe_load((fixture.ROOT / "rua_test/config.yaml").read_text())


def benchmark(case, *, fixed=False, empty=False, drop=False):
    """Feed the fixture's synchronized qvel and ctrl to the unmodified production step."""
    name, side, code, extent = case
    center = [.38, .16 if side == "left" else -.16, TABLE + extent[2] / 2]
    obj = dict(center_xyz_m=center, extent_xyz_m=extent, table_z_m=TABLE)
    plan = compute_pregrasp_pose(side, obj, code, CONFIG)
    offset = np.subtract(plan["grasp_xyz"], center)
    if empty:
        # Reproduce the original unsafe top-down approach, ensuring genuine
        # thumb/table contact instead of testing a clear hand in free space.
        offset = np.array([0, 0, .038 - extent[2] / 2])
        plan["target_rot"] = None
    loads, stages, samples = [], [], []
    params = CONFIG["sim_tactile_primitives"].copy()
    if fixed:
        params["tracking_caps_1000"] = None
    ctrl = SimHandPrimitiveController(side, **params)
    step = ctrl.step
    dofs = actuators = None
    data = None

    def read(model, frame, welded, raw):
        nonlocal dofs, actuators, data
        data = frame
        if dofs is None:
            joints = [model.joint(f"{side}_{s}").id for s in REVO2_ACTIVE_SUFFIXES]
            dofs = model.jnt_dofadr[joints]
            actuators = [int(np.flatnonzero(model.actuator_trnid[:, 0] == j)[0]) for j in joints]
        if (empty and not samples) or (drop and len(samples) == 330):
            # Translate only the free object, leaving all hand joints untouched.
            frame.qpos[model.jnt_qposadr[model.body(name).jntadr[0]] + 1] += 1.
        return external_touch_forces(model, frame, welded, raw)

    def control(t, q, forces):
        applied = rad_to_stark1000(data.ctrl[actuators])
        command = step(t, q, forces, data.qvel[dofs], applied)
        if not stages or stages[-1][1] != ctrl.sm.stage:
            stages.append((t, ctrl.sm.stage))
        samples.append(dict(mode="sim", sim_time=t, sample_seq=len(samples), episode_id=1,
                            primitive_status={side: ctrl.sm.status_dict()},
                            external_touch_forces_N={side: forces},
                            **{side + "_pos_1000": rad_to_stark1000(q).tolist(),
                               side + "_states": ctrl.states.copy()}))
        return command

    def measure(*args):
        forces = contact_force_breakdown(*args)
        thumb = forces["by_body"].get(side + "_thumb_proximal_link")
        loads.append(thumb["target"]["normal_N"] if thumb else 0.)
        return forces

    with patch.object(fixture, "SimHandPrimitiveController", return_value=ctrl), \
            patch.object(ctrl, "step", control), patch.object(fixture, "external_touch_forces", read), \
            patch.object(fixture, "contact_force_breakdown", measure):
        result = fixture.run_benchmark(
            target_body_name=name, side=side, primitive=code, offset_mm=offset * 1000,
            pre_offset_mm=np.array(plan["pre_offset_m"]) * 1000, palm_mode=plan["palm_mode"],
            target_rot=plan["target_rot"], idle_pose=plan["preshape_idle_pose"])
    result.update(peak=max(loads), mean=float(np.mean(loads)), stages=stages)
    return result, samples


def skill_with(samples):
    skill = ManipulationSkills()
    skill.cfg, skill.safety = CONFIG, CONFIG["safety"]
    skill._state = Mock()
    skill._hand_call = lambda method, *args, **kwargs: method(*args, **kwargs)
    skill.hands = Mock()
    skill.hands.get_state.side_effect = samples
    return skill


@contextmanager
def simulated_clock(skill):
    now = 0.

    def wait(seconds):
        nonlocal now
        now += seconds

    skill._wait = wait
    with patch("time.monotonic", lambda: now):
        yield


class Stage3Physics(unittest.TestCase):
    def test_empty_table(self):
        for case in CASES[-2:]:
            with self.subTest(code=case[2]):
                result, samples = benchmark(case, empty=True)
                self.assertEqual(result["dt"], .005)
                self.assertEqual(result["gravity"], [0., 0., -9.81])
                self.assertGreater(result["table_contacts_total"], 0)
                self.assertGreater(max(s["external_touch_forces_N"]["right"][0] for s in samples), 2.)
                self.assertNotIn("FORCE_HOLD", [stage for _, stage in result["stages"]])

    def test_tracking_ablation(self):
        for case in CASES:
            name, side, code, _ = case
            with self.subTest(name=name, code=code):
                print(name, code, "Stage 2 (mm)", BASELINE_MM[name, code])
                for fixed in (True, False):
                    r, samples = benchmark(case, fixed=fixed)
                    dropped, _ = benchmark(case, fixed=fixed, drop=True)
                    exit_t, stage = dropped["stages"][-1]
                    print("A fixed" if fixed else "B tracking",
                          "min/final/slip/pre (mm)", [round(r[k] * 1000, 6) for k in
                           ("min_lift_1s_m", "final_lift_m", "max_slip_m", "pre_contact_obj_disp_m")],
                          "thumb proximal peak/mean (N)", round(r["peak"], 6), round(r["mean"], 6),
                          "drop exit (s)", round(exit_t - 6.6, 3))
                    self.assertEqual(r["dt"], .005)
                    self.assertEqual(r["gravity"], [0., 0., -9.81])
                    self.assertEqual(r["hand_stride"], 4)
                    self.assertEqual(r["table_contacts_pre"], 0)
                    self.assertFalse(r["unintended_support"])
                    self.assertTrue(r["not_thrown"])
                    self.assertGreaterEqual(r["min_lift_1s_m"], .110)
                    self.assertEqual(r["stages"][-1][1], "FORCE_HOLD")
                    self.assertEqual(dropped["stages"][:-1], r["stages"])
                    self.assertEqual(stage, "ENCLOSE")
                    self.assertTrue(0 <= exit_t - 6.6 <= .500001)
                    if fixed:
                        reference = r
                        continue
                    for metric in ("peak", "mean"):
                        self.assertLessEqual(r[metric], reference[metric])
                    if name == "target_bottle":
                        self.assertGreater(r["mean"], 0.)
                        self.assertEqual(r["distal_touch_N"]["mean"][0], 0.)
                    # Replay the pre-lift window and last 350 ms as daemon telemetry.
                    skill = skill_with(samples[231:240:3] + samples[-20::2])
                    with simulated_clock(skill):
                        baseline = skill._tactile(side, code, .2)
                        self.assertTrue(baseline["ok"])
                        verdict = skill.verify_grasp(side, code, 0., .35, _baseline=baseline)
                    self.assertEqual(verdict["verdict"], "GRASPED", verdict)
                    if name == "target_bottle":
                        self.assertIn(0, verdict["blocked_channels"])
                        self.assertFalse(verdict["contacts"][0])


class Stage3Gates(unittest.TestCase):
    def test_unopposed(self):
        for code in ("p1", "p2", "p3", "p6"):
            for digits in ((0,), (1,), (2,), (3,), (4,), (1, 2)):
                with self.subTest(code=code, digits=digits):
                    sim = SimHandPrimitiveController("left")
                    sim.sm.set_command(code, 1., idle_pose="pregrasp")
                    q = np.zeros(6)
                    for tick in range(100):
                        forces = [2. if i in digits else 0. for i in range(5)]
                        q = stark1000_to_rad(sim.step(tick / 50, q, forces))
                        self.assertNotIn(sim.sm.stage, ("PROBE", "FORCE_HOLD"))

    def test_probe_loss(self):
        sim = SimHandPrimitiveController("left")
        sim.sm.set_command("p6", 1.)
        q = np.zeros(6)
        for tick in range(40):
            forces = [.6, .6, 0, 0, 0] if tick < 11 else [0.] * 5
            q = stark1000_to_rad(sim.step(tick / 50, q, forces))
            if tick == 10:
                self.assertEqual(sim.sm.stage, "PROBE")
            self.assertNotEqual(sim.sm.stage, "FORCE_HOLD")
        self.assertEqual(sim.sm.stage, "ENCLOSE")
        self.assertIsNone(sim.sm._probe_start_t)
        self.assertEqual(sim.sm._probe_ticks, 0)
        self.assertFalse(sim.sm._probe_start_pos or sim.sm._probe_start_force)

    def test_applied_target_and_velocity(self):
        sim = SimHandPrimitiveController("left")
        sim.sm.set_command("p1", 1., idle_pose="pregrasp")
        for tick, (pos, error, velocity, stall) in enumerate([
                (200, 30, 0., False), (200, 25, 0., False), (200, 30, .13, False),
                (200, 26, -.12, True), (470, 30, 0., False), (200, 0, 0., False)]):
            q = stark1000_to_rad([pos, 860, 300, 300, 300, 300])
            sim.step(tick / 50, q, [0.] * 5, [velocity] + [0.] * 5, [pos + error] + [860] * 5)
            self.assertEqual(sim.states[0] == "Stall", stall)
            self.assertNotIn("Stall", sim.states[1:])

    def test_primitive_evidence(self):
        gate = SimHandPrimitiveController("left").sm._has_valid_opposed_contact
        self.assertFalse(gate("precision_tripod", [0, 5], []))
        self.assertFalse(gate("precision_tripod", [5], [0, 2]))
        self.assertFalse(gate("cylinder_power", [], [0, 2]))
        self.assertTrue(gate("lateral_key", [0], []))
        self.assertFalse(gate("hook_carry", [0], [2, 3]))
        self.assertTrue(gate("hook_carry", [3], [2]))
        self.assertFalse(_opposed("precision_tripod", [True, False, False, False, True]))
        self.assertTrue(_opposed("precision_tripod", [False, False, True, False, False], [0]))
        self.assertFalse(_opposed("cylinder_power", [True, False, False, False, False], [2]))
        self.assertFalse(_opposed("lateral_key", [False, True, False, False, False], [0]))

    def test_freshness(self):
        frame = dict(primitive_status={"left": dict(primitive="p1", stage="FORCE_HOLD")},
                     left_touch_net=[20, 20, 0, 0, 0], episode_id=1)
        for verify in (False, True):
            for source in ("sample_seq", "sim_time", "both", "reset", "fresh"):
                with self.subTest(verify=verify, source=source):
                    frames = []
                    for i in range(10):
                        stamp = {source: 1} if source in ("sample_seq", "sim_time") else dict(
                            sim_time=i, sample_seq=1 if source == "both" else i)
                        frames.append(dict(frame, **stamp))
                    if source == "reset":
                        frames[1]["episode_id"] = 2
                    skill = skill_with(frames)
                    with simulated_clock(skill):
                        result = (skill.verify_grasp("left", "p1", 0., .11) if verify
                                  else skill._tactile("left", "p1", .11))
                    self.assertEqual(result["ok"], source == "fresh")
                    if source == "reset":
                        self.assertEqual(result["error"], "Episode reset during grasp verification")
                    elif source != "fresh":
                        self.assertEqual(result["samples"], 1)

    def test_real_poll_spacing_and_endstop(self):
        frame = dict(mode="real", primitive_status={"left": dict(primitive="p1", stage="FORCE_HOLD")},
                     left_touch_net=[0, 20, 0, 0, 0], left_states=["Stall"] + ["Idle"] * 5)
        for thumb in (200, 470):
            state = dict(frame, left_pos_1000=[thumb, 860, 300, 300, 300, 300])
            skill = skill_with([state] * 3)
            with simulated_clock(skill):
                skill._wait = Mock(wraps=skill._wait)
                result = skill.verify_grasp("left", "p1", 0., .08)
                self.assertEqual(result["ok"], thumb == 200)
                self.assertEqual(result["samples"], 3)
                self.assertTrue(all(call.args[0] >= .05 for call in skill._wait.call_args_list))

    def test_trial_lift(self):
        for failure, height in [(None, .14), ("trial_lift", .14), ("verify_trial", .14), (None, .045)]:
            with self.subTest(failure=failure, height=height):
                skill = skill_with([])
                skill.hands.set_primitive.return_value = dict(ok=True)
                skill._wait = Mock()
                palm = np.array([.38, .16, .03])
                skill._palm = skill._commanded_palm = lambda side: (palm.copy(), None)
                skill._tactile = Mock(return_value=dict(ok=True))
                skill.verify_grasp = Mock(return_value=dict(ok=failure != "verify_trial"))
                motions = []

                def move(side, xyz, **kwargs):
                    st = skill._get_arm_state(side)
                    if st["grasp_phase"] == "TRIAL_LIFT":
                        self.assertFalse(st["support_confirmed"])
                        motions.append(xyz[2] - palm[2])
                        if failure == "trial_lift":
                            raise RuntimeError("interrupted")
                    palm[:] = xyz
                    return dict(ok=True)

                skill.move_arm = move
                result = skill.pick_object("left", palm.tolist(), "p1", lift_m=height,
                                           enable_fk_trim=False, enable_wrist_align=False)
                self.assertEqual(result.get("failed_stage"), failure)
                self.assertEqual(result["grasp_phase"], "LIFTED_UNCERTAIN" if failure else "LIFTED_HOLDING")
                self.assertFalse(skill._check_release_allowed("left")[0])
                np.testing.assert_allclose(motions, [.03] if failure else
                                           ([.03, .11] if height > .045 else [.045]))

    def test_thumb_proximal_reenters_after_distal_zero_gap(self):
        from g1_edu_u8.revo2_hand.constants import stark1000_to_rad
        ctrl = SimHandPrimitiveController("left", **CONFIG["sim_tactile_primitives"])
        ctrl.sm.set_command("p1", progress=1., idle_pose="pregrasp")
        q_hold = stark1000_to_rad([240, 860, 260, 260, 260, 260])
        ctrl.sm.stage = "FORCE_HOLD"
        ctrl.sm.use_force_hold = True
        ctrl.sm.last_cmd_currents = [340, 0, 340, 340, 340, 340]
        ctrl._last_pos = [240, 860, 260, 260, 260, 260]
        ctrl._lost_since[0] = 0.0
        # After a >= 0.12 s distal-zero non-stall gap, _hold_target must still keep
        # search preload strictly above the 25-unit proximal blockage threshold.
        search_target = ctrl._hold_target(0, 240, 110, False, 0.20)
        self.assertGreater(search_target - 240, 25)
        ctrl.step(0.22, q_hold, [0.0, 1.0, 1.0, 1.0, 0.0], dq_active=[0.0] * 6,
                  applied_target_1000=[search_target, 860, 325, 325, 325, 325])
        self.assertEqual(ctrl.states[0], "Stall")

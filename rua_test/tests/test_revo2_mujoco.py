"""Free-object contact regressions with the actual G1 hand meshes, mimic joints and PD."""
from pathlib import Path
import unittest

import mujoco as mj
import numpy as np

from g1_edu_u8.revo2_hand import FINGER_NAMES, SimHandPrimitiveController, stark1000_to_rad
from gear_sonic.utils.mujoco_sim.revo2_hand_bridge import REVO2_ACTIVE_SUFFIXES, external_touch_forces

XML = (Path(__file__).resolve().parents[2] / "gear_sonic/data/robot_model/model_data/g1"
       / "g1_29dof_rev_1_0_revo2.xml")


def make_model(kind):
    size = "0.016 0.034" if kind == "cylinder" else "0.023"
    obj = (f'<body name="obj"><freejoint/><geom type="{kind}" size="{size}" '
           'mass=".18" friction="1.5 .005 .0001" /></body>')
    xml = XML.read_text().replace('meshdir="meshes"', f'meshdir="{XML.parent}/meshes"')
    model = mj.MjModel.from_xml_string(xml.replace("</worldbody>", obj + "</worldbody>"))
    # Isolate hand closure from locomotion and gravity. No constraint on the object.
    model.opt.gravity[:] = 0
    return model


def grasp(model, primitive, offset_mm, drop=False):
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    base = data.body("right_base_link")
    start = base.xpos + base.xmat.reshape(3, 3) @ np.array(offset_mm) / 1000
    data.qpos[-7:-4] = start
    actuators = [model.actuator("right_" + s.removesuffix("_joint")).id for s in REVO2_ACTIVE_SUFFIXES]
    active = model.jnt_qposadr[model.actuator_trnid[actuators, 0]]
    names = [f"right_{s}_touch" for s in FINGER_NAMES]
    sensors = [model.sensor(n).adr[0] for n in names]
    bodies = {n: model.body_weldid[model.site_bodyid[model.sensor(n).objid[0]]] for n in names}
    first = model.joint("right_thumb_metacarpal_joint")
    controller = SimHandPrimitiveController("right")
    commands = {0: (primitive, 0.05 if primitive == "p1" else 0.22), 30: (primitive, 1), 140: ("p0", 1)}
    stages, forces, offsets = [], [], []
    for tick in range(180):
        if drop and tick == 90:
            # Simulate sudden loss without changing any hand joint or target.
            data.qpos[-7:-4] += [0, 1, 0]
        if tick in commands:
            controller.sm.set_command(*commands[tick])
        raw = dict(zip(names, data.sensordata[sensors]))
        external = external_touch_forces(model, data, bodies, raw)
        target = controller.step(tick * 0.02, data.qpos[active], list(external.values()))
        data.ctrl[actuators] = stark1000_to_rad(target)
        if not stages or stages[-1][1] != controller.sm.stage:
            stages.append((tick * 0.02, controller.sm.stage))
        for _ in range(10):
            # Reset the upstream robot pose only. The right fingers and object evolve freely.
            data.qpos[:first.qposadr[0]] = model.qpos0[:first.qposadr[0]]
            data.qvel[:first.dofadr[0]] = 0
            mj.mj_step(model, data)
            forces.append(data.sensordata[sensors])
            offsets.append((data.qpos[-7:-4] - start) * 1000)
    return stages, np.array(forces), np.array(offsets), controller.sm.slip_events


class TestPhysics(unittest.TestCase):
    def check_grasp(self, kind, primitive):
        model = make_model(kind)
        self.assertAlmostEqual(model.opt.timestep, 0.002)
        stages, forces, offsets, slips = grasp(model, primitive, [40, 8, 70])
        steady = forces[1100:1400]
        pre_mm = np.linalg.norm(offsets[:300], axis=1).max()
        drift_mm = np.linalg.norm(offsets[1100:1400] - offsets[1100], axis=1).max()
        opposed = (steady[:, 0] >= 0.6) & (steady[:, 1:].max(axis=1) >= 0.6)
        print(f"\n{kind} {stages} peak N {forces.max(0).round(4)} mean N {steady.mean(0).round(4)} "
              f"pre-shape {pre_mm:.4f} mm, drift {drift_mm:.4f} mm, opposed {opposed.sum()}/300, "
              f"slips {slips}, final N {forces[-1]}")
        self.assertEqual([s for _, s in stages], ["PRE_SHAPE", "ENCLOSE", "FORCE_HOLD", "RELEASE", "IDLE"])
        self.assertLess(pre_mm, 0.1)
        self.assertLess(drift_mm, 3)
        self.assertTrue(opposed.all())
        self.assertEqual(slips, 0)
        self.assertEqual(forces[-1].max(), 0)
        dropped, _, _, _ = grasp(model, primitive, [40, 8, 70], drop=True)
        print("drop at 1.80 s", dropped)
        self.assertEqual([s for _, s in dropped[:4]], ["PRE_SHAPE", "ENCLOSE", "FORCE_HOLD", "ENCLOSE"])
        self.assertLessEqual(dropped[3][0], 2.34)
        empty, _, _, _ = grasp(model, primitive, [400, 0, 0])
        self.assertNotIn("FORCE_HOLD", [s for _, s in empty])

    def test_cylinder(self):
        self.check_grasp("cylinder", "p1")

    def test_sphere(self):
        self.check_grasp("sphere", "p2")

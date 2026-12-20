"""Offline G1 grasp referee. Only the controller's normal sensor inputs drive the hand."""

from pathlib import Path

import mujoco as mj
import numpy as np
import yaml

from g1_edu_u8.revo2_hand import FINGER_NAMES, SimHandPrimitiveController, rad_to_stark1000, stark1000_to_rad
from gear_sonic.utils.mujoco_sim.revo2_hand_bridge import (
    REVO2_ACTIVE_SUFFIXES, contact_force_breakdown, external_touch_forces,
)
from rua_test.core.kinematics_ik import (
    G1KinematicsIK, LEFT_PALM_OFFSET_IN_BASE, RIGHT_PALM_OFFSET_IN_BASE,
)
from rua_test.core.sonic_zmq_bridge import DEFAULT_UPPER17_MUJOCO

ROOT = Path(__file__).resolve().parents[2]
WBC_CONFIG = ROOT / "gear_sonic/utils/mujoco_sim/wbc_configs/g1_29dof_edu_u8_rua_bench.yaml"
PELVIS_Z = .786
KP = np.array([400] * 3 + [180, 180, 160, 140, 70, 60, 60] * 2)
KD = np.array([3] * 3 + [4, 4, 3, 3, 1.5, 1.5, 1.5] * 2)


def _references(ik, side, grasp, pre_offset, palm_mode, lift_m, target_rot=None):
    seed = np.r_[np.zeros(12), DEFAULT_UPPER17_MUJOCO]
    poses = []
    for xyz in (grasp + pre_offset, grasp, grasp + [0, 0, lift_m]):
        result = ik.solve_arm_ik(side, xyz, seed, palm_mode=palm_mode, allow_waist=True,
                                 target_rot=target_rot)
        if not result["ok"] or not np.allclose(result["clamped_xyz"], xyz):
            raise ValueError(f"Cannot reach {xyz}: {result['error'] or 'outside workspace'}")
        seed[12:] = result["upper_body_mj17"]
        poses.append(seed[12:].copy())
    return poses


def _segment(start, end, seconds, dt):
    """Half-cosine joint interpolation with analytic velocity feedforward."""
    for tick in range(round(seconds / dt)):
        angle = np.pi * tick * dt / seconds
        yield (start + (end - start) * (1 - np.cos(angle)) / 2,
               (end - start) * np.sin(angle) * np.pi / (2 * seconds))


def _summarize_forces(frames):
    summary = {}
    for category in frames[0]:
        summary[category] = {}
        for key in ("normal_N", "tangential_N"):
            values = [frame[category][key] for frame in frames]
            summary[category]["mean_" + key] = float(np.mean(values))
            summary[category]["peak_" + key] = max(values)
    return summary


def run_benchmark(*, target_body_name="target_bottle", side="left", primitive="p1",
                  offset_mm=None, pre_offset_mm=None, palm_mode="side_envelope",
                  idle_pose="pregrasp", lift_m=.14, offline_hand_trajectory=None,
                  target_rot=None):
    """Run the audit's isolated upper-body experiment, with offsets in pelvis axes.

    By default P1 commands aux=860 via its pregrasp pose. For open-loop replay
    pass a sequence of six-channel Stark samples (hold last), or a callable
    taking elapsed seconds and returning one sample, starting at pre-shape.
    Contact summaries cover all ticks. Distal means cover the final second.
    """
    if side not in ("left", "right"):
        raise ValueError("Expected left or right")
    sign = 1 if side == "left" else -1
    if offset_mm is None:
        offset_mm = [-15, sign * 25, 0]
    if pre_offset_mm is None:
        pre_offset_mm = [-65, sign * 70, 0]
    wbc = yaml.safe_load(WBC_CONFIG.read_text())
    params = yaml.safe_load((ROOT / "rua_test/config.yaml").read_text())["sim_tactile_primitives"]
    dt = wbc["SIMULATE_DT"]
    stride = round(1 / (params["loop_hz"] * dt))
    ik = G1KinematicsIK(ROOT / wbc["ROBOT_SCENE"])
    model = ik.model
    model.opt.timestep = dt
    data = mj.MjData(model)
    obj = data.body(target_body_name)
    table_id = model.body("work_table").id
    mj.mj_forward(model, data)
    initial = obj.xpos.copy()
    # Keep all scene objects at their XML poses. Place the standing robot relative to the target.
    root = np.array([initial[0] - .38, initial[1] - sign * .16, PELVIS_Z])
    grasp = initial - root + np.asarray(offset_mm) / 1000
    pre, close, lift = _references(ik, side, grasp, np.asarray(pre_offset_mm) / 1000,
                                   palm_mode, lift_m, target_rot)
    phases = [
        ("pre_shape", pre, pre, .8),
        ("approach", pre, close, 1.6),
        ("settle", close, close, .2),
        ("close", close, close, 2.2),
        ("lift", close, lift, 1.6),
        ("hold", lift, lift, 1.1),
    ]

    joint_to_act = {int(j): i for i, j in enumerate(model.actuator_trnid[:, 0])}
    upper_act = [joint_to_act[j] for j in ik.body_jnt_ids[12:]]
    upper_q, upper_v = ik.body_qpos_adrs[12:], ik.body_dof_adrs[12:]
    hand_joints = [model.joint(f"{side}_{suffix}").id for suffix in REVO2_ACTIVE_SUFFIXES]
    hand_act = [joint_to_act[j] for j in hand_joints]
    hand_q = model.jnt_qposadr[hand_joints]
    palm = data.body(f"{side}_base_link")
    palm_offset = LEFT_PALM_OFFSET_IN_BASE if side == "left" else RIGHT_PALM_OFFSET_IN_BASE
    sensors = [f"{side}_{finger}_touch" for finger in FINGER_NAMES]
    sensor_adr = [model.sensor(n).adr[0] for n in sensors]
    welded = {n: model.body_weldid[model.site_bodyid[model.sensor(n).objid[0]]] for n in sensors}
    controller = SimHandPrimitiveController(side, **params)
    trajectory = offline_hand_trajectory
    if trajectory is not None and not callable(trajectory) and not len(trajectory):
        raise ValueError("Empty hand trajectory")

    data.qpos[:3] = root
    data.qpos[ik.body_qpos_adrs[:12]] = wbc["DEFAULT_DOF_ANGLES"][:12]
    data.qpos[upper_q] = pre
    fixed_q = data.qpos[:upper_q[0]].copy()
    mj.mj_forward(model, data)
    tick = table_pre = table_total = 0
    pre_disp = 0.
    contacts, touch, relative, heights, support = [], [], [], [], []

    def sample_hold():
        relative.append(obj.xpos - (palm.xpos + palm.xmat.reshape(3, 3) @ palm_offset))
        heights.append(obj.xpos[2] - initial[2])
        touch.append(data.sensordata[sensor_adr])
        pairs = model.geom_bodyid[data.contact.geom]
        support.append(np.any((pairs == obj.id).any(axis=1) & (pairs == table_id).any(axis=1)))

    for phase, start, end, duration in phases:
        if phase == "close":
            pre_close_target = rad_to_stark1000(data.ctrl[hand_act]).tolist()
        if trajectory is None and phase in ("pre_shape", "close"):
            controller.sm.set_command(primitive, .22 if phase == "pre_shape" else 1.,
                                      idle_pose=idle_pose)
        for q_des, dq_des in _segment(start, end, duration, dt):
            # Pin only the floating base and legs. All upper joints, fingers
            # (including mimic joints) and free objects evolve under mj_step.
            data.qpos[:len(fixed_q)] = fixed_q
            data.qvel[:upper_v[0]] = 0
            # Support the pinned coordinates against gravity during integration.
            data.qfrc_applied[:upper_v[0]] = data.qfrc_bias[:upper_v[0]]
            data.ctrl[upper_act] = (data.qfrc_bias[upper_v] + KP * (q_des - data.qpos[upper_q])
                                    + KD * (dq_des - data.qvel[upper_v]))
            if tick % stride == 0:
                if trajectory is None:
                    raw = dict(zip(sensors, data.sensordata[sensor_adr]))
                    external = external_touch_forces(model, data, welded, raw)
                    command = controller.step(tick * dt, data.qpos[hand_q], list(external.values()))
                elif callable(trajectory):
                    command = trajectory(tick * dt)
                else:
                    command = trajectory[min(tick // stride, len(trajectory) - 1)]
                if np.shape(command) != (6,) or not np.isfinite(command).all():
                    raise ValueError("Expected six finite Stark positions")
                data.ctrl[hand_act] = stark1000_to_rad(command)
            mj.mj_step(model, data)
            tick += 1

            # xpos, contacts and sensors correspond to the same force evaluation.
            totals = contact_force_breakdown(model, data, side, target_body_name)["totals"]
            contacts.append(totals)
            if totals["work_table"]["count"]:
                table_total += 1
                if phase in ("pre_shape", "approach"):
                    table_pre += 1
            if phase in ("pre_shape", "approach", "settle"):
                pre_disp = max(pre_disp, float(np.linalg.norm(obj.xpos - initial)))
            if phase == "hold":
                sample_hold()

    # mj_step's force evaluation precedes integration. Include the actual
    # endpoint without applying another control or advancing simulation time.
    data.qpos[:len(fixed_q)] = fixed_q
    data.qvel[:upper_v[0]] = 0
    mj.mj_forward(model, data)
    sample_hold()
    window = slice(-round(1 / dt), None)
    return dict(
        dt=dt, gravity=model.opt.gravity.tolist(), hand_stride=stride,
        pre_close_target_1000=pre_close_target,
        min_lift_1s_m=float(min(heights[window])), final_lift_m=float(heights[-1]),
        max_slip_m=float(np.linalg.norm(relative - relative[0], axis=1).max()),
        table_contacts_pre=table_pre, table_contacts_total=table_total,
        pre_contact_obj_disp_m=pre_disp, unintended_support=any(support[window]),
        not_thrown=bool(np.linalg.norm(relative[window], axis=1).max() <= .15),
        contact_summary=_summarize_forces(contacts),
        distal_touch_N=dict(final=touch[-1].tolist(), mean=np.mean(touch[window], axis=0).tolist()),
    )

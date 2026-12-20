"""Rendered RGB-D fixtures. Only the verification code reads MuJoCo ground truth."""
import mujoco as mj
import numpy as np
import yaml

from rua_test.core.kinematics_ik import DEFAULT_MJCF_PATH, REPO_ROOT, BODY_JOINT_NAMES_29


def config():
    return yaml.safe_load((REPO_ROOT / "rua_test/config.yaml").read_text())


def render_scene(multi=False, width=848):
    spec = mj.MjSpec.from_file(str(DEFAULT_MJCF_PATH.with_name("scene_g1_edu_u8_tabletop.xml")))
    targets = {"cardboard_box_geom": ("bimanual_box", [424 - (848 - width) // 2, 185])}
    if multi:
        spec.worldbody.add_geom(name="apple", type=mj.mjtGeom.mjGEOM_SPHERE, pos=[.88, -.26, .765],
                                size=[.045]*3, rgba=[.9, .02, .02, 1])
        spec.worldbody.add_geom(name="bottle", type=mj.mjtGeom.mjGEOM_CYLINDER, pos=[.90, .28, .83],
                                size=[.035, .11, .035], rgba=[.1, .7, .9, 1])
        targets.update(apple=("p2", [555, 210]), bottle=("p1", [277, 174]))
    model = spec.compile()
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    with mj.Renderer(model, height=480, width=width) as renderer:
        renderer.update_scene(data, camera="head_camera")
        bgr = renderer.render()[:, :, ::-1].copy()
        renderer.enable_depth_rendering()
        depth = np.round(renderer.render() * 1000).clip(0, 65535).astype(np.uint16)
    frames = dict(ego_view_bgr=bgr, ego_depth_mm=depth)
    state = dict(body_q=[float(data.joint(n).qpos[0]) for n in BODY_JOINT_NAMES_29],
                 base_quat=data.qpos[3:7].copy())
    table = data.geom("table_top").xpos[2] + model.geom("table_top").size[2] - data.qpos[2]
    truth = {}
    for name, (primitive, point) in targets.items():
        center = data.geom(name).xpos - data.qpos[:3]
        size = model.geom(name).size
        if name == "apple":
            size = np.repeat(size[0], 3)
        elif name == "bottle":
            size = size[[0, 0, 1]]
        truth[name] = dict(point=point, table=table, center=center, extent=2*size,
                           front=center - [size[0], 0, 0], primitive=primitive)
    return frames, state, truth


def errors_mm(obj, target):
    return dict(table=1000 * abs(obj["table_z_m"] - target["table"]),
                center=1000 * np.linalg.norm(obj["center_xyz_m"] - target["center"]),
                front=1000 * np.linalg.norm(obj["front_surface_xyz_m"] - target["front"]),
                extent=1000 * np.max(np.abs(obj["extent_xyz_m"] - target["extent"])))

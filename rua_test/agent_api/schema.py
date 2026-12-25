"""Portable JSON Schemas derived from the SDK signatures, plus allowlisted dispatch."""
from copy import deepcopy
from inspect import Parameter, signature
import json
import math

from .client import G1RuaRobot, failure


def _choice(*values):
    return dict(type="string", enum=list(values))


def _vector(size):
    return dict(type="array", items=dict(type="number"), minItems=size, maxItems=size)


_XYZ = _vector(3)
_POINT = _vector(2)
_PRIMITIVES = [f"p{i}" for i in range(1, 7)]
_OBJ3D = dict(type="object", required=["center_xyz_m"],
               properties=dict(center_xyz_m=_XYZ, extent_xyz_m=_XYZ, frame=_choice("pelvis_level"),
                               table_z_m=dict(anyOf=[dict(type="number"), dict(type="null")]),
                               recommended_primitive=dict(type="string")))
_FIELDS = {
    "side": _choice("left", "right"),
    "preferred_arm": _choice("auto", "left", "right"),
    "palm_mode": _choice("side_envelope", "front_hook", "top_angled"),
    "target_color": _choice("blue", "red", "yellow", "orange", "green", "purple", "cardboard"),
    "target_prompt": dict(anyOf=[dict(type="string"), _POINT]),
    "target_xyz_or_obj3d": dict(anyOf=[_XYZ, _OBJ3D]),
    "obj_3d": _OBJ3D,
    "point_uv": _POINT, "bbox_xyxy": _vector(4),
    "negative_points": dict(type="array", items=_POINT),
    "xyz": _XYZ, "target_xyz_pelvis": _XYZ, "target_xyz": _XYZ, "axis_xyz": _XYZ,
    "text_prompt": dict(type="string"),
    "observe_id": dict(type="integer", minimum=1),
    "action_id": dict(type="integer", minimum=0),
    "epoch": dict(type="integer", minimum=0),
    "force_open": dict(type="boolean"),
    "verify_release": dict(type="boolean"),
    "visual_closed_loop": dict(type="boolean"),
    "max_steps": dict(type="integer", minimum=0),
    "max_retries": dict(type="integer", minimum=0),
    "speed_mps": dict(type="number", exclusiveMinimum=0, maximum=.35),
    "height_m": dict(type="number", minimum=.50, maximum=.78),
    "retract_x_m": dict(type="number", maximum=0),
    "deg": dict(type="number", minimum=-60, maximum=60),
    **{k: dict(type="number", minimum=-.08, maximum=.08) for k in ("dx", "dy", "dz")},
    **{k: dict(type="number", exclusiveMinimum=0) for k in
       ("duration_s", "force_scale", "lift_m", "hover_m", "max_step_m")},
    **{k: dict(type="number", minimum=0) for k in
       ("distance_m", "retract_z_m", "tol_px", "test_lift_m", "hold_check_s", "release_clearance_m")},
    **{k: dict(type="boolean") for k in ("enable_wrist_align", "enable_fk_trim")},
}


def _schema(name):
    method = getattr(G1RuaRobot, name)
    properties, required = {}, []
    for key, arg in signature(method).parameters.items():
        if key == "self":
            continue
        default = arg.default
        if key == "primitive":
            spec = _choice(*(["auto"] if name in ("pick_object", "walk_to_reach") else []), *_PRIMITIVES)
            spec["description"] = "P1 bottle, P2 apple, P3 block, P4 card, P5 hook, P6 cup."
        elif key == "backend":
            extra = "depth_flood" if name in ("locate_3d", "walk_to_reach") else "color"
            spec = _choice("auto", "fallback", "sam2_tiny", extra)
        else:
            spec = dict(_FIELDS.get(key, dict(type="boolean" if isinstance(default, bool) else "number")))
        if default is Parameter.empty:
            required.append(key)
        elif default is not None:
            spec["default"] = default
        properties[key] = spec
    params = dict(type="object", properties=properties, required=required, additionalProperties=False)
    return dict(name=name, description=method.__doc__, parameters=params)


_TOOL_NAMES = (
    "engage", "observe", "locate_3d", "get_robot_state", "walk_to", "walk_to_reach",
    "set_torso_height", "look", "move_hand_to", "nudge_hand", "wrist_align", "pick_object",
    "place_on", "pull_along", "push_along", "grasp", "release", "verify_grasp", "safe_recover",
    "abort", "soft_stop", "turn", "home_arms", "reset_sim_objects",
)
TOOL_SCHEMAS = {name: _schema(name) for name in _TOOL_NAMES}


def get_openai_tools():
    return [dict(type="function", function=deepcopy(tool)) for tool in TOOL_SCHEMAS.values()]


def get_mcp_tools():
    return [dict(name=t["name"], description=t["description"], inputSchema=deepcopy(t["parameters"]))
            for t in TOOL_SCHEMAS.values()]


def _valid(value, spec):
    """Validate just the subset of JSON Schema emitted above, without dependencies."""
    if "anyOf" in spec:
        return any(_valid(value, option) for option in spec["anyOf"])
    kind = spec["type"]
    if kind == "object":
        props = spec["properties"]
        return (isinstance(value, dict) and all(k in value for k in spec["required"])
                and all(_valid(v, props[k]) if k in props else spec.get("additionalProperties", True)
                        for k, v in value.items()))
    if kind == "array":
        return (isinstance(value, list) and spec.get("minItems", 0) <= len(value) <= spec.get("maxItems", math.inf)
                and all(_valid(x, spec["items"]) for x in value))
    if kind in ("number", "integer"):
        return (type(value) in (int, float) and (kind != "integer" or type(value) is int)
                and math.isfinite(value) and value > spec.get("exclusiveMinimum", -math.inf)
                and spec.get("minimum", -math.inf) <= value <= spec.get("maximum", math.inf))
    return type(value) is {"boolean": bool, "string": str, "null": type(None)}[kind] and (
        "enum" not in spec or value in spec["enum"])


def dispatch_tool_call(robot, tool_name, arguments):
    """Accept a decoded MCP arguments object or OpenAI JSON arguments string."""
    try:
        if not isinstance(tool_name, str) or tool_name not in TOOL_SCHEMAS:
            raise ValueError("Unknown tool")
        if isinstance(arguments, str):
            arguments = json.loads(arguments)
        params = TOOL_SCHEMAS[tool_name]["parameters"]
        if not _valid(arguments, params):
            raise ValueError(f"Invalid arguments for {tool_name}. Required fields {params['required']}")
        return getattr(robot, tool_name)(**arguments)
    except (ValueError, TypeError, OverflowError) as exc:
        return failure(tool_name, "INVALID_ARGUMENT", exc)

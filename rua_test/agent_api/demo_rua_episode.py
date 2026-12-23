"""Move the blue bottle to the purple tray in a fresh edu_u8_rua_bench simulation."""
import argparse
import math
import time

from . import G1RuaRobot, dispatch_tool_call


def bottle_after_walk(reach, bottle, locate):
    """Reuse the final RGB-D measurement when it includes the supporting plane."""
    obj = reach.get("relocalized_obj_3d")
    if (isinstance(obj, dict) and not reach.get("needs_relocalize")
            and obj.get("table_z_m") is not None
            and all(isinstance(obj.get(k), list) and len(obj[k]) == 3 and all(map(math.isfinite, obj[k]))
                    for k in ("center_xyz_m", "extent_xyz_m"))):
        return obj
    if reach.get("already_reachable"):
        return bottle
    return locate("blue")


def run(robot, backend="auto"):
    def call(tool, **args):
        reply = dispatch_tool_call(robot, tool, args)
        print(tool, reply["error_code"] or "OK", reply["recovery_hint"], flush=True)
        if not reply["ok"]:
            raise RuntimeError(reply["error"])
        return reply["result"]

    def locate(color):
        frame = call("observe")
        matches = [b for b in frame["visual_color_Candidates_3d"] if b["color"] == color]
        if not matches:
            raise RuntimeError(f"No {color} target")
        point = max(matches, key=lambda b: b["area_px"])["pixel_uv"]
        obj = call("locate_3d", point_uv=point, observe_id=frame["observe_id"], backend=backend)["object_3d"]
        if obj["table_z_m"] is None:
            raise RuntimeError("Missing table plane")
        return obj

    state = call("get_robot_state")
    if state["mode"] != "sim" or not state["has_depth"] or state["camera_age_s"] >= 1:
        raise RuntimeError("Expected a simulator with fresh RGB-D")
    try:
        call("engage")
        time.sleep(1.5)
        bottle = locate("blue")
        reach = call("walk_to_reach", target_xyz_pelvis=bottle["center_xyz_m"], preferred_arm="left",
                     max_steps=5, obj_3d=bottle, primitive="p1", target_color="blue", backend=backend)
        bottle = bottle_after_walk(reach, bottle, locate)
        if not (.14 < bottle["extent_xyz_m"][2] < .23):
            raise RuntimeError("Unexpected bottle geometry")
        call("pick_object", side="left", target_xyz_or_obj3d=bottle, primitive="p1",
             enable_wrist_align=False, target_color="blue", backend=backend, max_retries=1)
        call("verify_grasp", side="left", primitive="p1", test_lift_m=0.)
        # Re-locate the tray after picking so pelvis drift/yaw during pick does not stale it.
        tray = locate("purple")
        if tray["extent_xyz_m"][2] >= .05:
            raise RuntimeError("Unexpected tray geometry")
        tx, ty, _ = tray["center_xyz_m"]
        surface = tray["table_z_m"] + .008
        return call("place_on", side="left", table_z=surface,
                    target_xyz=[tx, ty, surface], verify_release=True)
    except BaseException:
        robot.abort()
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--daemon-url", default="http://127.0.0.1:18765")
    parser.add_argument("--backend", choices=["auto", "fallback", "sam2_tiny"], default="auto")
    args = parser.parse_args()
    run(G1RuaRobot(args.daemon_url), args.backend)

"""Move the blue bottle to the purple tray in a fresh edu_u8_rua_bench simulation."""
import argparse
import time

from . import G1RuaRobot, dispatch_tool_call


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
        # Visual closed-loop walk until the bottle is comfortably inside left-arm reach.
        for _ in range(3):
            reach = bottle.get("reachability") or {}
            if bottle["center_xyz_m"][0] <= 0.46 and reach.get("reachable_left", True):
                break
            call("walk_to_reach", target_xyz_pelvis=bottle["center_xyz_m"], preferred_arm="left")
            bottle = locate("blue")
        tray = locate("purple")
        if not (.14 < bottle["extent_xyz_m"][2] < .23 and tray["extent_xyz_m"][2] < .05):
            raise RuntimeError("Unexpected bottle or tray geometry")
        pick = call("pick_object", side="left", target_xyz_or_obj3d=bottle, primitive="p1",
                    enable_wrist_align=True, target_color="blue", backend=backend)
        call("verify_grasp", side="left", primitive="p1", test_lift_m=0.)
        # Carry the palm offset through placement, including trim and wrist nudges.
        lift = next(s["result"] for s in pick["stages"] if s["stage"] == "lift")
        gx, gy, gz = lift["clamped_xyz"]
        gz -= pick["plan"]["lift_xyz"][2] - pick["plan"]["grasp_xyz"][2]
        bx, by, _ = bottle["center_xyz_m"]
        tx, ty, _ = tray["center_xyz_m"]
        surface = tray["table_z_m"] + .008
        return call("place_on", side="left", table_z=surface,
                    target_xyz=[tx + gx - bx, ty + gy - by, surface + gz - bottle["table_z_m"] + .015])
    except BaseException:
        robot.abort()
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--daemon-url", default="http://127.0.0.1:18765")
    parser.add_argument("--backend", choices=["auto", "fallback", "sam2_tiny"], default="auto")
    args = parser.parse_args()
    run(G1RuaRobot(args.daemon_url), args.backend)

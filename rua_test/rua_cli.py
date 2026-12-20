#!/usr/bin/env python3
"""Atomic CLI Skills for RUA (Robot Use Agent) (`rua_cli.py`).

Talks to the local 50 Hz `rua_daemon.py` HTTP server (`http://127.0.0.1:18765`) so an LLM agent
can perceive 3 cameras + metric depth + 10-finger tactile state and execute bounded, safe
whole-body locomotion + arm IK + tactile grasping skills step by step.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Dict, Optional
import urllib.error
import urllib.request


def call_daemon(base_url: str, path: str, payload: Optional[Dict[str, Any]] = None, timeout: float = 20.0) -> Dict[str, Any]:
    url = f"{base_url.rstrip('/')}{path}"
    if payload is None:
        req = urllib.request.Request(url, method="GET")
    else:
        raw = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=raw, headers={"Content-Type": "application/json"}, method="POST")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        err_txt = exc.read().decode("utf-8", errors="replace")
        return {"ok": False, "http_status": exc.code, "error": err_txt}
    except Exception as exc:
        return {"ok": False, "error": f"Failed to reach rua_daemon at {url}: {exc}"}


def main() -> None:
    parser = argparse.ArgumentParser(description="RUA Atomic Robot Control CLI")
    parser.add_argument("--url", type=str, default="http://127.0.0.1:18765", help="rua_daemon base URL")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status", help="Read live 29-DOF joints, FK palm 3D poses, and 10-finger tactile state")
    sub.add_parser("engage", help="Engage SONIC 50Hz ZMQManager planner policy in IDLE standing")
    sub.add_parser("stop", help="Soft-stop locomotion to IDLE and hold current arm posture")

    p_obs = sub.add_parser("observe", help="Capture annotated 3-camera + depth + tactile snapshot & telemetry")
    p_obs.add_argument("--save", type=str, default=None, help="Optional custom output JPEG path")

    p_3d = sub.add_parser("pixel_to_3d", help="Back-project head camera pixel (u, v) + Z16 depth to pelvis_level 3D meters")
    p_3d.add_argument("--u", type=float, required=True, help="Horizontal pixel in the native head image (0 to width - 1)")
    p_3d.add_argument("--v", type=float, required=True, help="Vertical pixel in the native head image (0 to height - 1)")

    for name in ("locate_3d", "segment_preview"):
        locate = sub.add_parser(name, help="Segment a head RGB-D object and estimate pelvis-frame geometry")
        locate.add_argument("--u", type=int)
        locate.add_argument("--v", type=int)
        locate.add_argument("--negative-point", action="append", type=int, nargs=2, metavar=("U", "V"))
        locate.add_argument("--bbox-xyxy", "--bbox", type=int, nargs=4, metavar=("X1", "Y1", "X2", "Y2"))
        locate.add_argument("--text-prompt", "--text")
        locate.add_argument("--backend", choices=("auto", "sam2_tiny", "fallback"))
        locate.add_argument("--save-preview", action="store_true")
        locate.add_argument("--return-jpeg", action="store_true")
    sub.add_parser("unload_perception", help="Release SAM and its worker CUDA context")

    reach = sub.add_parser("walk_to_reach", help="Approach a pelvis-frame target in bounded steps")
    reach.add_argument("--xyz", "--target-xyz-pelvis", dest="target_xyz_pelvis", type=float, nargs=3, required=True)
    reach.add_argument("--preferred-arm", choices=("auto", "left", "right"), default="auto")
    reach.add_argument("--max-steps", type=int, default=3)
    skills = {"walk_to_reach": reach}
    for name in ("nudge_hand", "pick_object", "place_on", "pull_along", "push_along"):
        cmd = skills[name] = sub.add_parser(name)
        cmd.add_argument("--side", choices=("left", "right"), required=True)
        if name in ("pick_object", "place_on"):
            cmd.add_argument("--table-z", type=float)
        else:
            cmd.add_argument("--duration", "--duration-s", dest="duration_s", type=float,
                             default=.8 if name == "nudge_hand" else 1.5)
        if name in ("pull_along", "push_along"):
            cmd.add_argument("--axis", "--axis-xyz", dest="axis_xyz", type=float, nargs=3, required=True)
            cmd.add_argument("--distance", "--distance-m", dest="distance_m", type=float, required=True)
    for axis in ("dx", "dy", "dz"):
        skills["nudge_hand"].add_argument("--" + axis, type=float, default=0.)
    pick = skills["pick_object"]
    source = pick.add_mutually_exclusive_group(required=True)
    source.add_argument("--xyz", "--target-xyz", dest="target_xyz_or_obj3d", type=float, nargs=3)
    source.add_argument("--object-3d", dest="target_xyz_or_obj3d", type=json.loads, help="Object3D JSON")
    pick.add_argument("--primitive", default="auto")
    pick.add_argument("--lift-m", type=float, default=.14)
    pick.add_argument("--force-scale", type=float, default=1.)
    pick.add_argument("--enable-fk-trim", action=argparse.BooleanOptionalAction)
    pick.add_argument("--enable-wrist-align", action=argparse.BooleanOptionalAction)
    skills["abort"] = sub.add_parser("abort", help="Freeze measured posture and interrupt active motion")
    for name in ("wrist_align", "verify_grasp", "safe_recover"):
        cmd = skills[name] = sub.add_parser(name)
        cmd.add_argument("--side", choices=("left", "right"), required=True)
    wrist = skills["wrist_align"]
    for cmd in (wrist, pick):
        cmd.add_argument("--target-color", "--color")
        cmd.add_argument("--target-prompt", "--prompt")
        cmd.add_argument("--backend", choices=("auto", "sam2_tiny", "color", "fallback"), default="auto")
    wrist.add_argument("--target-xyz-pelvis", "--xyz", type=float, nargs=3)
    wrist.add_argument("--table-z", type=float)
    wrist.add_argument("--max-steps", type=int, default=3)
    wrist.add_argument("--max-step-m", type=float, default=.03)
    wrist.add_argument("--tol-px", type=float, default=28.)
    verify = skills["verify_grasp"]
    verify.add_argument("--primitive")
    verify.add_argument("--test-lift-m", type=float, default=.05)
    verify.add_argument("--hold-check-s", type=float, default=.35)
    recover = skills["safe_recover"]
    recover.add_argument("--retract-z-m", type=float, default=.10)
    recover.add_argument("--retract-x-m", type=float, default=-.06)
    recover.add_argument("--go-home", action="store_true")
    place = skills["place_on"]
    place.add_argument("--xyz", "--target-xyz", dest="target_xyz", type=float, nargs=3, required=True)
    place.add_argument("--hover-m", type=float, default=.10)
    place.add_argument("--release-clearance-m", type=float, default=.05)

    p_walk = sub.add_parser("walk", help="Walk in body-local direction (auto-returns to IDLE after duration)")
    p_walk.add_argument("--vx", type=float, default=0.0, help="Forward/backward speed m/s (+forward, -backward)")
    p_walk.add_argument("--vy", type=float, default=0.0, help="Strafe speed m/s (+left, -right)")
    p_walk.add_argument("--duration", type=float, default=1.2, help="Walk duration seconds (max 3.0s)")

    p_turn = sub.add_parser("turn", help="Turn in place by delta degrees (+left/CCW, -right/CW)")
    p_turn.add_argument("--deg", type=float, required=True, help="Delta yaw degrees")

    p_squat = sub.add_parser("squat", help="Adjust body squat height or return to standing")
    p_squat.add_argument("--height", type=float, default=-1.0, help="Target height [0.50..0.78] m, or -1 to stand")

    p_look = sub.add_parser("look", help="Tilt/turn torso waist to aim head camera")
    p_look.add_argument("--waist-pitch", type=float, default=0.0, help="Waist pitch rad (+forward/down, e.g. 0.22)")
    p_look.add_argument("--waist-yaw", type=float, default=0.0, help="Waist yaw rad (+left, -right)")
    p_look.add_argument("--duration", type=float, default=1.2)

    p_arm = sub.add_parser("move_arm", help="Move left/right palm (or wrist) to 3D target in pelvis_level frame via IK")
    p_arm.add_argument("--side", type=str, choices=["left", "right"], required=True)
    p_arm.add_argument("--xyz", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"), help="Absolute [x y z] in pelvis_level meters")
    p_arm.add_argument("--delta-xyz", type=float, nargs=3, default=None, metavar=("DX", "DY", "DZ"), help="Relative [dx dy dz] meters from current palm")
    p_arm.add_argument("--style", type=str, choices=["side", "top"], default="side", help="Grasp wrist orientation preset")
    p_arm.add_argument("--rpy", type=float, nargs=3, default=None, help="Optional explicit wrist [roll pitch yaw] rad")
    p_arm.add_argument("--wrist-frame", action="store_true", help="Target wrist_yaw_link instead of palm grasp pocket")
    p_arm.add_argument("--allow-waist", action="store_true", help="Allow small waist yaw/pitch assist in IK")
    p_arm.add_argument("--duration", type=float, default=1.6)

    p_bi = sub.add_parser("move_bimanual", help="Move BOTH left and right palms synchronously in pelvis_level frame")
    p_bi.add_argument("--left-xyz", type=float, nargs=3, required=True, metavar=("LX", "LY", "LZ"))
    p_bi.add_argument("--right-xyz", type=float, nargs=3, required=True, metavar=("RX", "RY", "RZ"))
    p_bi.add_argument("--style", type=str, choices=["side", "top"], default="side")
    p_bi.add_argument("--left-rpy", type=float, nargs=3, default=None)
    p_bi.add_argument("--right-rpy", type=float, nargs=3, default=None)
    p_bi.add_argument("--wrist-frame", action="store_true")
    p_bi.add_argument("--allow-waist", action="store_true", help="Allow shared waist_pitch assist (default False keeps upright torso)")
    p_bi.add_argument("--duration", type=float, default=1.6)

    for arm in (p_arm, p_bi):
        arm.add_argument("--palm-mode", choices=["side_envelope", "top_angled", "front_hook", "custom_rot"],
                         help="Approach frame. Supply wrist RPY for custom_rot.")
        arm.add_argument("--min-z-pelvis", type=float, help="Minimum palm height throughout the trajectory")

    p_home = sub.add_parser("home_arms", help="Smoothly return upper body to comfortable default posture")
    p_home.add_argument("--release", action="store_true", help="Release upper-body override back to locomotion planner")
    p_home.add_argument("--duration", type=float, default=1.6)
    sub.add_parser("reset_sim_objects", help="Reset MuJoCo tabletop objects and drawer to initial pose (sim only)")

    p_hand = sub.add_parser("hand", help="Command BrainCo Revo2 dexterous hand preset or 6-DOF positions [0..1000]")
    p_hand.add_argument("--side", type=str, choices=["left", "right", "both"], required=True)
    p_hand.add_argument("--preset", type=str, choices=["rest", "open", "pre_grasp", "pinch", "fist_4f", "fist"], default=None)
    p_hand.add_argument("--pos", type=int, nargs=6, default=None, help="Explicit 6-DOF [thumb_flex thumb_aux index middle ring pinky] 0..1000")
    p_hand.add_argument("--speed", type=int, default=350)

    sub.add_parser("primitives", help="List Revo2 P0–P6 tactile primitives and aliases")
    primitive = sub.add_parser("primitive", help="Update a staged tactile grasp or release with P0")
    primitive.add_argument("--side", choices=["left", "right", "both"], required=True)
    primitive.add_argument("--name", required=True, help="P0–P6, canonical name or alias")
    primitive.add_argument("--progress", type=float, default=1.0, help="0 releases, 0.22 shapes, 1 closes")
    primitive.add_argument("--use-force-hold", action=argparse.BooleanOptionalAction, default=True)
    primitive.add_argument("--force-scale", type=float, default=1.0)
    primitive.add_argument("--idle-pose", choices=["open", "pregrasp"], default="open")
    primitive.add_argument("--wait-s", type=float, default=0, help="Refresh tactile snapshot after up to 5 s")

    p_grasp = sub.add_parser("grasp_tactile", help="Close Revo2 fingers until fingertip tactile sensors confirm contact")
    p_grasp.add_argument("--side", type=str, choices=["left", "right"], required=True)
    p_grasp.add_argument("--style", type=str, choices=["power", "pinch"], default="power")
    p_grasp.add_argument("--thresh", type=float, default=None, help="Optional override tactile threshold")

    args = parser.parse_args()

    if args.cmd in skills:
        payload = {key: val for key, val in vars(args).items() if key not in ("cmd", "url")}
        res = call_daemon(args.url, "/" + args.cmd, payload, timeout=120.)
    elif args.cmd == "status":
        res = call_daemon(args.url, "/status")
    elif args.cmd == "engage":
        res = call_daemon(args.url, "/engage", {})
    elif args.cmd == "stop":
        res = call_daemon(args.url, "/stop", {})
    elif args.cmd == "observe":
        res = call_daemon(args.url, "/observe", {"save_path": args.save})
    elif args.cmd == "pixel_to_3d":
        res = call_daemon(args.url, "/pixel_to_3d", {"u": args.u, "v": args.v})
    elif args.cmd in ("locate_3d", "segment_preview"):
        if (args.u is None) != (args.v is None):
            parser.error("Pass --u and --v together")
        if args.u is None and not args.bbox_xyxy and not args.text_prompt:
            parser.error("Provide --u and --v, --bbox or --text")
        res = call_daemon(args.url, "/" + args.cmd, {
            "point_uv": [args.u, args.v] if args.u is not None else None,
            "negative_points": args.negative_point, "bbox_xyxy": args.bbox_xyxy,
            "text_prompt": args.text_prompt, "backend": args.backend,
            "save_preview": args.save_preview, "return_jpeg": args.return_jpeg,
        }, timeout=60.)
    elif args.cmd == "unload_perception":
        res = call_daemon(args.url, "/perception/unload", {})
    elif args.cmd == "walk":
        res = call_daemon(args.url, "/walk", {"vx": args.vx, "vy": args.vy, "duration_s": args.duration})
    elif args.cmd == "turn":
        res = call_daemon(args.url, "/turn", {"deg": args.deg})
    elif args.cmd == "squat":
        res = call_daemon(args.url, "/squat", {"height_m": args.height})
    elif args.cmd == "look":
        res = call_daemon(args.url, "/look", {"waist_pitch": args.waist_pitch, "waist_yaw": args.waist_yaw, "duration_s": args.duration})
    elif args.cmd == "move_arm":
        res = call_daemon(
            args.url,
            "/move_arm",
            {
                "side": args.side,
                "xyz": args.xyz,
                "delta_xyz": args.delta_xyz,
                "grasp_style": args.style,
                "palm_mode": args.palm_mode,
                "min_z_pelvis": args.min_z_pelvis,
                "rpy": args.rpy,
                "use_palm_center": not args.wrist_frame,
                "allow_waist": args.allow_waist,
                "duration_s": args.duration,
            },
        )
    elif args.cmd == "move_bimanual":
        res = call_daemon(
            args.url,
            "/move_bimanual",
            {
                "left_xyz": args.left_xyz,
                "right_xyz": args.right_xyz,
                "grasp_style": args.style,
                "palm_mode": args.palm_mode,
                "min_z_pelvis": args.min_z_pelvis,
                "left_rpy": args.left_rpy,
                "right_rpy": args.right_rpy,
                "use_palm_center": not args.wrist_frame,
                "allow_waist": args.allow_waist,
                "duration_s": args.duration,
            },
        )
    elif args.cmd == "home_arms":
        res = call_daemon(args.url, "/home_arms", {"release_override": args.release, "duration_s": args.duration})
    elif args.cmd == "reset_sim_objects":
        res = call_daemon(args.url, "/reset_sim_objects", {})
    elif args.cmd == "hand":
        res = call_daemon(args.url, "/hand", {"side": args.side, "preset": args.preset, "pos_1000": args.pos, "speed": args.speed})
    elif args.cmd == "primitives":
        res = call_daemon(args.url, "/hand/primitives")
    elif args.cmd == "primitive":
        res = call_daemon(args.url, "/hand/primitive", {
            "side": args.side, "primitive": args.name, "progress": args.progress,
            "use_force_hold": args.use_force_hold, "force_scale": args.force_scale,
            "idle_pose": args.idle_pose, "wait_s": args.wait_s,
        })
    elif args.cmd == "grasp_tactile":
        res = call_daemon(args.url, "/grasp_tactile", {"side": args.side, "style": args.style, "force_thresh": args.thresh})
    else:
        res = {"ok": False, "error": f"Unhandled command {args.cmd}"}

    print(json.dumps(res, indent=2, ensure_ascii=False))
    sys.exit(0 if res.get("ok", True) else 1)


if __name__ == "__main__":
    main()

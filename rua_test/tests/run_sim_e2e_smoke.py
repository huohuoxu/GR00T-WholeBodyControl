#!/usr/bin/env python3
"""Run against a fresh edu_u8_rua_bench, SONIC zmq_manager and RUA sim daemon."""
import argparse
import math
from pathlib import Path
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from rua_test.agent_api.demo_rua_episode import bottle_after_walk
from rua_test.rua_cli import call_daemon


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def run(url, backend, enable_wrist_align=False):
    done = threading.Event()
    failures = []
    tilts = []

    def request(path, body=None, timeout=90):
        require(not failures, str(failures))
        response = call_daemon(url, path, body, timeout=timeout)
        require(response.get("ok"), f"{path} failed at {response.get('failed_stage')}: {response.get('error')}")
        require(not failures, str(failures))
        return response

    def check(status):
        require(status["mode"] == "sim" and status["engaged"] and status["sonic_connected"],
                "Expected an engaged simulator with live SONIC telemetry")
        require(status["sonic_age_s"] < .5 and status["has_depth"] and status["camera_age_s"] < 1.,
                "Stale SONIC or RGB-D telemetry")
        q = status["base_quat_wxyz"]
        require(abs(math.hypot(*q) - 1) < .02, "Invalid IMU quaternion")
        _, x, y, _ = q
        tilt = math.degrees(math.acos(max(-1., 1 - 2*(x*x + y*y))))
        require(tilt < 25, f"Excessive base tilt {tilt:.2f} deg")
        tilts.append(tilt)
        joints = status["upper_body_q_rad"]
        require(len(joints) == 17 and all(map(math.isfinite, joints)), "Invalid joint feedback")

    def monitor():
        while not done.wait(.2):
            try:
                check(request("/status", timeout=2))
            except Exception as exc:
                failures.append(str(exc))
                call_daemon(url, "/abort", {}, timeout=3)
                return

    def blob(color):
        observation = request("/observe")
        candidates = observation["visual_color_Candidates_3d"]
        matches = [v for v in candidates if v["color"] == color and "xyz_pelvis_m" in v]
        require(matches, f"Missing {color} RGB-D region")
        return dict(max(matches, key=lambda v: v["area_px"]), observe_id=observation["observe_id"])

    def locate(color):
        candidate = blob(color)
        point = candidate["pixel_uv"]
        result = request("/locate_3d", dict(point_uv=point, backend=backend, save_preview=True,
                                            use_last_observe=True, observe_id=candidate["observe_id"]))
        obj = result["object_3d"]
        print(color, point, result["backend_used"], obj["center_xyz_m"],
              "extent_xyz_m", obj["extent_xyz_m"], result["preview_path"], flush=True)
        require(obj["table_z_m"] is not None, "No supporting table plane")
        return obj

    status = request("/status")
    require(status["mode"] == "sim", "Simulation only. Refusing to engage hardware.")
    require(status["has_depth"] and status["camera_age_s"] < 1., "Start image publishing before engage")
    watchdog = threading.Thread(target=monitor, daemon=True)
    try:
        check(request("/engage", {}))
        watchdog.start()
        time.sleep(1.5)  # Let SONIC settle after the elastic band releases.
        bottle = locate("blue")
        require(.14 < bottle["extent_xyz_m"][2] < .23, f"Unexpected bottle extent_xyz_m={bottle['extent_xyz_m']}")
        reach = request("/walk_to_reach", dict(target_xyz_pelvis=bottle["center_xyz_m"],
                                               preferred_arm="left", max_steps=5, target_color="blue", backend=backend,
                                               obj_3d=bottle, primitive="p1"))
        print("Approach", reach, flush=True)
        bottle = bottle_after_walk(reach, bottle, locate)
        require(.14 < bottle["extent_xyz_m"][2] < .23, f"Lost bottle, extent_xyz_m={bottle['extent_xyz_m']}")
        pick = request("/pick_object", dict(side="left", target_xyz_or_obj3d=bottle, primitive="p1",
                                           enable_fk_trim=True, enable_wrist_align=enable_wrist_align,
                                           target_color="blue", backend=backend))
        log = {s["stage"]: s["result"] for s in pick["stages"]}
        print("FK trim", log["approach"]["fk_trim"], "wrist", log.get("wrist_align"), flush=True)
        if enable_wrist_align:
            require(log["wrist_align"]["aligned"] is True, "Wrist alignment failed")
        require(log["verify_hold"]["verdict"] == "GRASPED", "Post-lift verification failed")
        verify = request("/verify_grasp", dict(side="left", primitive="p1", test_lift_m=0.))
        require(verify["verdict"] == "GRASPED", "Could not sustain grasp")
        dz = (log["lift"]["measured_fk_after"]["left_palm_xyz"][2] -
              log["approach"]["measured_fk_after"]["left_palm_xyz"][2])
        print("Measured lift", dz, "m, tactile", log["verify_hold"], flush=True)
        require(dz > .08 and log["verify_hold"]["ok"], "Lift or contact verification failed")
        # Measure the tray in the current pelvis frame. The server owns the grasp offset.
        tray = locate("purple")
        require(.10 < tray["extent_xyz_m"][1] < .21 and tray["extent_xyz_m"][2] < .05,
                f"Unexpected tray geometry, extent_xyz_m={tray['extent_xyz_m']}")
        tx, ty, _ = tray["center_xyz_m"]
        surface = tray["table_z_m"] + .008
        place = request("/place_on", dict(side="left", target_xyz=[tx, ty, surface],
                                          table_z=surface, verify_release=True))
        placement = {s["stage"]: s["result"] for s in place["stages"]}
        print("Placement", list(placement), flush=True)
        require(place["transform_source"] == "server_held_object", "Missing held-object transform")
        require(placement["verify_release"]["ok"] is True, "Release verification failed")
        time.sleep(.8)
        status = request("/status")
        check(status)
        hand = status["hands"]["primitive_status"]["left"]
        require(hand["primitive"] == "open" and hand["stage"] == "IDLE", "Hand did not release")
        arm = status["arm_state"]["left"]
        require(arm["grasp_phase"] == "IDLE" and arm["object_info"] is None, "Held state after release")
        x, y, z = blob("blue")["xyz_pelvis_m"]
        # The visible surface is up to one bottle radius nearer than the axis.
        require(math.hypot(x-tx, y-ty) < .075 and surface < z < surface + .22,
                f"Released bottle outside tray region at {(x, y, z)}")
        request("/safe_recover", dict(side="left"))
        status = request("/status")
        check(status)
        arm = status["arm_state"]["left"]
        require(arm["grasp_phase"] == "IDLE" and arm["object_info"] is None, "Held state after recovery")
    except BaseException:
        call_daemon(url, "/abort", {}, timeout=3)
        raise
    finally:
        done.set()
        if watchdog.is_alive():
            watchdog.join(timeout=6)
    require(not failures, str(failures))
    print(f"PASS | {len(tilts)} stability samples | max tilt {max(tilts):.2f} deg | lift {dz:.3f} m")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:18765")
    parser.add_argument("--backend", choices=["auto", "sam2_tiny", "fallback"], default="auto")
    parser.add_argument("--wrist-align", action="store_true", help="Require strict wrist alignment before closure")
    args = parser.parse_args()
    run(args.url, args.backend, enable_wrist_align=args.wrist_align)

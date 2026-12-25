"""Synchronous, stateless RUA client. No automatic retries of physical actions."""
import http.client
import json
import math
import urllib.error
import urllib.request


HINTS = {
    "UNREACHABLE": "CHECK_CLEARANCE_WALK_TO_REACH_AND_RELOCATE",
    "APPROACH_TRACKING_SHORTFALL": "CHECK_CLEARANCE_WALK_TO_REACH_AND_RELOCATE",
    "EMPTY_GRASP": "RETRY_NUDGE_CLOSER",
    "PARTIAL_CONTACT": "RETRY_WRIST_ALIGN",
    "SLIPPED": "SWITCH_PRIMITIVE",
    "ABORTED": "CHECK_STATE_BEFORE_RESUMING",
    "BUSY": "WAIT_FOR_CURRENT_ACTION",
    "DISCONNECTED": "CHECK_DAEMON_AND_SONIC_THEN_READ_STATE",
    "INVALID_ARGUMENT": "CHECK_TOOL_SCHEMA_AND_UNITS",
    "PERCEPTION_FAILED": "OBSERVE_AGAIN_AND_REFRESH_PROMPT",
    "ACTION_FAILED": "CHECK_STATE_AND_FAILED_STAGE",
}


def _error_code(tool, result, status):
    if status == 409:
        return "BUSY"
    if result.get("aborted"):
        return "ABORTED"
    last = (result.get("stages") or [{}])[-1].get("result", {})
    for source in (result, last):
        for field in ("error_code", "verdict", "error"):
            code = str(source.get(field)).upper()
            if code in HINTS:
                return code
    message = str(result.get("error", "")).lower()
    if "cancel" in message or "abort" in message:
        return "ABORTED"
    if "busy" in message or "in progress" in message:
        return "BUSY"
    if status in (502, 503, 504) or "disconnect" in message or "connection refused" in message:
        return "DISCONNECTED"
    if any(word in message for word in ("unreachable", "workspace", "ik reach", "clearance")):
        return "UNREACHABLE"
    if status in (400, 422):
        return "INVALID_ARGUMENT"
    if tool in ("observe", "locate_3d", "wrist_align") or result.get("failed_stage") == "wrist_align":
        return "PERCEPTION_FAILED"
    return "ACTION_FAILED"


def envelope(tool, result, status=200, state=None):
    ok = result.get("ok") is True and 200 <= status < 300
    code = None if ok else _error_code(tool, result, status)
    summary = {k: (state or {}).get(k) for k in ("mode", "engaged", "sonic_connected")}
    last = (result.get("stages") or [{}])[-1].get("result", {})
    stage_hint = next(
        (src.get("recovery_hint") for src in (result, last)
         if isinstance(src, dict) and isinstance(src.get("recovery_hint"), str)
         and src["recovery_hint"] not in ("", "NONE")),
        None,
    )
    return dict(ok=ok, tool=tool, error_code=code,
                error=None if ok else result.get("error") or code,
                recovery_hint="NONE" if ok else (stage_hint or HINTS[code]),
                result=result, state_summary=summary)


def failure(tool, code, message):
    return envelope(tool, dict(ok=False, error_code=code, error=str(message)))


class G1RuaRobot:
    """Coordinates are meters in pelvis_level (+X forward, +Y left, +Z up)."""

    def __init__(self, daemon_url="http://127.0.0.1:18765", timeout_s=60.0):
        self.daemon_url = daemon_url.rstrip("/")
        self.timeout_s = timeout_s
        self._http = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _request(self, path, body, timeout):
        data = None if body is None else json.dumps(body, allow_nan=False).encode()
        req = urllib.request.Request(self.daemon_url + path, data, {"Content-Type": "application/json"})
        try:
            response = self._http.open(req, timeout=timeout)
        except urllib.error.HTTPError as exc:
            response = exc
        with response:
            raw = response.read()
            try:
                result = json.loads(raw)
            except ValueError:
                result = None
            if not isinstance(result, dict):
                result = dict(ok=False, error=f"Invalid daemon response (HTTP {response.status})")
            return result, response.status

    def _call(self, tool, path=None, **kwargs):
        # The raw primitive route defaults to both hands when side is omitted.
        if "side" in kwargs and kwargs["side"] not in ("left", "right"):
            return failure(tool, "INVALID_ARGUMENT", "Specify left or right")
        body = None if path == "/status" else {k: v for k, v in kwargs.items() if v is not None}
        try:
            result, status = self._request(path or "/" + tool, body, self.timeout_s)
        except (TypeError, ValueError, OverflowError) as exc:
            return failure(tool, "INVALID_ARGUMENT", exc)
        except (OSError, http.client.HTTPException) as exc:
            return failure(tool, "DISCONNECTED", exc)

        state = result["state"] if isinstance(result.get("state"), dict) else result
        # Never delay cancellation or retry a completed action on telemetry failure.
        if ("engaged" not in state and tool not in ("abort", "get_robot_state")
                and status != 409 and not result.get("aborted")):
            try:
                state, _ = self._request("/status", None, min(1., self.timeout_s))
            except (OSError, http.client.HTTPException):
                pass
        if tool == "engage" and result.get("sonic_connected") is False:
            result = dict(result, ok=False, error="SONIC disconnected")
        return envelope(tool, result, status, state)

    def engage(self):
        """Start SONIC control and settle the arms."""
        return self._call("engage")

    def observe(self):
        """Capture the panel, RGB-D observation ID, FK and color candidates."""
        return self._call("observe")

    def locate_3d(self, point_uv=None, *, bbox_xyxy=None, negative_points=None, text_prompt=None,
                  backend="auto", observe_id=None, use_last_observe=False, save_preview=False, return_jpeg=False):
        """Segment a head pixel, inclusive box or color phrase. An observe_id pins the source frame."""
        if point_uv is None and bbox_xyxy is None and not text_prompt:
            return failure("locate_3d", "INVALID_ARGUMENT", "Provide point_uv, bbox_xyxy or text_prompt")
        return self._call("locate_3d", point_uv=point_uv, bbox_xyxy=bbox_xyxy, negative_points=negative_points,
                          text_prompt=text_prompt, backend=backend, observe_id=observe_id,
                          use_last_observe=use_last_observe or observe_id is not None,
                          save_preview=save_preview, return_jpeg=return_jpeg)

    def get_robot_state(self):
        """Read mode, SONIC connection, engagement, FK, hand forces and camera age."""
        return self._call("get_robot_state", "/status")

    def walk_to(self, dx_m, dy_m, speed_mps=.2):
        """Walk one relative XY displacement, at most 3 seconds and 0.35 m/s. Re-locate afterwards."""
        try:
            distance = math.hypot(dx_m, dy_m)
            if not 0 < speed_mps <= .35 or not 0 < distance <= speed_mps * 3 + 1e-9:
                raise ValueError("Expected nonzero displacement within speed and duration limits")
            duration = max(.1, distance / speed_mps)
            return self._call("walk_to", "/walk", vx=dx_m / duration, vy=dy_m / duration, duration_s=duration)
        except (TypeError, ValueError, OverflowError) as exc:
            return failure("walk_to", "INVALID_ARGUMENT", exc)

    def walk_to_reach(self, target_xyz_pelvis, preferred_arm="auto", max_steps=5,
                      primitive="auto", obj_3d=None, target_color=None, backend="auto", visual_closed_loop=None):
        """Approach within arm reach. Supply a color for RGB-D feedback. Refresh if needs_relocalize."""
        return self._call("walk_to_reach", target_xyz_pelvis=target_xyz_pelvis, preferred_arm=preferred_arm,
                          max_steps=max_steps, primitive=primitive, obj_3d=obj_3d, target_color=target_color,
                          backend=backend, visual_closed_loop=visual_closed_loop)

    def set_torso_height(self, height_m=None):
        """Squat to the specified height in meters, or stand when omitted."""
        return self._call("set_torso_height", "/squat", height_m=height_m)

    def look(self, waist_pitch_rad=0., waist_yaw_rad=0., duration_s=1.2):
        """Aim the torso in radians."""
        return self._call("look", "/look", waist_pitch=waist_pitch_rad, waist_yaw=waist_yaw_rad,
                          duration_s=duration_s)

    def move_hand_to(self, side, xyz, palm_mode="side_envelope", duration_s=1.6, allow_waist=False,
                     min_z_pelvis=None):
        """Move the palm to pelvis XYZ in meters with bounded IK."""
        return self._call("move_hand_to", "/move_arm", side=side, xyz=xyz, palm_mode=palm_mode,
                          duration_s=duration_s, allow_waist=allow_waist, min_z_pelvis=min_z_pelvis)

    def nudge_hand(self, side, dx=0., dy=0., dz=0., duration_s=.8, min_z_pelvis=None):
        """Translate a palm by up to 8 cm per axis, keeping orientation."""
        return self._call("nudge_hand", side=side, dx=dx, dy=dy, dz=dz, duration_s=duration_s,
                          min_z_pelvis=min_z_pelvis)

    def wrist_align(self, side, target_color=None, target_prompt=None, target_xyz_pelvis=None,
                    max_steps=3, max_step_m=.03, tol_px=28., backend="auto", table_z=None, min_z_pelvis=None):
        """Align using a wrist color, pixel prompt or pelvis target. Success requires tolerance."""
        return self._call("wrist_align", side=side, target_color=target_color, target_prompt=target_prompt,
                          target_xyz_pelvis=target_xyz_pelvis, max_steps=max_steps, max_step_m=max_step_m,
                          tol_px=tol_px, backend=backend, table_z=table_z, min_z_pelvis=min_z_pelvis)

    def pick_object(self, side, target_xyz_or_obj3d, primitive="auto", lift_m=.14, force_scale=1.,
                    table_z=None, enable_fk_trim=None, enable_wrist_align=None, target_color=None,
                    target_prompt=None, backend="auto", *, max_retries=0):
        """Pick a fresh object_3d or XYZ center. Optional retries cover approach or hold failures before lift."""
        if type(max_retries) is not int or max_retries < 0:
            return failure("pick_object", "INVALID_ARGUMENT", "max_retries must be a non-negative integer")
        return self._call("pick_object", side=side, target_xyz_or_obj3d=target_xyz_or_obj3d,
                          primitive=primitive, lift_m=lift_m, force_scale=force_scale, table_z=table_z,
                          enable_fk_trim=enable_fk_trim, enable_wrist_align=enable_wrist_align,
                          target_color=target_color, target_prompt=target_prompt, backend=backend,
                          max_retries=max_retries)

    def place_on(self, side, target_xyz, table_z=None, hover_m=.10, release_clearance_m=.05,
                 force_open=False, *, verify_release=False):
        """Place at a support surface XYZ, optionally checking release before retracting.

        Without a known object bottom, target_xyz specifies the release palm XYZ.
        """
        return self._call("place_on", side=side, target_xyz=target_xyz, table_z=table_z,
                          hover_m=hover_m, release_clearance_m=release_clearance_m, force_open=force_open,
                          verify_release=verify_release)

    def pull_along(self, side, axis_xyz, distance_m, duration_s=1.5):
        """Pull along a signed direction vector while preserving grasp orientation."""
        return self._call("pull_along", side=side, axis_xyz=axis_xyz, distance_m=distance_m, duration_s=duration_s)

    def push_along(self, side, axis_xyz, distance_m, duration_s=1.5):
        """Push along a signed direction vector while preserving palm orientation."""
        return self._call("push_along", side=side, axis_xyz=axis_xyz, distance_m=distance_m, duration_s=duration_s)

    def grasp(self, side, primitive="p1", force_scale=1.):
        """Start Revo2 force hold. Use verify_grasp after closure."""
        return self._call("grasp", "/hand/primitive", side=side, primitive=primitive,
                          progress=1., force_scale=force_scale, wait_s=.8)

    def release(self, side, force_open=True):
        """Manually open with P0, even while lifted unless force_open is false."""
        return self._call("release", "/hand/primitive", side=side, primitive="p0", progress=0.,
                          wait_s=.45, force_open=force_open)

    def verify_grasp(self, side, primitive=None, test_lift_m=0., hold_check_s=.35):
        """Check sustained contact in place, optionally with a test lift."""
        return self._call("verify_grasp", side=side, primitive=primitive, test_lift_m=test_lift_m,
                          hold_check_s=hold_check_s)

    def safe_recover(self, side, retract_z_m=.10, retract_x_m=-.06, go_home=False,
                     action_id=None, epoch=None, force_open=False):
        """Open, raise and retract. Pass the failed pick's action_id and epoch for automatic recovery."""
        return self._call("safe_recover", side=side, retract_z_m=retract_z_m,
                          retract_x_m=retract_x_m, go_home=go_home, action_id=action_id,
                          epoch=epoch, force_open=force_open)

    def abort(self):
        """Cancel active motion immediately and hold. This does not release fingers."""
        return self._call("abort")

    def soft_stop(self):
        """Stop motion and return full telemetry."""
        return self._call("soft_stop", "/stop")

    def turn(self, deg):
        """Turn in place by a relative angle in degrees, positive left."""
        return self._call("turn", deg=deg)

    def home_arms(self):
        """Return both arms to the default posture."""
        return self._call("home_arms")

    def reset_sim_objects(self):
        """Reset tabletop objects and drawer in MuJoCo simulation without moving G1."""
        return self._call("reset_sim_objects")

#!/usr/bin/env python3
"""Independent PICO 4 Ultra Controller -> BrainCo Revo2 Tactile 5-Finger Hand Bridge.

Runs as a decoupled process alongside SONIC (`pico_manager_thread_server.py` + `g1_deploy_onnx_ref`)
so hand I/O (MuJoCo ZMQ 5560 or G1 Orin HTTP 8765 -> dual RS-485) NEVER blocks the 50 Hz whole-body loop.

Default resting pose (no trigger / no grip pressed):
    All 5 fingers naturally FULL OPEN: [0, 0, 0, 0, 0, 0]

Channel order (6-DOF Stark [0..1000], 100% aligned between Sim & Real):
    [0] thumb_flex : 拇指屈伸 (Sim 0..1000, Real hardware-clamped <= 500)
    [1] thumb_aux  : 拇指外展/对掌 (0..1000)
    [2] index      : 食指屈伸 (0..1000)
    [3] middle     : 中指屈伸 (0..1000)
    [4] ring       : 无名指屈伸 (0..1000)
    [5] pinky      : 小指屈伸 (0..1000)

Controller mapping (left controller -> left hand, right controller -> right hand):
    - Real Mode Default (`--control-mode primitive`, Orin 50 Hz tactile closed-loop + hybrid force hold + slip reflex):
        * Idle (no input)     -> Natural full open [0, 0, 0, 0, 0, 0] (or C-claw [0, 860, 0, 0, 0, 0] with --idle-pose pregrasp)
        * Side Grip (0..1)    -> P1 `cylinder_power` (圆柱防推飞包络抓: 先四指卷入再拇指对掌保压+防滑)
        * Index Trigger (0..1)-> P2 `spherical_apple` (球形三点抓苹果: 轻扣开大C口, 深扣包络+高敏防滑)
        * Live HTTP Hot-Swap  -> `http://127.0.0.1:5562` supports switching ANY of P1..P6 (`cylinder_power`, `spherical_apple`,
                                 `precision_tripod`, `lateral_key`, `hook_carry`, `soft_adaptive`), toggling `use_force_hold`,
                                 triggering hardware tactile calibration (`POST /calibrate_touch`), or switching to pure-position
                                 fallback (`control_mode="position"`) WITHOUT restarting pico_manager or SONIC!
    - Pure-Position Fallback (`--control-mode position`, also default for `--mode sim`):
        * Time-staged kinematics (`StagedHandController`) sent directly via `POST /hand/command` (Real) or ZMQ 5560 (Sim).

Usage:
    # Simulation (with silver-grey G1 EDU U8 + BrainCo Revo2 MuJoCo model):
    #   python g1_edu_u8/scripts/pico_revo2_hand_bridge.py --mode sim
    #
    # Real robot (Orin 50 Hz tactile primitives + hybrid force hold, default Grip=P1, Trigger=P2):
    #   python g1_edu_u8/scripts/pico_revo2_hand_bridge.py --mode real --real-host 192.168.123.164
    #
    # Real robot pure-position fallback (no Orin current hold):
    #   python g1_edu_u8/scripts/pico_revo2_hand_bridge.py --mode real --control-mode position
    #
    # Hot-swap Trigger to P6 (soft_adaptive 纸杯/蛋) live while teleoperating:
    #   curl --noproxy '*' -X POST http://127.0.0.1:5562/config -H 'Content-Type: application/json' \
    #        -d '{"trigger_primitive":"p6"}'
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import signal
import socket
import sys
import threading
import time
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from g1_edu_u8.revo2_hand.unified_client import UnifiedHandClient  # noqa: E402

OPEN_POSE_1000 = np.zeros(6, dtype=np.float64)
PREGRASP_POSE_1000 = np.array([0.0, 860.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)

CANONICAL_PRIMITIVES = (
    "open",
    "cylinder_power",
    "spherical_apple",
    "precision_tripod",
    "lateral_key",
    "hook_carry",
    "soft_adaptive",
)

PRIMITIVE_ALIASES: Dict[str, str] = {
    "p0": "open",
    "open": "open",
    "flat_open": "open",
    "release": "open",
    "rest": "open",
    "p1": "cylinder_power",
    "cylinder_power": "cylinder_power",
    "cylinder": "cylinder_power",
    "bottle": "cylinder_power",
    "power": "cylinder_power",
    "fist": "cylinder_power",
    "p2": "spherical_apple",
    "spherical_apple": "spherical_apple",
    "spherical": "spherical_apple",
    "apple": "spherical_apple",
    "sphere": "spherical_apple",
    "ball": "spherical_apple",
    "tripod_sphere": "spherical_apple",
    "p3": "precision_tripod",
    "precision_tripod": "precision_tripod",
    "precision": "precision_tripod",
    "tripod": "precision_tripod",
    "pinch": "precision_tripod",
    "fine": "precision_tripod",
    "p4": "lateral_key",
    "lateral_key": "lateral_key",
    "lateral": "lateral_key",
    "key": "lateral_key",
    "card": "lateral_key",
    "thin": "lateral_key",
    "side_pinch": "lateral_key",
    "p5": "hook_carry",
    "hook_carry": "hook_carry",
    "hook": "hook_carry",
    "carry": "hook_carry",
    "bag": "hook_carry",
    "handle": "hook_carry",
    "p6": "soft_adaptive",
    "soft_adaptive": "soft_adaptive",
    "soft": "soft_adaptive",
    "adaptive": "soft_adaptive",
    "fragile": "soft_adaptive",
    "cup": "soft_adaptive",
    "egg": "soft_adaptive",
    "gentle": "soft_adaptive",
}


def resolve_primitive_name(name: str) -> str:
    key = str(name or "").strip().lower().replace("-", "_")
    if key in PRIMITIVE_ALIASES:
        return PRIMITIVE_ALIASES[key]
    raise ValueError(
        f"未知原语 '{name}'，可选: {', '.join(CANONICAL_PRIMITIVES)} 或别名 p1..p6"
    )


def select_hand_primitive(
    trigger: float,
    grip: float,
    deadzone: float,
    grip_primitive: str,
    trigger_primitive: str,
    prev_source: str = "idle",
) -> Tuple[str, float, str]:
    """Map one controller's analog (trigger, grip) into (primitive_name, progress, active_source).

    Applies gentle hysteresis when both buttons are touched simultaneously so brushing the other
    button mid-grasp never accidentally drops a held object.
    """
    t = _normalize_axis(trigger, deadzone)
    g = _normalize_axis(grip, deadzone)
    if t == 0.0 and g == 0.0:
        return "open", 0.0, "idle"
    if g > 0.0 and t == 0.0:
        return grip_primitive, g, "grip"
    if t > 0.0 and g == 0.0:
        return trigger_primitive, t, "trigger"
    # Both active: keep existing grasp source while still firmly held (>= 0.15)
    if prev_source == "grip" and g >= 0.15:
        return grip_primitive, g, "grip"
    if prev_source == "trigger" and t >= 0.15:
        return trigger_primitive, t, "trigger"
    if g >= t:
        return grip_primitive, g, "grip"
    return trigger_primitive, t, "trigger"


class BridgeRuntimeConfig:
    """Thread-safe live bridge configuration shared between the 25 Hz loop and local HTTP hot-swap API."""

    def __init__(
        self,
        backend_mode: str,
        control_mode: str,
        grip_primitive: str = "cylinder_power",
        trigger_primitive: str = "spherical_apple",
        use_force_hold: bool = True,
        idle_pose: str = "open",
        force_scale: float = 1.0,
        pinch_style: str = "tripod",
    ) -> None:
        self._lock = threading.Lock()
        self.backend_mode = backend_mode
        if control_mode == "auto":
            control_mode = "primitive" if backend_mode == "real" else "position"
        if backend_mode == "sim" and control_mode == "primitive":
            control_mode = "position"
        self._control_mode = control_mode
        self._grip_primitive = resolve_primitive_name(grip_primitive)
        self._trigger_primitive = resolve_primitive_name(trigger_primitive)
        self._use_force_hold = bool(use_force_hold)
        self._idle_pose = "pregrasp" if idle_pose == "pregrasp" else "open"
        self._force_scale = float(np.clip(force_scale, 0.3, 1.5))
        self._pinch_style = "twofinger" if pinch_style == "twofinger" else "tripod"
        self._version = 0
        self._last_telemetry: Dict[str, Any] = {}

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "backend_mode": self.backend_mode,
                "control_mode": self._control_mode,
                "grip_primitive": self._grip_primitive,
                "trigger_primitive": self._trigger_primitive,
                "use_force_hold": self._use_force_hold,
                "idle_pose": self._idle_pose,
                "force_scale": round(self._force_scale, 2),
                "pinch_style": self._pinch_style,
                "version": self._version,
            }

    def update(self, patch: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            if not isinstance(patch, dict):
                raise ValueError("JSON body must be an object")

            cm = patch.get("control_mode", patch.get("mode"))
            if cm is not None:
                cm_s = str(cm).strip().lower()
                if cm_s not in ("primitive", "position"):
                    raise ValueError(f"Invalid control_mode '{cm}', choose 'primitive' or 'position'")
                if self.backend_mode == "sim" and cm_s == "primitive":
                    raise ValueError("control_mode='primitive' requires --mode real (Orin 50 Hz engine)")
                self._control_mode = cm_s

            gp = patch.get("grip_primitive", patch.get("grip"))
            if gp is not None:
                self._grip_primitive = resolve_primitive_name(str(gp))

            tp = patch.get("trigger_primitive", patch.get("trigger"))
            if tp is not None:
                self._trigger_primitive = resolve_primitive_name(str(tp))

            fh = patch.get("use_force_hold", patch.get("force_hold"))
            if fh is not None:
                self._use_force_hold = bool(fh)

            ip = patch.get("idle_pose")
            if ip is not None:
                ip_s = str(ip).strip().lower()
                if ip_s not in ("open", "pregrasp"):
                    raise ValueError(f"Invalid idle_pose '{ip}', choose 'open' or 'pregrasp'")
                self._idle_pose = ip_s

            fs = patch.get("force_scale")
            if fs is not None:
                self._force_scale = float(np.clip(float(fs), 0.3, 1.5))

            ps = patch.get("pinch_style")
            if ps is not None:
                ps_s = str(ps).strip().lower()
                if ps_s not in ("tripod", "twofinger"):
                    raise ValueError(f"Invalid pinch_style '{ps}', choose 'tripod' or 'twofinger'")
                self._pinch_style = ps_s

            self._version += 1
            snap = {
                "backend_mode": self.backend_mode,
                "control_mode": self._control_mode,
                "grip_primitive": self._grip_primitive,
                "trigger_primitive": self._trigger_primitive,
                "use_force_hold": self._use_force_hold,
                "idle_pose": self._idle_pose,
                "force_scale": round(self._force_scale, 2),
                "pinch_style": self._pinch_style,
                "version": self._version,
            }
        print(
            f"[Revo2Bridge][HotSwap] ✅ 已热更新配置: mode={snap['control_mode']} | "
            f"Grip={snap['grip_primitive']} | Trigger={snap['trigger_primitive']} | "
            f"force_hold={snap['use_force_hold']} | idle={snap['idle_pose']} | scale={snap['force_scale']}",
            flush=True,
        )
        return snap

    def set_telemetry(self, data: Dict[str, Any]) -> None:
        with self._lock:
            self._last_telemetry = dict(data)

    def full_status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "ok": True,
                "config": {
                    "backend_mode": self.backend_mode,
                    "control_mode": self._control_mode,
                    "grip_primitive": self._grip_primitive,
                    "trigger_primitive": self._trigger_primitive,
                    "use_force_hold": self._use_force_hold,
                    "idle_pose": self._idle_pose,
                    "force_scale": round(self._force_scale, 2),
                    "pinch_style": self._pinch_style,
                    "version": self._version,
                },
                "available_primitives": list(CANONICAL_PRIMITIVES),
                "telemetry": dict(self._last_telemetry),
            }


class BridgeControlServer:
    """Lightweight non-blocking localhost HTTP server for live primitive hot-swap & tactile calibration."""

    def __init__(
        self,
        config: BridgeRuntimeConfig,
        host: str = "127.0.0.1",
        port: int = 5562,
        calibrate_cb: Optional[Callable[[str, bool], Dict[str, Any]]] = None,
    ) -> None:
        self.config = config
        self.calibrate_cb = calibrate_cb

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *a: Any) -> None:
                pass

            def _reply(self, obj: Dict[str, Any], code: int = 200) -> None:
                raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                path = self.path.split("?", 1)[0]
                if path in ("/", "/status", "/config"):
                    self._reply(config.full_status())
                else:
                    self._reply({"ok": False, "error": "Not found. Use GET /status, POST /config, POST /calibrate_touch"}, 404)

            def do_POST(self) -> None:
                path = self.path.split("?", 1)[0]
                length = int(self.headers.get("Content-Length", "0"))
                try:
                    body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
                    if path == "/config":
                        snap = config.update(body)
                        self._reply({"ok": True, "config": snap})
                    elif path == "/calibrate_touch":
                        if calibrate_cb is None:
                            self._reply({"ok": False, "error": "Tactile calibration requires real backend (--mode real)"}, 400)
                            return
                        res = calibrate_cb(
                            str(body.get("side", "both")),
                            bool(body.get("open_first", True)),
                        )
                        self._reply(res)
                    else:
                        self._reply({"ok": False, "error": "Not found"}, 404)
                except ValueError as exc:
                    self._reply({"ok": False, "error": str(exc)}, 400)
                except Exception as exc:
                    self._reply({"ok": False, "error": str(exc)}, 500)

        ThreadingHTTPServer.allow_reuse_address = True
        self._server = ThreadingHTTPServer((host, int(port)), _Handler)
        self.host = host
        self.port = int(self._server.server_address[1])
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        try:
            self._server.shutdown()
            self._server.server_close()
        except Exception:
            pass


def _normalize_axis(val: float, deadzone: float) -> float:
    """Map raw [0, 1] analog trigger/grip with deadzone into [0, 1]."""
    v = float(np.clip(val, 0.0, 1.0))
    if v <= deadzone:
        return 0.0
    return (v - deadzone) / max(1.0 - deadzone, 1e-6)


class StagedHandController:
    """Time-staged per-hand Revo2 kinematics controller (anti-push bottle grasp + spherical apple grasp).

    Solves two classic real-hand teleop failure modes:
      1. Instant Grip snap (`0 -> 1` in <80ms) moving thumb & 4 fingers simultaneously and kicking
         bottles away: enforced via strict temporal phasing (4 fingers enclose FIRST for 0.28s while
         thumb stays clear, THEN thumb_aux opposes, THEN thumb_flex clamps).
      2. Weak 2-finger pinch (`[460, 680, 600, 0, 0, 0]`) dropping smooth round apples: Trigger now
         defaults to `tripod` spherical cage (light press pre-shapes wide C-aperture `thumb_aux=880`,
         deeper press wraps index+middle+ring+pinky deeply `[860,860,780,700]` followed 0.16s later
         by opposed `thumb_flex=490`).
    """

    def __init__(
        self,
        mode: str = "real",
        deadzone: float = 0.05,
        idle_pose: str = "open",
        pinch_style: str = "tripod",
        grip_four_delay_s: float = 0.28,
        grip_thumb_flex_delay_s: float = 0.46,
        tripod_thumb_delay_s: float = 0.16,
    ):
        self.mode = mode
        self.deadzone = float(deadzone)
        self.idle_pose = idle_pose
        self.pinch_style = pinch_style
        self.grip_four_delay_s = float(grip_four_delay_s)
        self.grip_thumb_flex_delay_s = float(grip_thumb_flex_delay_s)
        self.tripod_thumb_delay_s = float(tripod_thumb_delay_s)

        self._grip_start_t: Optional[float] = None
        self._trig_close_start_t: Optional[float] = None
        self._release_start_t: Optional[float] = None
        self._last_active_target: np.ndarray = self._base_idle().copy()

    def _base_idle(self) -> np.ndarray:
        return PREGRASP_POSE_1000.copy() if self.idle_pose == "pregrasp" else OPEN_POSE_1000.copy()

    def update(self, trigger: float, grip: float, now_s: Optional[float] = None) -> np.ndarray:
        """Compute time-staged 6-DOF target [0..1000] for one hand at monotonic timestamp `now_s`."""
        now = time.monotonic() if now_s is None else float(now_s)
        t = _normalize_axis(trigger, self.deadzone)
        g = _normalize_axis(grip, self.deadzone)
        idle = self._base_idle()

        thumb_max = 490.0 if self.mode == "real" else 500.0

        # ---- Released: smooth reverse-order opening (thumb flex clears first, then fingers & aux) ----
        if t == 0.0 and g == 0.0:
            self._grip_start_t = None
            self._trig_close_start_t = None
            if self._last_active_target[0] > 80.0 and np.max(self._last_active_target[2:]) > 200.0:
                if self._release_start_t is None:
                    self._release_start_t = now
                rel_dt = now - self._release_start_t
                if rel_dt < 0.12:
                    # Brief 120ms reverse-stage: open thumb_flex first so it never snags curled fingers
                    out = self._last_active_target.copy()
                    out[0] = 0.0
                    return out
            self._release_start_t = None
            self._last_active_target = idle.copy()
            return idle

        self._release_start_t = None

        # ---- 1. Index Trigger: Spherical Tripod / Apple Grasp (or 2-finger pinch) ----
        trig_target = idle.copy()
        if t > 0.0:
            # First 25% of trigger travel (t in (0, 0.25]): pure wide-open C-aperture pre-shape!
            # Operator can lightly rest index finger on trigger to open the C-claw around an apple/bottle.
            pre_s = min(1.0, t / 0.22)
            trig_target[1] = max(idle[1], 880.0 * pre_s)  # Deep true opposition facing index + middle
            trig_target[0] = 0.0

            close_u = max(0.0, (t - 0.22) / 0.78)
            if close_u > 0.0:
                if self._trig_close_start_t is None:
                    self._trig_close_start_t = now
                el = now - self._trig_close_start_t
                # Fingers wrap first; thumb_flex lags gently by 0.16s so apple is cradled, never pushed!
                thumb_gate = float(np.clip((el - self.tripod_thumb_delay_s) / 0.16, 0.0, 1.0))

                if self.pinch_style == "twofinger":
                    trig_target[2] = 740.0 * close_u
                    trig_target[0] = thumb_max * close_u * thumb_gate
                else:
                    # `tripod` (default): 3-point spherical cage + lower cradle for apples / cups / small objects
                    trig_target[2] = 860.0 * close_u          # index
                    trig_target[3] = 860.0 * close_u          # middle (forms stable 3-point tripod!)
                    trig_target[4] = 780.0 * close_u          # ring (lower support cradle)
                    trig_target[5] = 700.0 * close_u          # pinky
                    trig_target[0] = thumb_max * close_u * thumb_gate
            else:
                self._trig_close_start_t = None
        else:
            self._trig_close_start_t = None

        # ---- 2. Side Grip: Anti-Push Time-Staged 5-Finger Power Grasp (bottles / cylinders) ----
        grip_target = idle.copy()
        if g > 0.0:
            if self._grip_start_t is None:
                self._grip_start_t = now
            el = now - self._grip_start_t

            # Light grip (g <= 0.25) while in pregrasp or starting: gentle finger readiness without thumb slap
            if self.idle_pose == "pregrasp":
                # Thumb is ALREADY pre-opposed at 860 (zero sideways sweep!):
                # Phase 1 (0..0.22s): 4 fingers wrap bottle into palm first; thumb_flex stays 0!
                # Phase 2 (0.22s+): thumb_flex smoothly clamps bottle from front!
                four = 920.0 * min(1.0, g / 0.80)
                grip_target[2:6] = four
                grip_target[1] = 860.0
                flex_gate = float(np.clip((el - 0.22) / 0.18, 0.0, 1.0))
                grip_target[0] = thumb_max * min(1.0, g / 0.85) * flex_gate
            else:
                # From flat natural open [0,0,0,0,0,0]:
                # Phase 1 (0..0.28s): ONLY 4 fingers curl inward (0 -> 920) to hook/cup the bottle FIRST!
                #                     Thumb stays completely clear (aux=0, flex=0) -> NEVER pushes bottle!
                # Phase 2 (0.28..0.46s): thumb_aux swings cleanly to opposed front position (0 -> 860), flex still 0.
                # Phase 3 (0.46s+): thumb_flex closes firmly (0 -> 490) to lock the bottle against 4 fingers!
                four = 920.0 * min(1.0, g / 0.75)
                grip_target[2:6] = four

                aux_gate = float(np.clip((el - self.grip_four_delay_s) / max(0.08, self.grip_thumb_flex_delay_s - self.grip_four_delay_s), 0.0, 1.0))
                flex_gate = float(np.clip((el - self.grip_thumb_flex_delay_s) / 0.18, 0.0, 1.0))
                # Also require grip > 0.35 before engaging thumb so half-pressing Grip curls ONLY the 4 fingers!
                thumb_g = max(0.0, (g - 0.30) / 0.70)
                grip_target[1] = 860.0 * min(1.0, thumb_g * 1.35) * aux_gate
                grip_target[0] = thumb_max * thumb_g * flex_gate
        else:
            self._grip_start_t = None

        target = np.maximum(trig_target, grip_target)
        target = np.clip(target, 0.0, 1000.0)
        if self.mode == "real":
            target[0] = min(target[0], 500.0)
        self._last_active_target = target.copy()
        return target


def map_trigger_grip_to_revo2_1000(
    trigger: float,
    grip: float,
    mode: str = "sim",
    deadzone: float = 0.05,
) -> np.ndarray:
    """Stateless compatibility helper (steady-state target when held > 0.7s)."""
    ctrl = StagedHandController(mode=mode, deadzone=deadzone)
    ctrl.update(trigger, grip, now_s=0.0)
    return ctrl.update(trigger, grip, now_s=1.0)


class TactileGuard:
    """Optional fingertip tactile limiter: stops closing further once force >= threshold,
    while always allowing the operator to open the fingers freely."""

    # Map 5 tactile sensors (thumb, index, middle, ring, pinky) -> 6 motor channels
    SENSOR_TO_CH = {0: 0, 1: 2, 2: 3, 3: 4, 4: 5}

    def __init__(self, threshold: float):
        self.threshold = float(threshold)
        self.locked_cap = {"left": np.full(6, 1000.0), "right": np.full(6, 1000.0)}
        self.baseline = {"left": None, "right": None}

    def apply(
        self,
        side: str,
        desired_1000: np.ndarray,
        measured_1000: Optional[np.ndarray],
        touch_forces: Optional[list],
    ) -> np.ndarray:
        out = desired_1000.copy()
        cap = self.locked_cap[side]
        if touch_forces is not None and measured_1000 is not None and len(touch_forces) >= 5:
            tf_arr = np.asarray(touch_forces[:5], dtype=np.float64)
            # Auto-zero resting baseline drift (e.g. left index sensor idling at ~86 raw)
            if self.baseline[side] is None and float(np.max(measured_1000[2:])) < 60.0:
                self.baseline[side] = tf_arr.copy()
            base = self.baseline[side] if self.baseline[side] is not None else np.zeros(5)
            for s_idx, ch in self.SENSOR_TO_CH.items():
                force = max(0.0, float(tf_arr[s_idx] - base[s_idx]))
                if force >= self.threshold:
                    # Latch cap at current measured position (+ firm hold overdrive so object doesn't slip!)
                    cap[ch] = min(cap[ch], float(measured_1000[ch]) + 55.0)
                elif desired_1000[ch] < cap[ch] - 35.0:
                    # Operator is intentionally opening -> release latch
                    cap[ch] = 1000.0
        return np.minimum(out, cap)


def _read_pico_inputs_xrt(xrt) -> Tuple[float, float, float, float, bool, str]:
    """Read directly from xrobotoolkit_sdk (standalone mode ONLY; do not use alongside pico_manager)."""
    lt = float(xrt.get_left_trigger())
    lg = float(xrt.get_left_grip())
    rt = float(xrt.get_right_trigger())
    rg = float(xrt.get_right_grip())
    a = bool(xrt.get_A_button())
    b = bool(xrt.get_B_button())
    x = bool(xrt.get_X_button())
    y = bool(xrt.get_Y_button())
    # Ignore accidental twitching while user is pressing SONIC whole-body mode combos
    combo_active = (a and x) or (b and y) or (a and b and x and y)
    return lt, lg, rt, rg, combo_active, "XRT"


class UdpPicoReceiver:
    """Non-blocking localhost UDP receiver for PICO inputs relayed by pico_manager_thread_server.py.

    Avoids calling a second `xrt.init()` because XRoboToolkit RoboticsServiceProcess only allows
    one active gRPC client PID at a time (a second client silently kicks out the first).
    """

    def __init__(self, host: str = "127.0.0.1", port: int = 5561, stale_timeout: float = 1.5):
        self.host = host
        self.port = int(port)
        self.stale_timeout = float(stale_timeout)
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((self.host, self.port))
        self._sock.setblocking(False)
        self._last_rx_mono: float = 0.0
        self._last_state: Tuple[float, float, float, float, bool, str] = (0.0, 0.0, 0.0, 0.0, False, "WAITING")
        self._ever_received: bool = False

    def poll(self) -> Tuple[float, float, float, float, bool, str]:
        """Drain queued UDP datagrams and return the latest (lt, lg, rt, rg, combo_active, mode_label)."""
        latest_raw: Optional[bytes] = None
        while True:
            try:
                data, _ = self._sock.recvfrom(4096)
                latest_raw = data
            except BlockingIOError:
                break
            except Exception:
                break

        now = time.monotonic()
        if latest_raw is not None:
            try:
                msg = json.loads(latest_raw.decode("utf-8"))
                lt = float(msg.get("lt", 0.0))
                lg = float(msg.get("lg", 0.0))
                rt = float(msg.get("rt", 0.0))
                rg = float(msg.get("rg", 0.0))
                a = bool(msg.get("a", False))
                b = bool(msg.get("b", False))
                x = bool(msg.get("x", False))
                y = bool(msg.get("y", False))
                mode = str(msg.get("mode", "UDP")) or "UDP"
                combo_active = (a and x) or (b and y) or (a and b and x and y)
                self._last_state = (lt, lg, rt, rg, combo_active, mode)
                self._last_rx_mono = now
                if not self._ever_received:
                    self._ever_received = True
                    print(
                        f"[Revo2Bridge] ✅ 已收到 pico_manager 手柄数据流 (UDP {self.host}:{self.port}, mode={mode})",
                        flush=True,
                    )
            except Exception:
                pass

        if self._last_rx_mono == 0.0 or (now - self._last_rx_mono) > self.stale_timeout:
            return 0.0, 0.0, 0.0, 0.0, False, "WAIT_PICO_MGR"
        return self._last_state

    def close(self) -> None:
        try:
            self._sock.close()
        except Exception:
            pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="PICO 4 Ultra Controller -> BrainCo Revo2 5-Finger Hand Bridge (Sim & Real)"
    )
    parser.add_argument(
        "--mode",
        choices=["sim", "real"],
        default="sim",
        help="Target backend: 'sim' (MuJoCo ZMQ 5560, edu_u8_revo2) or 'real' (G1 Orin HTTP 8765)",
    )
    parser.add_argument(
        "--input",
        choices=["udp", "xrt"],
        default="udp",
        help=(
            "Controller input source: 'udp' (default, receives non-blocking relay from "
            "pico_manager_thread_server.py on 127.0.0.1:5561 with zero RoboticsService conflict) "
            "or 'xrt' (direct xrobotoolkit_sdk ONLY when pico_manager is NOT running)"
        ),
    )
    parser.add_argument("--udp-host", type=str, default="127.0.0.1", help="Local UDP listen host (default: 127.0.0.1)")
    parser.add_argument("--udp-port", type=int, default=5561, help="Local UDP listen port (default: 5561)")
    parser.add_argument("--sim-host", type=str, default="127.0.0.1", help="MuJoCo ZMQ host (default: 127.0.0.1)")
    parser.add_argument("--sim-port", type=int, default=5560, help="MuJoCo ZMQ port (default: 5560)")
    parser.add_argument(
        "--real-host", type=str, default="192.168.123.164", help="G1 Orin onboard server IP (default: 192.168.123.164)"
    )
    parser.add_argument("--real-port", type=int, default=8765, help="G1 Orin onboard server port (default: 8765)")
    parser.add_argument("--rate", type=float, default=25.0, help="Bridge update rate in Hz (default: 25)")
    parser.add_argument(
        "--speed", type=int, default=450, help="Real Revo2 motor speed [50..1000] (default: 450, smooth & zero-bounce)"
    )
    parser.add_argument(
        "--control-mode",
        choices=["auto", "primitive", "position"],
        default="auto",
        help=(
            "Hand control mode: 'auto' (default: 'primitive' on real Orin 50Hz tactile engine, 'position' on sim), "
            "'primitive' (Orin P1-P6 staged + hybrid force-hold + slip reflex), or "
            "'position' (pure-position fallback via POST /hand/command)"
        ),
    )
    parser.add_argument(
        "--grip-primitive",
        type=str,
        default="cylinder_power",
        help="Side Grip primitive in primitive mode (default: cylinder_power / P1; accepts p1..p6 or canonical names)",
    )
    parser.add_argument(
        "--trigger-primitive",
        type=str,
        default="spherical_apple",
        help="Index Trigger primitive in primitive mode (default: spherical_apple / P2; accepts p1..p6 or canonical names)",
    )
    parser.add_argument(
        "--no-force-hold",
        action="store_true",
        help="In primitive mode, disable current-based FORCE_HOLD (keep Orin 50Hz staged position kinematics only)",
    )
    parser.add_argument(
        "--force-scale",
        type=float,
        default=1.0,
        help="Holding current scale multiplier [0.3..1.5] in primitive FORCE_HOLD mode (default: 1.0)",
    )
    parser.add_argument(
        "--auto-calibrate-touch",
        action="store_true",
        help="Run Orin hardware tactile zero-drift calibration once at startup (ensure hands are empty & open!)",
    )
    parser.add_argument(
        "--control-host",
        type=str,
        default="127.0.0.1",
        help="Local HTTP hot-swap control API host (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--control-port",
        type=int,
        default=5562,
        help="Local HTTP hot-swap control API port (default: 5562; set 0 to disable)",
    )
    parser.add_argument(
        "--idle-pose",
        choices=["open", "pregrasp"],
        default="open",
        help="Resting pose when buttons released: 'open' ([0,0,0,0,0,0] default) or 'pregrasp' (wide C-claw [0,860,0,0,0,0])",
    )
    parser.add_argument(
        "--pinch-style",
        choices=["tripod", "twofinger"],
        default="tripod",
        help="Trigger grasp style in pure-position fallback mode: 'tripod' (default) or 'twofinger'",
    )
    parser.add_argument(
        "--alpha", type=float, default=0.45, help="Exponential smoothing factor (0..1], higher=faster (default: 0.45)"
    )
    parser.add_argument(
        "--deadzone", type=float, default=0.05, help="Analog trigger/grip deadzone below which hand stays full open"
    )
    parser.add_argument(
        "--deadband", type=int, default=12, help="Minimum change (0..1000) required before sending a new command"
    )
    parser.add_argument(
        "--tactile-guard",
        action="store_true",
        help="Enable fingertip tactile force limiting while closing",
    )
    parser.add_argument(
        "--tactile-thresh",
        type=float,
        default=None,
        help="Tactile guard force threshold (default: 0.25 N for sim, 40 raw for real)",
    )
    parser.add_argument(
        "--status-interval", type=float, default=1.0, help="Terminal status print period in seconds (0=quiet)"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Read PICO triggers/grips and print mapped Revo2 commands without sending"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    xrt = None
    udp_rx: Optional[UdpPicoReceiver] = None
    if args.input == "xrt":
        try:
            import xrobotoolkit_sdk as xrt  # type: ignore[no-redef]
        except ImportError as exc:
            print("[ERROR] 无法导入 xrobotoolkit_sdk，请先激活 sonic 环境: conda activate sonic", file=sys.stderr)
            raise SystemExit(1) from exc

    running = True

    def _on_signal(signum, _frame):
        nonlocal running
        print(f"\n[Revo2Bridge] 收到信号 ({signum})，正在平滑恢复五指自然全张开并退出...", flush=True)
        running = False

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    runtime_cfg = BridgeRuntimeConfig(
        backend_mode=args.mode,
        control_mode=args.control_mode,
        grip_primitive=args.grip_primitive,
        trigger_primitive=args.trigger_primitive,
        use_force_hold=not bool(args.no_force_hold),
        idle_pose=args.idle_pose,
        force_scale=args.force_scale,
        pinch_style=args.pinch_style,
    )
    cfg_init = runtime_cfg.snapshot()

    print("=" * 72, flush=True)
    print(
        f"  PICO 4 Ultra -> BrainCo Revo2 五指灵巧手独立桥接 "
        f"(backend={args.mode}, control={cfg_init['control_mode']}, input={args.input})",
        flush=True,
    )
    if args.input == "udp":
        print(
            f"  手柄来源 : UDP 中继 {args.udp_host}:{args.udp_port} (来自 pico_manager_thread_server.py，零 SDK 抢占冲突)",
            flush=True,
        )
    else:
        print("  手柄来源 : 直连 XRoboToolkit SDK (注意：仅限未运行 pico_manager 时的单手独立测试！)", flush=True)
    if args.mode == "sim":
        print(f"  目标端点 : MuJoCo ZMQ tcp://{args.sim_host}:{args.sim_port} (需 --wbc-version edu_u8_revo2)", flush=True)
    elif cfg_init["control_mode"] == "primitive":
        print(
            f"  目标端点 : G1 Orin 50Hz 触觉原语闭环 http://{args.real_host}:{args.real_port}/hand/primitive "
            f"(force_hold={cfg_init['use_force_hold']}, scale={cfg_init['force_scale']})",
            flush=True,
        )
    else:
        print(f"  目标端点 : G1 Orin 纯位置兜底 http://{args.real_host}:{args.real_port}/hand/command", flush=True)
    print(f"  默认姿态 : {'自然全张开 [0,0,0,0,0,0]' if cfg_init['idle_pose'] == 'open' else '大C型预抓虎口 [0,860,0,0,0,0]'}")
    if cfg_init["control_mode"] == "primitive":
        print(
            f"  原语映射 : 侧握把 Grip -> {cfg_init['grip_primitive']} | 食指扳机 Trigger -> {cfg_init['trigger_primitive']} "
            f"(支持 P1..P6 实时热切换)",
            flush=True,
        )
    else:
        print(
            f"  按键映射 : 食指扳机 Trigger -> {'三指球形抓(轻扣开C口/深扣抓苹果)' if cfg_init['pinch_style'] == 'tripod' else '双指精准对捏'} | "
            f"侧握把 Grip -> 时间分阶段防推飞握拳(先四指0.28s后拇指)",
            flush=True,
        )
    if args.control_port > 0:
        print(
            f"  热切换口 : http://{args.control_host}:{args.control_port} "
            f"(GET /status | POST /config | POST /calibrate_touch)",
            flush=True,
        )
    print(
        f"  运行参数 : rate={args.rate:.0f} Hz, alpha={args.alpha:.2f}, deadzone={args.deadzone:.2f}, "
        f"deadband={args.deadband}, speed={args.speed}, tactile_guard={args.tactile_guard}",
        flush=True,
    )
    print("=" * 72, flush=True)

    if args.input == "udp":
        udp_rx = UdpPicoReceiver(host=args.udp_host, port=args.udp_port)
        print(
            f"[Revo2Bridge] 正在监听 UDP {args.udp_host}:{args.udp_port}，等待 pico_manager_thread_server.py 数据流...",
            flush=True,
        )
    else:
        assert xrt is not None
        xrt.init()
        print("[Revo2Bridge] 已直连本地 XRoboToolkit PC Service，等待手柄输入...", flush=True)

    client: Optional[UnifiedHandClient] = None
    if not args.dry_run:
        client = UnifiedHandClient(
            mode=args.mode,
            sim_host=args.sim_host,
            sim_port=args.sim_port,
            real_host=args.real_host,
            real_port=args.real_port,
        )

    def _calibrate_cb(side: str, open_first: bool) -> Dict[str, Any]:
        if client is None or args.mode != "real":
            raise ValueError("Hardware tactile calibration requires --mode real (without --dry-run)")
        return client.calibrate_touch(side=side, open_first=open_first)

    ctrl_srv: Optional[BridgeControlServer] = None
    if args.control_port > 0:
        try:
            ctrl_srv = BridgeControlServer(
                config=runtime_cfg,
                host=args.control_host,
                port=args.control_port,
                calibrate_cb=_calibrate_cb if (client is not None and args.mode == "real") else None,
            )
        except OSError as exc:
            print(f"[Revo2Bridge] ⚠️ 无法绑定热切换端口 {args.control_host}:{args.control_port}: {exc} (继续运行)", flush=True)

    pending_auto_calibrate = bool(args.auto_calibrate_touch and client is not None and args.mode == "real")
    if pending_auto_calibrate:
        try:
            print("[Revo2Bridge] 正在执行启动触觉零漂校准 (请确认双手空载自然张开)...", flush=True)
            cal_res = client.calibrate_touch(side="both", open_first=True)
            pending_auto_calibrate = False
            print(
                f"[Revo2Bridge] ✅ 启动触觉校准完成: L {cal_res['before']['left_touch_raw']} -> {cal_res['after']['left_touch_raw']}, "
                f"R {cal_res['before']['right_touch_raw']} -> {cal_res['after']['right_touch_raw']}",
                flush=True,
            )
        except Exception as exc:
            print(f"[Revo2Bridge] ⏳ Orin 尚未就绪 ({exc})，将在连接成功后自动补做触觉校准...", flush=True)

    tactile_guard: Optional[TactileGuard] = None
    if args.tactile_guard:
        thresh = args.tactile_thresh if args.tactile_thresh is not None else (0.25 if args.mode == "sim" else 40.0)
        tactile_guard = TactileGuard(threshold=thresh)
        print(f"[Revo2Bridge] 触觉限力保护已开启 (纯位置兜底模式生效, threshold={thresh})", flush=True)

    ctrl_l = StagedHandController(
        mode=args.mode, deadzone=args.deadzone, idle_pose=cfg_init["idle_pose"], pinch_style=cfg_init["pinch_style"]
    )
    ctrl_r = StagedHandController(
        mode=args.mode, deadzone=args.deadzone, idle_pose=cfg_init["idle_pose"], pinch_style=cfg_init["pinch_style"]
    )
    idle_vec = PREGRASP_POSE_1000.copy() if cfg_init["idle_pose"] == "pregrasp" else OPEN_POSE_1000.copy()
    smooth_l = idle_vec.copy()
    smooth_r = idle_vec.copy()
    last_sent_l: Optional[np.ndarray] = None
    last_sent_r: Optional[np.ndarray] = None
    last_prim_l: Optional[Tuple[str, float]] = None
    last_prim_r: Optional[Tuple[str, float]] = None
    prev_src_l = "idle"
    prev_src_r = "idle"
    last_cfg_version = cfg_init["version"]
    last_control_mode = cfg_init["control_mode"]
    last_state: Optional[dict] = None
    connected_ok = False
    last_err_ts = 0.0
    last_send_ts = 0.0
    last_poll_ts = 0.0
    last_print_ts = 0.0
    dt = 1.0 / max(args.rate, 1.0)
    alpha = float(np.clip(args.alpha, 0.05, 1.0))

    try:
        while running:
            t_loop = time.perf_counter()
            cfg = runtime_cfg.snapshot()
            cfg_changed = cfg["version"] != last_cfg_version
            if cfg_changed:
                last_cfg_version = cfg["version"]
                ctrl_l.idle_pose = cfg["idle_pose"]
                ctrl_r.idle_pose = cfg["idle_pose"]
                ctrl_l.pinch_style = cfg["pinch_style"]
                ctrl_r.pinch_style = cfg["pinch_style"]
                idle_vec = PREGRASP_POSE_1000.copy() if cfg["idle_pose"] == "pregrasp" else OPEN_POSE_1000.copy()
                if cfg["control_mode"] != last_control_mode:
                    last_control_mode = cfg["control_mode"]
                    last_sent_l = None
                    last_sent_r = None
                    last_prim_l = None
                    last_prim_r = None
                else:
                    # Force flush updated primitive / force_hold / idle_pose on next tick
                    last_prim_l = None
                    last_prim_r = None

            if udp_rx is not None:
                lt, lg, rt, rg, combo_active, src_mode = udp_rx.poll()
            else:
                lt, lg, rt, rg, combo_active, src_mode = _read_pico_inputs_xrt(xrt)

            now_s = time.time()

            if cfg["control_mode"] == "primitive":
                # ---- Orin 50 Hz Staged Tactile Primitive + Hybrid Force-Hold Mode ----
                if not combo_active:
                    pl_name, pl_prog, prev_src_l = select_hand_primitive(
                        lt, lg, args.deadzone, cfg["grip_primitive"], cfg["trigger_primitive"], prev_src_l
                    )
                    pr_name, pr_prog, prev_src_r = select_hand_primitive(
                        rt, rg, args.deadzone, cfg["grip_primitive"], cfg["trigger_primitive"], prev_src_r
                    )
                else:
                    pl_name, pl_prog = last_prim_l if last_prim_l is not None else ("open", 0.0)
                    pr_name, pr_prog = last_prim_r if last_prim_r is not None else ("open", 0.0)

                def _prim_changed(prev: Optional[Tuple[str, float]], name: str, prog: float) -> bool:
                    if prev is None:
                        return True
                    if prev[0] != name:
                        return True
                    if (prog == 0.0) != (prev[1] == 0.0) or (prog >= 0.98) != (prev[1] >= 0.98):
                        return True
                    return abs(prog - prev[1]) >= 0.03

                need_send = (
                    _prim_changed(last_prim_l, pl_name, pl_prog)
                    or _prim_changed(last_prim_r, pr_name, pr_prog)
                )
                active_hold = (pl_prog > 0.02) or (pr_prog > 0.02)
                need_poll = (not need_send) and (now_s - last_poll_ts >= (0.25 if active_hold else 1.0))

                if client is not None and need_send:
                    try:
                        last_state = client.set_primitives_batch(
                            left={"primitive": pl_name, "progress": round(pl_prog, 3)},
                            right={"primitive": pr_name, "progress": round(pr_prog, 3)},
                            use_force_hold=cfg["use_force_hold"],
                            idle_pose=cfg["idle_pose"],
                            force_scale=cfg["force_scale"],
                        )
                        last_prim_l = (pl_name, pl_prog)
                        last_prim_r = (pr_name, pr_prog)
                        last_send_ts = now_s
                        last_poll_ts = now_s
                        if not connected_ok:
                            connected_ok = True
                            print(
                                f"[Revo2Bridge] ✅ 已连接 Orin 50Hz 触觉原语引擎 "
                                f"(Grip={cfg['grip_primitive']}, Trigger={cfg['trigger_primitive']}, force_hold={cfg['use_force_hold']})！",
                                flush=True,
                            )
                            if pending_auto_calibrate and pl_prog == 0.0 and pr_prog == 0.0:
                                pending_auto_calibrate = False
                                try:
                                    cal_res = client.calibrate_touch(side="both", open_first=True)
                                    print(
                                        f"[Revo2Bridge] ✅ 延迟触觉校准完成: L {cal_res['before']['left_touch_raw']} -> {cal_res['after']['left_touch_raw']}, "
                                        f"R {cal_res['before']['right_touch_raw']} -> {cal_res['after']['right_touch_raw']}",
                                        flush=True,
                                    )
                                except Exception as cal_exc:
                                    print(f"[Revo2Bridge] ⚠️ 延迟触觉校准失败: {cal_exc}", flush=True)
                    except Exception as exc:
                        now_err = time.time()
                        if now_err - last_err_ts >= 2.0:
                            last_err_ts = now_err
                            connected_ok = False
                            print(f"[Revo2Bridge] 等待 Orin 原语服务就绪 ({args.real_host}:{args.real_port}): {exc}", flush=True)
                        time.sleep(0.5)
                        continue
                elif client is not None and need_poll and connected_ok:
                    try:
                        last_state = client.get_state()
                        last_poll_ts = now_s
                    except Exception:
                        pass

                pstat = (last_state or {}).get("primitive_status", {})
                runtime_cfg.set_telemetry(
                    {
                        "src_mode": src_mode,
                        "pico": {"lt": round(lt, 2), "lg": round(lg, 2), "rt": round(rt, 2), "rg": round(rg, 2)},
                        "left_cmd": {"primitive": pl_name, "progress": round(pl_prog, 3)},
                        "right_cmd": {"primitive": pr_name, "progress": round(pr_prog, 3)},
                        "primitive_status": pstat,
                        "left_touch_net": (last_state or {}).get("left_touch_net", []),
                        "right_touch_net": (last_state or {}).get("right_touch_net", []),
                        "left_currents": (last_state or {}).get("left_currents", []),
                        "right_currents": (last_state or {}).get("right_currents", []),
                    }
                )

                now_p = time.time()
                if args.status_interval > 0 and (now_p - last_print_ts >= args.status_interval):
                    last_print_ts = now_p

                    def _fmt_side(side_key: str, cmd_name: str, cmd_prog: float) -> str:
                        sd = pstat.get(side_key, {}) if isinstance(pstat, dict) else {}
                        stg = sd.get("stage", "DRY" if args.dry_run else "WAIT")
                        net = sd.get("net_normal", [])
                        fmax = max(net) if net else 0.0
                        cur_cmd = sd.get("cmd_currents", [])
                        imax = max(cur_cmd) if cur_cmd else 0
                        slips = sd.get("slip_events", 0)
                        stiff = sd.get("stiffness_class", "unknown")
                        extra = f",stiff={stiff}" if stiff and stiff != "unknown" else ""
                        if slips:
                            extra += f",slip={slips}"
                        return f"{cmd_name}({stg},p={cmd_prog:.2f},F={fmax:.0f},I={imax}{extra})"

                    print(
                        f"[Revo2Bridge][{src_mode}|PRIM] L:{_fmt_side('left', pl_name, pl_prog)} | "
                        f"R:{_fmt_side('right', pr_name, pr_prog)}",
                        flush=True,
                    )
            else:
                # ---- Pure-Position Fallback Mode (Sim default & Real fallback via --control-mode position) ----
                if not combo_active:
                    now_m = time.monotonic()
                    raw_l = ctrl_l.update(lt, lg, now_s=now_m)
                    raw_r = ctrl_r.update(rt, rg, now_s=now_m)

                    smooth_l = smooth_l + alpha * (raw_l - smooth_l)
                    smooth_r = smooth_r + alpha * (raw_r - smooth_r)
                    if np.allclose(raw_l, idle_vec) and np.max(np.abs(smooth_l - idle_vec)) < 8.0:
                        smooth_l[:] = idle_vec
                    if np.allclose(raw_r, idle_vec) and np.max(np.abs(smooth_r - idle_vec)) < 8.0:
                        smooth_r[:] = idle_vec

                cmd_l = np.rint(smooth_l).astype(np.int32)
                cmd_r = np.rint(smooth_r).astype(np.int32)

                if tactile_guard is not None and last_state is not None:
                    l_meas = np.asarray(last_state.get("left_pos_1000", [0] * 6), dtype=np.float64)
                    r_meas = np.asarray(last_state.get("right_pos_1000", [0] * 6), dtype=np.float64)
                    cmd_l = np.rint(
                        tactile_guard.apply("left", cmd_l.astype(np.float64), l_meas, last_state.get("left_touch"))
                    ).astype(np.int32)
                    cmd_r = np.rint(
                        tactile_guard.apply("right", cmd_r.astype(np.float64), r_meas, last_state.get("right_touch"))
                    ).astype(np.int32)

                need_send = (
                    last_sent_l is None
                    or last_sent_r is None
                    or int(np.max(np.abs(cmd_l - last_sent_l))) >= args.deadband
                    or int(np.max(np.abs(cmd_r - last_sent_r))) >= args.deadband
                    or (np.all(cmd_l == 0) and not np.all(last_sent_l == 0))
                    or (np.all(cmd_r == 0) and not np.all(last_sent_r == 0))
                    or (args.mode == "sim" and (now_s - last_send_ts >= 2.0))
                )

                if client is not None and need_send:
                    try:
                        last_state = client.set_positions_1000(
                            left_1000=cmd_l.tolist(),
                            right_1000=cmd_r.tolist(),
                            speed_1000=args.speed,
                        )
                        last_sent_l = cmd_l.copy()
                        last_sent_r = cmd_r.copy()
                        last_send_ts = now_s
                        if not connected_ok:
                            connected_ok = True
                            print(f"[Revo2Bridge] ✅ 已连接 Revo2 后端 ({args.mode}, 纯位置兜底)，双手已归位！", flush=True)
                    except Exception as exc:
                        now_err = time.time()
                        if now_err - last_err_ts >= 2.0:
                            last_err_ts = now_err
                            connected_ok = False
                            print(f"[Revo2Bridge] 等待 Revo2 后端就绪 ({args.mode}): {exc}", flush=True)
                        time.sleep(0.5)
                        continue

                runtime_cfg.set_telemetry(
                    {
                        "src_mode": src_mode,
                        "pico": {"lt": round(lt, 2), "lg": round(lg, 2), "rt": round(rt, 2), "rg": round(rg, 2)},
                        "left_cmd_pos": cmd_l.tolist(),
                        "right_cmd_pos": cmd_r.tolist(),
                    }
                )

                now_p = time.time()
                if args.status_interval > 0 and (now_p - last_print_ts >= args.status_interval):
                    last_print_ts = now_p
                    touch_str = ""
                    if last_state is not None:
                        ltf = last_state.get("left_touch", [])
                        rtf = last_state.get("right_touch", [])
                        if ltf and rtf:
                            touch_str = f" | touch_max L={max(ltf):.2f} R={max(rtf):.2f}"
                    print(
                        f"[Revo2Bridge][{src_mode}|POS] L(trig={lt:.2f},grip={lg:.2f})->{cmd_l.tolist()} | "
                        f"R(trig={rt:.2f},grip={rg:.2f})->{cmd_r.tolist()}{touch_str}",
                        flush=True,
                    )

            elapsed = time.perf_counter() - t_loop
            if elapsed < dt:
                time.sleep(dt - elapsed)
    finally:
        if ctrl_srv is not None:
            ctrl_srv.close()
        # Smoothly reopen hands on exit (reverse-release in primitive mode, then safe full-open disarm)
        if client is not None and connected_ok:
            try:
                if runtime_cfg.snapshot()["control_mode"] == "primitive":
                    client.set_primitives_batch(
                        left={"primitive": "open", "progress": 0.0},
                        right={"primitive": "open", "progress": 0.0},
                        idle_pose="open",
                    )
                    time.sleep(0.18)
                client.set_positions_1000(left_1000=[0] * 6, right_1000=[0] * 6, speed_1000=350)
                print("[Revo2Bridge] 双手已发送自然全张开归位指令 [0,0,0,0,0,0]。", flush=True)
            except Exception:
                pass
        if client is not None:
            client.close()
        if udp_rx is not None:
            udp_rx.close()
        if xrt is not None:
            try:
                xrt.close()
            except Exception:
                pass
        print("[Revo2Bridge] 已安全退出。", flush=True)


if __name__ == "__main__":
    main()

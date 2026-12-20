"""BrainCo P0–P6 tactile primitives and MuJoCo position-PD adaptation.

The specs and state machine mirror G1_deploy/g1_onboard_server.py. Keep the
onboard script standalone and verify parity in the offline tests.
"""

from __future__ import annotations

from collections import deque
from typing import Any, Dict, List, Optional, Tuple

from .constants import rad_to_stark1000

# Channel ordering (BrainCo Stark Normalized [0..1000], thumb_flex <= 500):
#   [0] thumb_flex, [1] thumb_aux (opposition), [2] index, [3] middle, [4] ring, [5] pinky
# 5 Capacitive Tactile Sensors (thumb, index, middle, ring, pinky) -> motor channel:
SENSOR_TO_CH: Dict[int, int] = {0: 0, 1: 2, 2: 3, 3: 4, 4: 5}
CH_TO_SENSOR: Dict[int, int] = {0: 0, 2: 1, 3: 2, 4: 3, 5: 4}
HARD_MAX_CURRENT = 620
PROX_SLOW_DELTA = 1500.0
IDLE_POSES_1000: Dict[str, List[int]] = {
    "open": [0, 0, 0, 0, 0, 0],
    "pregrasp": [0, 860, 0, 0, 0, 0],
}

PRIMITIVE_SPECS: Dict[str, Dict[str, Any]] = {
    "open": {
        "code": "P0",
        "label": "自然全张开 (Release/Open)",
        "description": "逆序松手并回到待机姿态（先退拇指再展四指，避免刮倒物体）",
        "preshape_pos": [0, 0, 0, 0, 0, 0],
        "enclose_pos": [0, 0, 0, 0, 0, 0],
        "enclose_speed": 450,
        "thumb_delay_s": 0.0,
        "min_hold_delay_s": 0.0,
        "force_channels": [],
        "pos_lock_channels": [0, 1, 2, 3, 4, 5],
        "contact_thresh": 10.0,
        "min_contact_fingers": 2,
        "base_hold_current": [0, 0, 0, 0, 0, 0],
        "max_hold_current": 0,
        "slip_var_thresh": 9999.0,
        "slip_current_step": 0,
        "enclose_overdrive": 0,
        "adaptive_stiffness": False,
    },
    "cylinder_power": {
        "code": "P1",
        "label": "圆柱防推飞包络抓 (Cylinder Power)",
        "description": "抓水瓶/圆柱防推飞：先四指卷入包络(0.25s)再拇指对掌并扣紧，ThumbAux锁位+五指电流保压+防滑",
        "preshape_pos": [0, 860, 0, 0, 0, 0],
        "enclose_pos": [480, 860, 880, 880, 880, 880],
        "enclose_speed": 420,
        "thumb_delay_s": 0.25,
        "thumb_aux_to_flex_s": 0.17,
        "min_hold_delay_s": 0.46,
        "min_hold_delay_pregrasp_s": 0.28,
        "force_channels": [0, 2, 3, 4, 5],
        "opposing_channels": [2, 3, 4, 5],
        "pos_lock_channels": [1],
        "contact_thresh": 12.0,
        "min_contact_fingers": 2,
        "base_hold_current": [340, 0, 340, 340, 340, 340],
        "max_hold_current": 560,
        "slip_var_thresh": 450.0,
        "slip_current_step": 65,
        "enclose_overdrive": 40,
        "adaptive_stiffness": False,
    },
    "spherical_apple": {
        "code": "P2",
        "label": "球形三点对掌抓苹果 (Spherical Apple)",
        "description": "抓苹果/球体：轻扣先张大C虎口(thumb_aux=880)，深扣四指包络+接近减速+拇指滞后0.16s锁球+高敏防滑",
        "preshape_pos": [0, 880, 120, 120, 100, 80],
        "enclose_pos": [490, 880, 860, 860, 780, 700],
        "enclose_speed": 360,
        "thumb_delay_s": 0.16,
        "min_hold_delay_s": 0.22,
        "force_channels": [0, 2, 3, 4, 5],
        "opposing_channels": [2, 3, 4, 5],
        "pos_lock_channels": [1],
        "contact_thresh": 10.0,
        "min_contact_fingers": 2,
        "base_hold_current": [370, 0, 360, 360, 330, 300],
        "max_hold_current": 580,
        "slip_var_thresh": 350.0,
        "slip_current_step": 75,
        "enclose_overdrive": 40,
        "adaptive_stiffness": False,
    },
    "precision_tripod": {
        "code": "P3",
        "label": "精密三指指尖捏取 (Precision Tripod)",
        "description": "抓小零件/笔/小块：无名/小指避让锁位，拇指+食指+中指慢速对称捏合并轻接触即锁+柔和保压",
        "preshape_pos": [0, 840, 0, 0, 180, 180],
        "enclose_pos": [460, 840, 740, 740, 180, 180],
        "enclose_speed": 220,
        "thumb_delay_s": 0.06,
        "min_hold_delay_s": 0.14,
        "force_channels": [0, 2, 3],
        "opposing_channels": [2, 3],
        "pos_lock_channels": [1, 4, 5],
        "contact_thresh": 10.0,
        "min_contact_fingers": 2,
        "base_hold_current": [180, 0, 170, 170, 0, 0],
        "max_hold_current": 340,
        "slip_var_thresh": 300.0,
        "slip_current_step": 45,
        "enclose_overdrive": 20,
        "adaptive_stiffness": False,
    },
    "lateral_key": {
        "code": "P4",
        "label": "侧捏卡片/钥匙 (Lateral Key)",
        "description": "抓卡片/薄片/钥匙：先四指弯成支撑平台(0.24s)锁位，再仅大拇指向食指侧面下压并单指电流保压",
        "preshape_pos": [0, 260, 780, 820, 840, 840],
        "enclose_pos": [480, 260, 780, 820, 840, 840],
        "enclose_speed": 340,
        "thumb_delay_s": 0.24,
        "min_hold_delay_s": 0.30,
        "force_channels": [0],
        "opposing_channels": [],
        "pos_lock_channels": [1, 2, 3, 4, 5],
        "contact_thresh": 10.0,
        "min_contact_fingers": 1,
        "base_hold_current": [300, 0, 0, 0, 0, 0],
        "max_hold_current": 500,
        "slip_var_thresh": 320.0,
        "slip_current_step": 60,
        "enclose_overdrive": 30,
        "adaptive_stiffness": False,
    },
    "hook_carry": {
        "code": "P5",
        "label": "四指钩提重物/袋子 (Hook Carry)",
        "description": "提塑料袋/提手：大拇指完全让开锁0，四指钩状高电流承重保压+切向滑移增益",
        "preshape_pos": [0, 0, 200, 200, 200, 200],
        "enclose_pos": [0, 0, 680, 680, 680, 680],
        "enclose_speed": 380,
        "thumb_delay_s": 0.0,
        "min_hold_delay_s": 0.16,
        "force_channels": [2, 3, 4, 5],
        "opposing_channels": [2, 3, 4, 5],
        "pos_lock_channels": [0, 1],
        "contact_thresh": 12.0,
        "min_contact_fingers": 2,
        "base_hold_current": [0, 0, 420, 420, 420, 420],
        "max_hold_current": 620,
        "slip_var_thresh": 500.0,
        "slip_current_step": 70,
        "enclose_overdrive": 40,
        "adaptive_stiffness": False,
    },
    "soft_adaptive": {
        "code": "P6",
        "label": "自适应轻柔抓纸杯/蛋 (Soft Adaptive)",
        "description": "抓纸杯/鸡蛋/草莓：超低速包络 + 10帧触觉刚度在线分类(soft/medium/hard)自动匹配轻柔/中/硬保压电流",
        "preshape_pos": [0, 860, 0, 0, 0, 0],
        "enclose_pos": [480, 860, 860, 860, 800, 740],
        "enclose_speed": 150,
        "thumb_delay_s": 0.15,
        "min_hold_delay_s": 0.20,
        "force_channels": [0, 2, 3, 4, 5],
        "opposing_channels": [2, 3, 4, 5],
        "pos_lock_channels": [1],
        "contact_thresh": 8.0,
        "min_contact_fingers": 2,
        "base_hold_current": [200, 0, 200, 200, 180, 160],
        "max_hold_current": 540,
        "slip_var_thresh": 280.0,
        "slip_current_step": 55,
        "enclose_overdrive": 25,
        "adaptive_stiffness": True,
    },
}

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
        f"Unknown primitive '{name}'. Valid primitives: {list(PRIMITIVE_SPECS.keys())} (or aliases p1..p6)"
    )


def _clamp_6dof(vals: List[int]) -> List[int]:
    out = [int(max(0, min(1000, int(round(v))))) for v in vals]
    out[0] = min(out[0], 500)
    return out


def _clamp_speeds(vals: List[int]) -> List[int]:
    return [int(max(50, min(1000, int(round(v))))) for v in vals]


def _motor_state_name(st: Any) -> str:
    s = str(st)
    if "." in s:
        s = s.rsplit(".", 1)[-1]
    return s


class HandPrimitiveStateMachine:
    """Pure-Python 50 Hz per-hand tactile grasp primitive controller (100% hardware-independent & unit-testable).

    Lifecycle per grasp:
      DISARMED (zero commands) -> IDLE -> PRE_SHAPE -> ENCLOSE -> [PROBE (P6)] -> FORCE_HOLD (+SLIP_REFLEX) -> RELEASE -> IDLE
    """

    def __init__(self, side: str) -> None:
        self.side = side
        self.armed: bool = False
        self.stage: str = "DISARMED"
        self.primitive: str = "open"
        self.progress: float = 0.0
        self.use_force_hold: bool = True
        self.idle_pose: str = "open"
        self.force_scale: float = 1.0

        self.soft_baseline: List[float] = [0.0] * 5
        self.prox_baseline: List[float] = [0.0] * 5
        self.tangential_hist: List[deque] = [deque(maxlen=10) for _ in range(5)]

        self._enclose_start_t: Optional[float] = None
        self._release_start_t: Optional[float] = None
        self._last_active_pos: List[int] = [0, 0, 0, 0, 0, 0]
        self._enclose_lock_pos: Dict[int, int] = {}

        # P6 soft_adaptive stiffness probe state
        self._probe_start_t: Optional[float] = None
        self._probe_ticks: int = 0
        self._probe_start_pos: Dict[int, float] = {}
        self._probe_start_force: Dict[int, float] = {}
        self.stiffness_class: str = "unknown"
        self.stiffness_slope: float = 0.0

        # FORCE_HOLD & tangential slip reflex state
        self._hold_base_currents: Dict[int, int] = {}
        self._hold_max_current: int = HARD_MAX_CURRENT
        self._hold_slip_step: int = 55
        self._slip_boost: Dict[int, int] = {}
        self._last_slip_t: Dict[int, float] = {}
        self._empty_hold_since: Optional[float] = None
        self.slip_events: int = 0

        # Telemetry snapshots
        self.last_net_normal: List[float] = [0.0] * 5
        self.last_tangential_var: List[float] = [0.0] * 5
        self.last_cmd_positions: List[int] = [0, 0, 0, 0, 0, 0]
        self.last_cmd_currents: List[int] = [0, 0, 0, 0, 0, 0]

    def set_baselines(self, normal_base: List[float], prox_base: List[float]) -> None:
        if len(normal_base) >= 5:
            self.soft_baseline = [float(x) for x in normal_base[:5]]
        if len(prox_base) >= 5:
            self.prox_baseline = [float(x) for x in prox_base[:5]]

    def _reset_grasp_state(self) -> None:
        self._enclose_start_t = None
        self._enclose_lock_pos.clear()
        self._probe_start_t = None
        self._probe_ticks = 0
        self._probe_start_pos.clear()
        self._probe_start_force.clear()
        self.stiffness_class = "unknown"
        self.stiffness_slope = 0.0
        self._hold_base_currents.clear()
        self._slip_boost.clear()
        self._last_slip_t.clear()
        self._empty_hold_since = None
        self.last_cmd_currents = [0] * 6

    def disarm(self) -> None:
        self.armed = False
        self.stage = "DISARMED"
        self.progress = 0.0
        self._release_start_t = None
        self._reset_grasp_state()

    def set_command(
        self,
        primitive: str,
        progress: float,
        use_force_hold: bool = True,
        idle_pose: str = "open",
        force_scale: float = 1.0,
    ) -> None:
        canon = resolve_primitive_name(primitive)
        prog = float(max(0.0, min(1.0, float(progress))))
        ipose = "pregrasp" if str(idle_pose).strip().lower() == "pregrasp" else "open"
        fscale = float(max(0.3, min(1.5, float(force_scale))))

        if canon != self.primitive and canon != "open" and prog > 0.02:
            # Switching between two active grasp primitives resets active phase/force-hold cleanly
            self._reset_grasp_state()
            if self.stage in ("FORCE_HOLD", "PROBE", "ENCLOSE"):
                self.stage = "ENCLOSE" if prog > 0.25 else "PRE_SHAPE"

        self.primitive = canon
        self.progress = prog
        self.use_force_hold = bool(use_force_hold)
        self.idle_pose = ipose
        self.force_scale = fscale
        if not self.armed:
            self.armed = True
            self.stage = "IDLE"

    def _idle_target(self) -> List[int]:
        return list(IDLE_POSES_1000.get(self.idle_pose, IDLE_POSES_1000["open"]))

    def _compute_enclose_targets(
        self,
        spec: Dict[str, Any],
        prog: float,
        el: float,
        idle: List[int],
    ) -> Tuple[List[int], List[int]]:
        enclose = list(spec["enclose_pos"])
        preshape = list(spec["preshape_pos"])
        base_spd = int(spec["enclose_speed"])
        pos = list(idle)
        spds = [base_spd] * 6

        close_u = float(max(0.0, min(1.0, (prog - 0.22) / 0.78)))
        if self.primitive == "cylinder_power":
            four_u = float(max(0.0, min(1.0, prog / 0.75)))
            if self.idle_pose == "pregrasp":
                # ThumbAux already opposed at 860 -> wrap 4 fingers FIRST, thumb_flex follows after 0.22s
                pos[1] = 860
                for ch in (2, 3, 4, 5):
                    pos[ch] = int(round(enclose[ch] * four_u))
                flex_gate = float(max(0.0, min(1.0, (el - 0.22) / 0.16)))
                pos[0] = int(round(enclose[0] * min(1.0, prog / 0.85) * flex_gate))
            else:
                # From flat open [0,0,0,0,0,0]:
                # Phase 1 (0..0.25s): ONLY 4 fingers curl in (thumb [0,0] completely clear -> ZERO bottle push!)
                # Phase 2 (0.25..0.42s): thumb_aux swings cleanly to 860, thumb_flex still 0
                # Phase 3 (0.42s+): thumb_flex clamps to 480
                for ch in (2, 3, 4, 5):
                    pos[ch] = int(round(enclose[ch] * four_u))
                d1 = float(spec["thumb_delay_s"])
                d2 = d1 + float(spec.get("thumb_aux_to_flex_s", 0.17))
                thumb_u = float(max(0.0, min(1.0, (prog - 0.30) / 0.70)))
                aux_gate = float(max(0.0, min(1.0, (el - d1) / max(0.08, d2 - d1))))
                flex_gate = float(max(0.0, min(1.0, (el - d2) / 0.16)))
                pos[1] = int(round(enclose[1] * min(1.0, thumb_u * 1.35) * aux_gate))
                pos[0] = int(round(enclose[0] * thumb_u * flex_gate))
        elif self.primitive == "lateral_key":
            # Phase 1 (0..0.24s): 4-finger anvil forms first, thumb_flex stays 0
            # Phase 2 (0.24s+): ONLY thumb_flex presses down onto index side
            for ch in (1, 2, 3, 4, 5):
                pos[ch] = int(enclose[ch])
            spds[1] = max(base_spd, 400)
            flex_gate = float(max(0.0, min(1.0, (el - float(spec["thumb_delay_s"])) / 0.16)))
            pos[0] = int(round(enclose[0] * close_u * flex_gate))
        elif self.primitive == "hook_carry":
            pos[0] = 0
            pos[1] = 0
            for ch in (2, 3, 4, 5):
                pos[ch] = int(round(preshape[ch] + (enclose[ch] - preshape[ch]) * close_u))
        else:
            # spherical_apple, precision_tripod, soft_adaptive:
            # thumb_aux immediately holds opposition; active fingers wrap; thumb_flex lags gently
            pos[1] = int(enclose[1])
            spds[1] = max(base_spd, 480)
            for ch in (2, 3, 4, 5):
                if ch in spec["pos_lock_channels"]:
                    pos[ch] = int(enclose[ch])
                else:
                    pos[ch] = int(round(preshape[ch] + (enclose[ch] - preshape[ch]) * close_u))
            td = float(spec["thumb_delay_s"])
            flex_gate = 1.0 if td <= 0.0 else float(max(0.0, min(1.0, (el - td) / 0.15)))
            pos[0] = int(round(enclose[0] * close_u * flex_gate))

        return _clamp_6dof(pos), _clamp_speeds(spds)

    @staticmethod
    def _has_valid_opposed_contact(primitive, contacted_chs, stalled_chs) -> bool:
        # A motor stall can corroborate touch, never replace it on both sides.
        contacts = set(contacted_chs)
        active = contacts.union(stalled_chs)
        opposing = set(PRIMITIVE_SPECS[primitive]["opposing_channels"])
        if primitive == "lateral_key":
            return 0 in contacts
        if primitive == "hook_carry":
            return len(active & opposing) >= 2 and bool(contacts & opposing)
        return (0 in active and bool(active & opposing)
                and bool(contacts & (opposing | {0})))

    def _enter_force_hold(
        self,
        spec: Dict[str, Any],
        base_override: Optional[int] = None,
        max_override: Optional[int] = None,
        slip_override: Optional[int] = None,
    ) -> None:
        self.stage = "FORCE_HOLD"
        self._slip_boost.clear()
        self._last_slip_t.clear()
        self._empty_hold_since = None
        self._hold_max_current = min(
            HARD_MAX_CURRENT,
            int(max_override if max_override is not None else spec["max_hold_current"]),
        )
        self._hold_slip_step = int(
            slip_override if slip_override is not None else spec["slip_current_step"]
        )
        self._hold_base_currents = {}
        for ch in spec["force_channels"]:
            if base_override is not None:
                b = int(base_override)
            else:
                b = int(spec["base_hold_current"][ch])
            self._hold_base_currents[ch] = max(0, min(self._hold_max_current, b))

    def step(
        self,
        now_s: float,
        pos_1000: List[int],
        normal_raw: List[float],
        tangential_raw: List[float],
        prox_raw: List[float],
        motor_states: List[Any],
        motor_currents: List[int],
    ) -> Dict[str, Any]:
        # 1. Always update zero-removed tactile & tangential variance telemetry
        net_normal = [
            max(0.0, float(normal_raw[i]) - self.soft_baseline[i]) if i < len(normal_raw) else 0.0
            for i in range(5)
        ]
        net_prox = [
            max(0.0, float(prox_raw[i]) - self.prox_baseline[i]) if i < len(prox_raw) else 0.0
            for i in range(5)
        ]
        t_vars: List[float] = []
        for i in range(5):
            tv = float(tangential_raw[i]) if i < len(tangential_raw) else 0.0
            self.tangential_hist[i].append(tv)
            if len(self.tangential_hist[i]) >= 10:
                arr = list(self.tangential_hist[i])
                mean = sum(arr) / len(arr)
                var = sum((x - mean) ** 2 for x in arr) / len(arr)
                t_vars.append(float(var))
            else:
                t_vars.append(0.0)
        self.last_net_normal = net_normal
        self.last_tangential_var = t_vars

        if not self.armed:
            self.stage = "DISARMED"
            self.last_cmd_currents = [0] * 6
            return {"mode": "none", "stage": "DISARMED"}

        spec = PRIMITIVE_SPECS[self.primitive]
        idle = self._idle_target()

        # 2. Released (progress <= 0.02 or primitive == "open") -> Reverse-Order Release -> IDLE
        if self.primitive == "open" or self.progress <= 0.02:
            was_clamped = (
                self.stage in ("FORCE_HOLD", "PROBE", "ENCLOSE", "RELEASE")
                and (pos_1000[0] > 70 or self._last_active_pos[0] > 70)
                and (max(pos_1000[2:]) > 180 or max(self._last_active_pos[2:]) > 180)
            )
            self._reset_grasp_state()
            if was_clamped:
                if self._release_start_t is None:
                    self._release_start_t = now_s
                if (now_s - self._release_start_t) < 0.12:
                    self.stage = "RELEASE"
                    rel_pos = list(self._last_active_pos)
                    rel_pos[0] = 0
                    rel_pos = _clamp_6dof(rel_pos)
                    rel_spd = [580, 320, 320, 320, 320, 320]
                    self.last_cmd_positions = rel_pos
                    self.last_cmd_currents = [0] * 6
                    return {
                        "mode": "position",
                        "stage": "RELEASE",
                        "positions": rel_pos,
                        "speeds": rel_spd,
                        "currents": {},
                        "pos_lock_channels": [0, 1, 2, 3, 4, 5],
                        "force_channels": [],
                    }
            self._release_start_t = None
            self.stage = "IDLE"
            self._last_active_pos = list(idle)
            self.last_cmd_positions = list(idle)
            self.last_cmd_currents = [0] * 6
            return {
                "mode": "position",
                "stage": "IDLE",
                "positions": list(idle),
                "speeds": [480] * 6,
                "currents": {},
                "pos_lock_channels": [0, 1, 2, 3, 4, 5],
                "force_channels": [],
            }

        self._release_start_t = None

        # 3. Light Press (0.02 < progress <= 0.25) -> PRE_SHAPE
        if self.progress <= 0.25:
            self._reset_grasp_state()
            self.stage = "PRE_SHAPE"
            if self.primitive == "cylinder_power" and self.idle_pose == "open":
                u = float(max(0.0, min(1.0, self.progress / 0.25)))
                c4 = int(round(320.0 * u))
                pre_pos = [0, 0, c4, c4, c4, c4]
            else:
                u = float(max(0.0, min(1.0, self.progress / 0.22)))
                preshape = spec["preshape_pos"]
                pre_pos = [
                    int(round(idle[ch] + (preshape[ch] - idle[ch]) * u))
                    for ch in range(6)
                ]
            pre_pos = _clamp_6dof(pre_pos)
            self._last_active_pos = list(pre_pos)
            self.last_cmd_positions = list(pre_pos)
            self.last_cmd_currents = [0] * 6
            return {
                "mode": "position",
                "stage": "PRE_SHAPE",
                "positions": pre_pos,
                "speeds": [440] * 6,
                "currents": {},
                "pos_lock_channels": [0, 1, 2, 3, 4, 5],
                "force_channels": [],
            }

        # 4. Active FORCE_HOLD (Hybrid Position-Locked + Current-Controlled + Tangential Slip Reflex)
        if self.stage == "FORCE_HOLD":
            if not self.use_force_hold or self.progress < 0.35:
                # Operator backed off or disabled force hold -> cleanly return to position ENCLOSE
                self.stage = "ENCLOSE"
                self._slip_boost.clear()
                self._empty_hold_since = None
                self.last_cmd_currents = [0] * 6
            else:
                force_chs: List[int] = list(spec["force_channels"])
                lock_chs: List[int] = list(spec["pos_lock_channels"])
                contact_th = float(spec["contact_thresh"])
                slip_th = float(spec["slip_var_thresh"])
                prog_scale = float(max(0.65, min(1.0, 0.65 + 0.35 * ((self.progress - 0.45) / 0.55))))

                # Tangential slip reflex (only on fingers currently in normal contact)
                any_slip_ch: List[int] = []
                for ch in force_chs:
                    s_idx = CH_TO_SENSOR.get(ch)
                    if s_idx is None:
                        continue
                    if net_normal[s_idx] >= contact_th * 0.70 and t_vars[s_idx] > slip_th:
                        last_t = self._last_slip_t.get(ch, -1e9)
                        if (now_s - last_t) >= 0.14:
                            self._last_slip_t[ch] = now_s
                            any_slip_ch.append(ch)

                if any_slip_ch:
                    self.slip_events += 1
                    for ch in any_slip_ch:
                        cur_b = self._hold_base_currents.get(ch, 0)
                        max_extra = max(0, self._hold_max_current - cur_b)
                        self._slip_boost[ch] = min(max_extra, self._slip_boost.get(ch, 0) + self._hold_slip_step)
                    # Symmetrically assist opposing clamping fingers slightly (+50% step) so object stays centered
                    half_step = max(15, self._hold_slip_step // 2)
                    for ch in force_chs:
                        if ch not in any_slip_ch:
                            cur_b = self._hold_base_currents.get(ch, 0)
                            max_extra = max(0, self._hold_max_current - cur_b)
                            self._slip_boost[ch] = min(max_extra, self._slip_boost.get(ch, 0) + half_step)

                # Empty-air / dropped-object watchdog inside FORCE_HOLD
                cmd_currents: Dict[int, int] = {}
                all_dropped_to_stop = True
                for ch in force_chs:
                    s_idx = CH_TO_SENSOR.get(ch)
                    nf = net_normal[s_idx] if s_idx is not None else 0.0
                    endstop = 488 if ch == 0 else 930
                    at_endstop = pos_1000[ch] >= endstop
                    if nf >= contact_th * 0.40 or not at_endstop:
                        all_dropped_to_stop = False

                    base_c = self._hold_base_currents.get(ch, 0)
                    boost_c = self._slip_boost.get(ch, 0)
                    c_val = int(round(base_c * self.force_scale * prog_scale)) + boost_c
                    c_val = max(0, min(self._hold_max_current, min(HARD_MAX_CURRENT, c_val)))
                    if nf < contact_th * 0.40 and at_endstop:
                        # Finger slipped into empty air -> throttle current down immediately
                        c_val = min(c_val, 110)
                    cmd_currents[ch] = c_val

                if all_dropped_to_stop and force_chs:
                    if self._empty_hold_since is None:
                        self._empty_hold_since = now_s
                    elif (now_s - self._empty_hold_since) >= 0.25:
                        # Object completely dropped -> fall back cleanly to position ENCLOSE
                        self.stage = "ENCLOSE"
                        self._slip_boost.clear()
                        self._empty_hold_since = None
                        self.last_cmd_currents = [0] * 6
                else:
                    self._empty_hold_since = None

                if self.stage == "FORCE_HOLD":
                    lock_pos = _clamp_6dof(list(spec["enclose_pos"]))
                    lock_spd = [350] * 6
                    cur_vec = [0] * 6
                    for ch, cv in cmd_currents.items():
                        cur_vec[ch] = cv
                    self._last_active_pos = list(pos_1000)
                    self.last_cmd_positions = lock_pos
                    self.last_cmd_currents = cur_vec
                    return {
                        "mode": "hybrid",
                        "stage": "FORCE_HOLD",
                        "positions": lock_pos,
                        "speeds": lock_spd,
                        "currents": cmd_currents,
                        "pos_lock_channels": lock_chs,
                        "force_channels": force_chs,
                    }

        # Evaluate the same current-frame evidence during closure and probing.
        force_chs = list(spec["force_channels"])
        contact_th = float(spec["contact_thresh"])
        contacted_chs = [ch for ch in force_chs if net_normal[CH_TO_SENSOR[ch]] >= contact_th]
        stalled_chs = [
            ch for ch in force_chs
            if ch < len(motor_states) and _motor_state_name(motor_states[ch]) == "Stall"
            and pos_1000[ch] < (470 if ch == 0 else 860)
        ]
        has_real_object = self._has_valid_opposed_contact(self.primitive, contacted_chs, stalled_chs)

        # 5. P6 soft_adaptive Online Stiffness Probe (up to 10 ticks = 0.20s after initial contact)
        if self.stage == "PROBE":
            self._probe_ticks += 1
            probe_pos = list(spec["enclose_pos"])
            probe_spd = [95] * 6
            probe_spd[1] = 400
            for ch in force_chs:
                if ch in self._probe_start_pos:
                    cap = 490 if ch == 0 else 900
                    probe_pos[ch] = min(cap, int(round(self._probe_start_pos[ch] + 55.0)))
                else:
                    # Let any not-yet-contacted clamping finger continue gently approaching object
                    probe_pos[ch] = int(spec["enclose_pos"][ch])
                    probe_spd[ch] = 130
            probe_pos = _clamp_6dof(probe_pos)

            max_nf = max((net_normal[CH_TO_SENSOR[ch]] for ch in force_chs if ch in CH_TO_SENSOR), default=0.0)
            elapsed_probe = now_s - (self._probe_start_t or now_s)
            complete = self._probe_ticks >= 10 or elapsed_probe >= 0.20 or max_nf >= 48.0
            if complete and not has_real_object:
                # Fall through to normal guarded closure, discarding probe targets.
                self.stage = "ENCLOSE"
                self._probe_start_t = None
                self._probe_ticks = 0
                self._probe_start_pos.clear()
                self._probe_start_force.clear()
            elif complete:
                slopes: List[float] = []
                for ch, p0 in self._probe_start_pos.items():
                    s_idx = CH_TO_SENSOR.get(ch)
                    if s_idx is None:
                        continue
                    dp = max(10.0, float(pos_1000[ch]) - p0)
                    df = max(0.0, net_normal[s_idx] - self._probe_start_force.get(ch, 0.0))
                    slopes.append(df / dp)
                avg_slope = sum(slopes) / len(slopes) if slopes else 0.5
                self.stiffness_slope = round(avg_slope, 3)
                if avg_slope < 0.35 and max_nf < 30.0:
                    self.stiffness_class = "soft"
                    self._enter_force_hold(spec, base_override=95, max_override=240, slip_override=35)
                elif avg_slope < 1.15 and max_nf < 50.0:
                    self.stiffness_class = "medium"
                    self._enter_force_hold(spec, base_override=270, max_override=420, slip_override=55)
                else:
                    self.stiffness_class = "hard"
                    self._enter_force_hold(spec, base_override=420, max_override=540, slip_override=65)
                # Immediately return the first FORCE_HOLD hybrid action on this tick!
                cmd_currents = {
                    ch: max(0, min(self._hold_max_current, int(round(self._hold_base_currents[ch] * self.force_scale))))
                    for ch in force_chs
                }
                cur_vec = [0] * 6
                for ch, cv in cmd_currents.items():
                    cur_vec[ch] = cv
                self.last_cmd_positions = _clamp_6dof(list(spec["enclose_pos"]))
                self.last_cmd_currents = cur_vec
                return {
                    "mode": "hybrid",
                    "stage": "FORCE_HOLD",
                    "positions": self.last_cmd_positions,
                    "speeds": [350] * 6,
                    "currents": cmd_currents,
                    "pos_lock_channels": list(spec["pos_lock_channels"]),
                    "force_channels": force_chs,
                }

            else:
                self._last_active_pos = list(probe_pos)
                self.last_cmd_positions = list(probe_pos)
                self.last_cmd_currents = [0] * 6
                return {
                    "mode": "position",
                    "stage": "PROBE",
                    "positions": probe_pos,
                    "speeds": probe_spd,
                    "currents": {},
                    "pos_lock_channels": [0, 1, 2, 3, 4, 5],
                    "force_channels": [],
                }

        # 6. GUARDED ENCLOSE (Time-Staged Position Control + Proximity Deceleration + Tactile Contact Gate)
        self.stage = "ENCLOSE"
        if self._enclose_start_t is None:
            self._enclose_start_t = now_s
        el = now_s - self._enclose_start_t
        pos_tgt, spd_tgt = self._compute_enclose_targets(spec, self.progress, el, idle)

        # 6a. Proximity pre-contact deceleration
        for s_idx, ch in SENSOR_TO_CH.items():
            if net_prox[s_idx] > PROX_SLOW_DELTA:
                spd_tgt[ch] = max(80, int(round(spd_tgt[ch] * 0.55)))

        # 6b. Per-finger early tactile soft-lock during ENCLOSE (prevents first-touching finger pushing object!)
        overdrive = int(spec.get("enclose_overdrive", 35))
        for ch in contacted_chs:
            cap = 500 if ch == 0 else 1000
            lock_val = min(cap, int(pos_1000[ch]) + overdrive)
            prev_lock = self._enclose_lock_pos.get(ch, 1000)
            self._enclose_lock_pos[ch] = min(prev_lock, lock_val)
            pos_tgt[ch] = min(pos_tgt[ch], self._enclose_lock_pos[ch])

        # 6c. Transition ENCLOSE -> PROBE (P6) or FORCE_HOLD ONLY when real physical object is confirmed!
        min_hold_delay = float(
            spec.get("min_hold_delay_pregrasp_s", spec["min_hold_delay_s"])
            if self.idle_pose == "pregrasp"
            else spec["min_hold_delay_s"]
        )
        if self.use_force_hold and force_chs and self.progress >= 0.45 and el >= min_hold_delay and has_real_object:
            if spec.get("adaptive_stiffness"):
                self.stage = "PROBE"
                self._probe_start_t = now_s
                self._probe_ticks = 0
                self._probe_start_pos = {}
                self._probe_start_force = {}
                for ch in contacted_chs:
                    s_idx = CH_TO_SENSOR.get(ch)
                    self._probe_start_pos[ch] = float(pos_1000[ch])
                    self._probe_start_force[ch] = float(net_normal[s_idx]) if s_idx is not None else 0.0
                self._last_active_pos = list(pos_tgt)
                self.last_cmd_positions = list(pos_tgt)
                self.last_cmd_currents = [0] * 6
                return {
                    "mode": "position",
                    "stage": "PROBE",
                    "positions": pos_tgt,
                    "speeds": [95 if ch in force_chs else 350 for ch in range(6)],
                    "currents": {},
                    "pos_lock_channels": [0, 1, 2, 3, 4, 5],
                    "force_channels": [],
                }
            else:
                self._enter_force_hold(spec)
                prog_scale = float(max(0.65, min(1.0, 0.65 + 0.35 * ((self.progress - 0.45) / 0.55))))
                cmd_currents = {
                    ch: max(
                        0,
                        min(
                            self._hold_max_current,
                            int(round(self._hold_base_currents[ch] * self.force_scale * prog_scale)),
                        ),
                    )
                    for ch in force_chs
                }
                cur_vec = [0] * 6
                for ch, cv in cmd_currents.items():
                    cur_vec[ch] = cv
                lock_pos = _clamp_6dof(list(spec["enclose_pos"]))
                self._last_active_pos = list(pos_1000)
                self.last_cmd_positions = lock_pos
                self.last_cmd_currents = cur_vec
                return {
                    "mode": "hybrid",
                    "stage": "FORCE_HOLD",
                    "positions": lock_pos,
                    "speeds": [350] * 6,
                    "currents": cmd_currents,
                    "pos_lock_channels": list(spec["pos_lock_channels"]),
                    "force_channels": force_chs,
                }

        pos_tgt = _clamp_6dof(pos_tgt)
        self._last_active_pos = list(pos_tgt)
        self.last_cmd_positions = list(pos_tgt)
        self.last_cmd_currents = [0] * 6
        return {
            "mode": "position",
            "stage": "ENCLOSE",
            "positions": pos_tgt,
            "speeds": _clamp_speeds(spd_tgt),
            "currents": {},
            "pos_lock_channels": [0, 1, 2, 3, 4, 5],
            "force_channels": [],
        }

    def status_dict(self) -> Dict[str, Any]:
        return {
            "armed": self.armed,
            "primitive": self.primitive,
            "stage": self.stage,
            "progress": round(self.progress, 3),
            "use_force_hold": self.use_force_hold,
            "idle_pose": self.idle_pose,
            "force_scale": round(self.force_scale, 2),
            "stiffness_class": self.stiffness_class,
            "stiffness_slope": self.stiffness_slope,
            "slip_events": self.slip_events,
            "net_normal": [round(x, 1) for x in self.last_net_normal],
            "tangential_var": [round(x, 1) for x in self.last_tangential_var],
            "cmd_currents": list(self.last_cmd_currents),
            "cmd_positions": list(self.last_cmd_positions),
        }


def list_primitives_payload() -> Dict[str, Any]:
    return {
        "ok": True,
        "primitives": {
            k: {
                "code": v["code"],
                "label": v["label"],
                "description": v["description"],
                "preshape_pos": v["preshape_pos"],
                "enclose_pos": v["enclose_pos"],
                "force_channels": v["force_channels"],
                "pos_lock_channels": v["pos_lock_channels"],
                "base_hold_current": v["base_hold_current"],
                "max_hold_current": v["max_hold_current"],
                "adaptive_stiffness": v["adaptive_stiffness"],
            }
            for k, v in PRIMITIVE_SPECS.items()
        },
        "aliases": PRIMITIVE_ALIASES,
    }


class SimHandPrimitiveController:
    """One hand. Call step at loop_hz with six radians and five forces in N.

    Returns six Stark position targets, or None for a disarmed hand.
    The owner serializes command changes, stepping and telemetry reads.
    """

    def __init__(
        self, side: str, *, loop_hz: float = 50, sim_force_to_norm: float = 20,
        overdrive_per_100mA: float = 20, max_close_1000: int = 960,
        close_rate_1000_s: float = 850, hold_rate_1000_s: float = 500,
        tracking_caps_1000: Optional[List[int]] = None,
    ):
        if not (0 < loop_hz <= 1000 and sim_force_to_norm > 0 and overdrive_per_100mA >= 0
                and 0 < max_close_1000 <= 1000 and close_rate_1000_s > 0 and hold_rate_1000_s > 0):
            raise ValueError("Invalid sim tactile primitive calibration")
        if tracking_caps_1000 is not None and (
                len(tracking_caps_1000) != 2 or not all(0 < c <= 1000 for c in tracking_caps_1000)):
            raise ValueError("Invalid tracking overdrive cap")
        self.tracking_caps = tracking_caps_1000
        self.sm = HandPrimitiveStateMachine(side)
        self.loop_hz = loop_hz
        self.sim_force_to_norm = sim_force_to_norm
        self.overdrive_per_100mA = overdrive_per_100mA
        self.max_close_1000 = int(max_close_1000)
        self.close_rate = close_rate_1000_s
        self.hold_rate = hold_rate_1000_s
        self._target: Optional[List[int]] = None
        self._last_pos: Optional[List[int]] = None
        self._last_force = [0.0] * 5
        self._contact: Dict[int, int] = {}
        self._lost_since: Dict[int, float] = {}
        self._no_contact_since: Optional[float] = None
        self.states = ["Idle"] * 6

    def disarm(self) -> None:
        self.sm.disarm()
        self._target = self._last_pos = None
        self._no_contact_since = None
        self._contact.clear()
        self._lost_since.clear()
        self.states = ["Idle"] * 6

    def _hold_target(self, ch, position, drive, touched, now_s):
        # Legacy calibration fixes the anchor at first distal contact.
        tracking = self.tracking_caps is not None
        if touched or (tracking and ch == 0 and self.states[ch] == "Stall"):
            self._lost_since.pop(ch, None)
        elif now_s - self._lost_since.setdefault(ch, now_s) >= 0.12:
            self._contact.pop(ch, None)
            # Keep search preload above the 25-unit proximal blockage threshold
            # so thumb stall can re-enter after a transient distal-zero gap.
            return position + (min(35, drive) if tracking else drive)

        if not tracking:
            if touched:
                self._contact.setdefault(ch, position)
            return self._contact.get(ch, position) + drive

        # Follow in both directions at 50 Stark units/s. Unload immediately
        # on pushback, limiting the requested offset from measured position.
        anchor = self._contact.get(ch, position)
        slew = max(1, round(50 / self.loop_hz))
        anchor += max(-slew, min(slew, position - anchor))
        self._contact[ch] = anchor
        return min(position, anchor) + drive

    def step(self, now_s: float, q_active, touch_forces_N,
             dq_active=None, applied_target_1000=None) -> Optional[List[int]]:
        pos = rad_to_stark1000(q_active).tolist()
        force = [max(0.0, float(f)) for f in touch_forces_N]
        normal = [f * self.sim_force_to_norm for f in force]
        spec = PRIMITIVE_SPECS[self.sm.primitive]
        threshold = spec["contact_thresh"]
        prev = self._target or pos
        # Use the command that drove this measurement, not the next request.
        applied = prev if applied_target_1000 is None else applied_target_1000
        for ch in range(6):
            error = float(applied[ch]) - pos[ch]
            sensor = CH_TO_SENSOR.get(ch)
            low_vel = (abs(float(dq_active[ch])) <= 0.12 if dq_active is not None
                       else self._last_pos is not None and abs(pos[ch] - self._last_pos[ch]) <= 3)
            distal = sensor is not None and normal[sensor] >= threshold and error > 10 and low_vel
            # The proximal thumb link lies outside the distal touch site.
            # Only accept persistent tracking error during active closure.
            proximal = (ch == 0 and self._last_pos is not None and error > 25 and low_vel
                        and pos[ch] < 470 and self.sm.stage in ("ENCLOSE", "PROBE", "FORCE_HOLD"))
            if distal or proximal:
                self.states[ch] = "Stall"
            else:
                self.states[ch] = "Running" if abs(error) > 5 else "Idle"

        # No shear sensor in MuJoCo. Only repeated, sharp fluctuations during
        # sustained contact can exceed the ten-sample slip variance threshold.
        shear = [0.0] * 5
        if self.sm.stage == "FORCE_HOLD":
            for i, (f, old) in enumerate(zip(force, self._last_force)):
                if min(f, old) * self.sim_force_to_norm >= threshold:
                    shear[i] = max(-24.0, min(24.0, (f - old) * self.loop_hz * 0.5))
        self._last_pos, self._last_force = pos, force
        # In simulation the thumb can hit the index instead of reaching
        # the hardware end stop. If all external contacts stay absent,
        # exit hold via the normal position-control path for one tick.
        # The onboard end-stop watchdog still handles ordinary drops first.
        if self.sm.stage != "FORCE_HOLD" or any(
            normal[CH_TO_SENSOR[ch]] >= threshold * 0.4 for ch in spec["force_channels"]
        ):
            self._no_contact_since = None
        elif self._no_contact_since is None:
            self._no_contact_since = now_s
        enabled = self.sm.use_force_hold
        # Budget one control period for observing the first missing contact.
        drop_timeout = 0.5 - 1 / self.loop_hz
        if self._no_contact_since is not None and now_s - self._no_contact_since >= drop_timeout - 1e-9:
            self.sm.use_force_hold = False
        try:
            cmd = self.sm.step(now_s, pos, normal, shear, [0.0] * 5, self.states, [0] * 6)
        finally:
            self.sm.use_force_hold = enabled
        if cmd["mode"] == "none":
            self._target = None
            return None

        target = list(cmd["positions"])
        holding = cmd["mode"] in ("hybrid", "force_hold")
        if not holding:
            self._contact.clear()
            self._lost_since.clear()
        for ch in range(6):
            if holding:
                if ch not in cmd["force_channels"]:
                    continue
                touched = normal[CH_TO_SENSOR[ch]] >= threshold * 0.4
                drive = round(cmd["currents"][ch] * self.overdrive_per_100mA / 100)
                if self.tracking_caps is not None:
                    drive = min(drive, self.tracking_caps[0 if ch == 0 else 1])
                target[ch] = self._hold_target(ch, pos[ch], drive, touched, now_s)
                rate = self.hold_rate
            elif cmd["stage"] == "RELEASE" and ch != 0:
                # Keep the other fingers still while the thumb retracts.
                target[ch] = prev[ch]
                continue
            elif ch == 1 or target[ch] < prev[ch]:
                rate = 4000
            elif ch == 0 and self.sm.primitive == "cylinder_power":
                # Follow the delayed 480-unit, 160 ms thumb ramp.
                rate = 3000
            else:
                rate = self.close_rate * cmd["speeds"][ch] / 420
            limit = max(1, round(rate / self.loop_hz))
            target[ch] = min(prev[ch] + limit, max(prev[ch] - limit, target[ch]))
            if holding and self.tracking_caps is not None:
                # A sudden pushback must unload even if it exceeds the slew limit.
                target[ch] = min(target[ch], pos[ch] + drive)
            if ch != 1:
                target[ch] = min(self.max_close_1000, target[ch])
        self._target = target
        return list(target)

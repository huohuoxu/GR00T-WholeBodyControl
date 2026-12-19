#!/usr/bin/env python3
"""Interactive Demo for the 6 Core Staged Atomic Primitives on Unitree G1 EDU U8 + BrainCo Revo2 Touch.

Showcases all 6 staged grasp primitives with REALISTIC TARGET OBJECTS & LIFT-AND-PLACE choreography
(Stage 0 PRE_SHAPE -> Stage 1 GUARDED_ENCLOSE -> Stage 2 FORCE_HOLD + LIFT + SLIP_REFLEX -> Stage 3 PLACE + REVERSE_RELEASE):

  1. Live Interactive 3D MuJoCo Viewer (default, silver-grey G1 EDU U8 + Revo2 CAD + target objects):
       python g1_edu_u8/scripts/demo_revo2_primitives.py
       # Press 1..6 to pick any primitive, 'a' auto-play all 6, 'o' toggle target object,
       # 's' slow-motion, 'p' pause, 'r' replay, '0' open, 'q' quit.

  2. Safe Hands-Only Real Robot Demo (G1 Orin HTTP 192.168.123.164:8765, ZERO body motion):
       python g1_edu_u8/scripts/demo_revo2_primitives.py --backend real --side right --hold-pause

  3. Self-Contained Interactive HTML5 3D Demo + Visual Contact-Sheet Exporter:
       python g1_edu_u8/scripts/demo_revo2_primitives.py \
           --export-html /path/to/revo2_primitives_demo.html \
           --export-preview /path/to/revo2_6_primitives_preview.png

Channel order (6-DOF Stark [0..1000]):
  [0] thumb_flex (real hardware hard-clamped <= 500)
  [1] thumb_aux  (opposition / abduction 0..1000)
  [2] index      (0..1000)
  [3] middle     (0..1000)
  [4] ring       (0..1000)
  [5] pinky      (0..1000)
"""

from __future__ import annotations

import argparse
import base64
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import select
import subprocess
import sys
import termios
import time
import tty
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_XML_PATH = REPO_ROOT / "gear_sonic/data/robot_model/model_data/g1/scene_g1_edu_u8.xml"

# Exact MuJoCo Revo2 active joint limits & mimic couplings from g1_29dof_rev_1_0_revo2.xml
UPPER_LIMITS_RAD = np.array([1.04720, 1.55334, 1.41, 1.41, 1.41, 1.41], dtype=np.float64)
MIMIC_RATIO = {
    "thumb": 1.0945,
    "index": 1.131,
    "middle": 1.267,
    "ring": 1.252,
    "pinky": 1.271,
}
RIGHT_ACTIVE_JOINTS = [
    "right_thumb_proximal_joint",
    "right_thumb_metacarpal_joint",
    "right_index_proximal_joint",
    "right_middle_proximal_joint",
    "right_ring_proximal_joint",
    "right_pinky_proximal_joint",
]
LEFT_ACTIVE_JOINTS = [
    "left_thumb_proximal_joint",
    "left_thumb_metacarpal_joint",
    "left_index_proximal_joint",
    "left_middle_proximal_joint",
    "left_ring_proximal_joint",
    "left_pinky_proximal_joint",
]
JOINT_LABELS_CN = [
    ("thumb_flex", "拇指屈伸", 500),
    ("thumb_aux", "拇指对掌", 1000),
    ("index", "食指屈伸", 1000),
    ("middle", "中指屈伸", 1000),
    ("ring", "无名指", 1000),
    ("pinky", "小指屈伸", 1000),
]
FINGER_NAMES_CN = ["拇指", "食指", "中指", "无名指", "小指"]

STAGE_META = [
    ("PRE_SHAPE", "Stage 0 · 预成型张口", "#38bdf8"),
    ("GUARDED_ENCLOSE", "Stage 1 · 门控合围", "#fbbf24"),
    ("FORCE_HOLD", "Stage 2 · 保压提拉+防滑", "#34d399"),
    ("REVERSE_RELEASE", "Stage 3 · 放回逆序释放", "#a78bfa"),
]

# Base showcase arm pose (left arm lowered cleanly out of background, right arm presented forward)
BASE_ARM_POSE: Dict[str, float] = {
    "left_shoulder_pitch_joint": 0.28,
    "left_shoulder_roll_joint": 0.28,
    "left_shoulder_yaw_joint": 0.0,
    "left_elbow_joint": 0.30,
    "right_shoulder_pitch_joint": -0.55,
    "right_shoulder_roll_joint": -0.35,
    "right_shoulder_yaw_joint": -0.25,
    "right_elbow_joint": 0.50,
    "right_wrist_roll_joint": -0.35,
    "right_wrist_pitch_joint": -0.10,
    "right_wrist_yaw_joint": 0.10,
}


@dataclass
class ObjectPart:
    """Single MuJoCo visual geom belonging to the target object.

    If `hang_world_z` is True, `pos_local_m` is treated as world-space offset (dx, dy, dz)
    relative to the first part's world center, with world-vertical orientation (ideal for hanging bags!).
    """
    geom_type: str  # "cylinder", "sphere", "box"
    pos_local_m: Tuple[float, float, float]
    size_m: Tuple[float, float, float]
    euler_local_deg: Tuple[float, float, float]
    rgba: Tuple[float, float, float, float]
    hang_world_z: bool = False


@dataclass
class Waypoint:
    """Single keyframe segment inside a staged atomic primitive."""
    stage_idx: int          # 0=PRE_SHAPE, 1=GUARDED_ENCLOSE, 2=FORCE_HOLD, 3=REVERSE_RELEASE
    sub_code: str           # e.g. "0A", "0B", "1A", "1B", "2A", "2B", "3A", "3B"
    sub_label_cn: str       # Short Chinese sub-step caption
    duration_s: float       # Duration to smoothly interpolate from previous pose
    cmd_1000: List[int]     # Exact real-hardware Stark command [0..1000] (thumb_flex <= 500)
    sim_1000: List[int]     # Visual MuJoCo contact-stopped position around target object
    speed_1000: int         # Motor speed setting (100..600)
    normal_5: List[int]     # Reference 5-finger normal tactile readout (0..100)
    tangential_5: List[int] # Reference 5-finger tangential shear readout (0..60)
    proximity_5: List[int]  # Reference 5-finger capacitive proximity readout (0..100)
    current_ma: int         # Representative active finger motor current (mA)
    event_tag: str = ""     # Live tactile/control event banner when active
    slip_flash: bool = False
    lift_norm: float = 0.0  # 0.0 = object resting on pedestal; 1.0 = lifted cleanly off pedestal!
    attached: bool = False  # True = object moves rigidly with hand (during lift/hold/set-down)
    slip_z_mm: float = 0.0  # Micro-slip downward dip (mm) on slip-reflex beat before recovery


@dataclass
class PrimitiveSpec:
    num: int
    pid: str
    code: str
    name_cn: str
    short_cn: str
    feix_class: str
    objects_cn: str
    accent_hex: str
    current_range_str: str
    key_feature_cn: str
    why_cn: str
    object_label_cn: str
    wrist_override: Dict[str, float]
    cam_params: Dict[str, Any]
    object_parts: List[ObjectPart]
    show_pedestal: bool
    pedestal_radius_m: float
    lift_shoulder_delta_rad: float  # Negative shoulder pitch raises the hand & object cleanly upward!
    waypoints: List[Waypoint]
    stage_summary: List[Tuple[str, str, str]] = field(default_factory=list)


def build_primitive_library() -> List[PrimitiveSpec]:
    """Define the 6 Core Staged Atomic Action Primitives with rich physical objects & lift/place choreography."""
    return [
        # ======================================================================
        # P1: CYLINDER_POWER — 圆柱防推飞包络握 (矿泉水瓶)
        # ======================================================================
        PrimitiveSpec(
            num=1,
            pid="P1",
            code="CYLINDER_POWER",
            name_cn="圆柱防推飞包络握",
            short_cn="防推飞握瓶",
            feix_class="Feix #1/2 · Power Cylinder",
            objects_cn="矿泉水瓶、水杯、圆柱把手",
            accent_hex="#38bdf8",
            current_range_str="320–420 mA (软瓶 180 mA)",
            key_feature_cn="四指先包抄 0.30s → 拇指再延迟锁死 → 稳提离台",
            why_cn=(
                "传统一键握拳时拇指与四指同时运动，拇指横向扫过会把桌面水瓶直接推飞。"
                "P1 在 Stage 0 先张开宽 C 型口 [0,860,0,0,0,0]；Stage 1A 仅驱动四指绕到瓶身后侧兜住，"
                "拇指屈伸严格保持 0（水瓶纹丝不动！）；延迟 0.30s 后 Stage 1B 拇指闭合对压，"
                "Stage 2 稳稳将水瓶提离桌面并展示切向防滑反射，Stage 3 放回桌面后逆序松开绝不刮倒瓶身！"
            ),
            object_label_cn="Ø52 mm 矿泉水瓶 (含瓶盖/标签)",
            wrist_override={
                "right_wrist_roll_joint": 0.48,
                "right_wrist_pitch_joint": -0.05,
                "right_wrist_yaw_joint": 0.12,
            },
            cam_params={"azimuth": -128.0, "elevation": -11.0, "distance": 0.345, "lookat_dz": 0.014},
            object_parts=[
                # Main translucent-crystal water bottle body (axis along palm +y = vertical!)
                ObjectPart("cylinder", (0.041, 0.004, 0.068), (0.0235, 0.060, 0.0), (90.0, 0.0, 0.0), (0.24, 0.76, 0.98, 0.80)),
                # Solid blue middle label wrap
                ObjectPart("cylinder", (0.041, 0.004, 0.068), (0.0242, 0.021, 0.0), (90.0, 0.0, 0.0), (0.05, 0.42, 0.86, 0.96)),
                # Narrow neck
                ObjectPart("cylinder", (0.041, 0.068, 0.068), (0.0135, 0.0085, 0.0), (90.0, 0.0, 0.0), (0.62, 0.88, 0.98, 0.88)),
                # Crisp white bottle cap on top (+y)
                ObjectPart("cylinder", (0.041, 0.080, 0.068), (0.014, 0.008, 0.0), (90.0, 0.0, 0.0), (0.94, 0.97, 1.00, 0.98)),
            ],
            show_pedestal=True,
            pedestal_radius_m=0.056,
            lift_shoulder_delta_rad=-0.12,
            waypoints=[
                Waypoint(0, "0A", "自然张开，水瓶静置桌面", 0.30,
                         [0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0], 450,
                         [0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [5, 10, 10, 8, 5], 35,
                         "水瓶静置托台，手掌准备进入预成型", lift_norm=0.0, attached=False),
                Waypoint(0, "0B", "预成型：拇指对掌张开宽 C 口", 0.55,
                         [0, 860, 0, 0, 0, 0], [0, 860, 0, 0, 0, 0], 420,
                         [0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [24, 36, 38, 34, 28], 55,
                         "Stage 0: 宽 C 型张口套住水瓶外围 (thumb_flex=0)，零横向推力", lift_norm=0.0, attached=False),
                Waypoint(1, "1A", "防推飞：仅四指先行绕后兜住瓶背！", 0.70,
                         [0, 860, 880, 880, 880, 880], [0, 860, 565, 565, 565, 565], 260,
                         [0, 38, 42, 36, 28], [0, 8, 9, 7, 5], [38, 95, 98, 94, 88], 210,
                         "Stage 1A: 四指绕后贴紧瓶背，拇指保持 0 → 水瓶纹丝不动不被推飞！", lift_norm=0.0, attached=False),
                Waypoint(1, "1B", "延迟 0.30s 后：拇指正面闭合锁死", 0.50,
                         [480, 860, 880, 880, 880, 880], [335, 860, 570, 570, 570, 570], 240,
                         [58, 55, 58, 50, 42], [10, 12, 12, 9, 8], [98, 98, 99, 96, 92], 340,
                         "Stage 1B: 瓶身稳固后拇指压实正面，形成五指闭环", lift_norm=0.0, attached=True),
                Waypoint(2, "2A", "电流环保压 (360 mA) + 稳提水瓶离台！", 0.75,
                         [480, 860, 880, 880, 880, 880], [348, 860, 580, 580, 580, 580], 200,
                         [68, 65, 68, 58, 48], [22, 24, 25, 19, 16], [100, 100, 100, 98, 95], 360,
                         "Stage 2A: 恒流 360 mA 稳稳将水瓶提离桌面 (+4 cm)！", lift_norm=1.0, attached=True),
                Waypoint(2, "2B", "切向微滑反射触发 (+60 mA 瞬间刹住)", 0.60,
                         [490, 860, 880, 880, 880, 880], [360, 860, 588, 588, 588, 588], 220,
                         [80, 76, 78, 66, 55], [46, 50, 48, 36, 30], [100, 100, 100, 98, 95], 420,
                         "瓶壁微滑触发切向防滑反射 → 瞬时 +60 mA 刹住防脱手！", slip_flash=True, lift_norm=1.0, attached=True, slip_z_mm=4.5),
                Waypoint(3, "3A", "平稳放回托台 + 拇指率先解锁", 0.65,
                         [0, 860, 880, 880, 880, 880], [0, 860, 555, 555, 555, 555], 340,
                         [4, 24, 26, 20, 15], [2, 6, 6, 4, 3], [42, 85, 88, 82, 75], 110,
                         "Stage 3A: 放稳瓶身后拇指先退 120ms，不勾挂瓶体", lift_norm=0.0, attached=True),
                Waypoint(3, "3B", "四指平滑张开，水瓶直立原地", 0.60,
                         [0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0], 400,
                         [0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [8, 12, 12, 10, 8], 35,
                         "Stage 3B: 逆序释放完成，水瓶原地直立不倾倒", lift_norm=0.0, attached=False),
            ],
            stage_summary=[
                ("Stage 0 预成型", "[0, 860, 0, 0, 0, 0]", "拇指外展张开宽 C 口，零横向碰推"),
                ("Stage 1 合围", "四指→880 (0.3s) → 拇指→480", "四指先兜瓶背，拇指延迟正面夹紧"),
                ("Stage 2 保压提拉", "320–420 mA + 防滑反射", "稳提水瓶离台，微滑自动 +60 mA"),
                ("Stage 3 放回释放", "落台 → 拇指→0 → 四指张开", "逆序脱离不刮倒直立水瓶"),
            ],
        ),

        # ======================================================================
        # P2: SPHERICAL_APPLE — 球形三脚架包络抓 (红苹果)
        # ======================================================================
        PrimitiveSpec(
            num=2,
            pid="P2",
            code="SPHERICAL_APPLE",
            name_cn="球形三脚架包络抓",
            short_cn="稳抓苹果球体",
            feix_class="Feix #11/26 · Power Sphere / Tripod",
            objects_cn="苹果、橙子、光滑球体、小碗",
            accent_hex="#f87171",
            current_range_str="350–450 mA + 高频防滑",
            key_feature_cn="碗状张爪 → 五指球笼深包 → 稳提红苹果",
            why_cn=(
                "光滑红苹果用两指浅捏必滑脱，直接猛握拳又会把苹果从指缝挤出去。"
                "P2 在 Stage 0 预塑为微屈碗状爪 [0,880,120,120,100,80] 贴合球面曲率；"
                "Stage 1 接近觉减速后，食中指深包球体赤道、无名/小指托住底部，0.16s 后拇指强对压锁死球笼，"
                "Stage 2 稳稳将苹果提起并靠高频防滑反射克服果皮低摩擦！"
            ),
            object_label_cn="Ø62 mm 光滑红苹果 (含果蒂/绿叶)",
            wrist_override={
                "right_wrist_roll_joint": -0.35,
                "right_wrist_pitch_joint": -0.10,
                "right_wrist_yaw_joint": 0.10,
            },
            cam_params={"azimuth": -142.0, "elevation": -14.0, "distance": 0.305, "lookat_dz": -0.010},
            object_parts=[
                # Glossy crimson red apple sphere
                ObjectPart("sphere", (0.049, 0.006, 0.086), (0.0305, 0.0305, 0.0305), (0.0, 0.0, 0.0), (0.88, 0.16, 0.16, 0.96)),
                # Brown apple stem (pointing upward toward palm/+z-x)
                ObjectPart("cylinder", (0.036, 0.008, 0.059), (0.0028, 0.010, 0.0), (18.0, 22.0, 0.0), (0.42, 0.25, 0.11, 0.98)),
                # Small fresh green leaf beside stem
                ObjectPart("box", (0.034, 0.020, 0.056), (0.009, 0.005, 0.002), (10.0, 20.0, 25.0), (0.18, 0.72, 0.24, 0.96)),
            ],
            show_pedestal=True,
            pedestal_radius_m=0.058,
            lift_shoulder_delta_rad=-0.12,
            waypoints=[
                Waypoint(0, "0A", "手掌悬停苹果上方，准备张爪", 0.30,
                         [0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0], 450,
                         [0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [6, 12, 14, 10, 8], 35,
                         "红苹果静置桌面，准备进入碗状预成型", lift_norm=0.0, attached=False),
                Waypoint(0, "0B", "碗状预成型：五指张成球笼爪型", 0.55,
                         [0, 880, 120, 120, 100, 80], [0, 880, 120, 120, 100, 80], 400,
                         [0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [34, 48, 52, 44, 38], 65,
                         "Stage 0: 碗状爪型对准苹果，拇指正对食中指间", lift_norm=0.0, attached=False),
                Waypoint(1, "1A", "接近觉减速 + 四指梯度包裹苹果赤道", 0.70,
                         [0, 880, 860, 860, 780, 700], [0, 880, 485, 485, 445, 405], 210,
                         [0, 44, 46, 36, 28], [0, 10, 11, 8, 6], [68, 96, 98, 92, 86], 240,
                         "Stage 1A: 接近觉触发减速 → 四指梯度包覆果面防挤跑", lift_norm=0.0, attached=False),
                Waypoint(1, "1B", "延迟 0.16s 后：拇指 490 强对压锁球笼", 0.50,
                         [490, 880, 860, 860, 780, 700], [425, 880, 505, 505, 460, 420], 220,
                         [66, 62, 65, 52, 42], [14, 14, 15, 11, 9], [99, 99, 99, 96, 92], 370,
                         "Stage 1B: 拇指闭合锁紧苹果赤道，形成五指球形笼", lift_norm=0.0, attached=True),
                Waypoint(2, "2A", "恒力保压 (390 mA) + 稳提红苹果离台！", 0.75,
                         [490, 880, 860, 860, 780, 700], [442, 880, 518, 518, 472, 432], 200,
                         [74, 70, 72, 58, 46], [24, 26, 27, 20, 16], [100, 100, 100, 98, 95], 390,
                         "Stage 2A: 五指正压力均衡包裹，稳稳提起光滑红苹果 (+4 cm)！", lift_norm=1.0, attached=True),
                Waypoint(2, "2B", "果皮微滑高频反射 (+60 mA 瞬时锁定)", 0.60,
                         [500, 880, 860, 860, 780, 700], [460, 880, 528, 528, 482, 442], 240,
                         [85, 81, 83, 67, 53], [48, 52, 50, 38, 30], [100, 100, 100, 98, 96], 450,
                         "光滑果皮切向微滑 → 高频防滑反射增压至 450 mA 绝不滑落！", slip_flash=True, lift_norm=1.0, attached=True, slip_z_mm=4.5),
                Waypoint(3, "3A", "放回桌面 + 拇指先卸压松脱", 0.65,
                         [0, 880, 860, 860, 780, 700], [0, 880, 485, 485, 445, 405], 340,
                         [5, 28, 30, 22, 18], [2, 6, 7, 5, 4], [45, 86, 88, 80, 74], 120,
                         "Stage 3A: 苹果落稳桌面，拇指率先撤离", lift_norm=0.0, attached=True),
                Waypoint(3, "3B", "五指平滑展开释放苹果", 0.60,
                         [0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0], 400,
                         [0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [10, 14, 15, 12, 10], 35,
                         "Stage 3B: 平稳释放完成，苹果停稳不滚落", lift_norm=0.0, attached=False),
            ],
            stage_summary=[
                ("Stage 0 预成型", "[0, 880, 120, 120, 100, 80]", "微屈碗状爪型，匹配苹果曲率"),
                ("Stage 1 合围", "四指梯度包络 → 0.16s 拇指 490", "食中深包赤道，无名小指托底"),
                ("Stage 2 保压提拉", "350–450 mA + 高频防滑", "稳提苹果离台，微滑闭环锁紧"),
                ("Stage 3 放回释放", "轻放落台 → 拇指先退 → 展开", "无撞击不滚落"),
            ],
        ),

        # ======================================================================
        # P3: PRECISION_TRIPOD — 高精度三指对捏 (精密触控笔 / 小零件)
        # ======================================================================
        PrimitiveSpec(
            num=3,
            pid="P3",
            code="PRECISION_TRIPOD",
            name_cn="高精度三指对捏",
            short_cn="精密三指对捏",
            feix_class="Feix #14 · Tripod Precision Pinch",
            objects_cn="笔、小积木、U盘、旋钮、精细零件",
            accent_hex="#fbbf24",
            current_range_str="120–220 mA (轻接触即锁)",
            key_feature_cn="拇/食/中三爪精准夹笔，无名/小指自然避让",
            why_cn=(
                "抓取笔、U盘或精细积木时不需要五指全握，无名指与小指下垂反而遮挡视觉或碰倒周围小件。"
                "P3 让无名/小指轻度避让 (180)，仅驱动拇指 + 食指 + 中指同步低速对向靠拢，"
                "法向接触刚越过阈值 (>12) 即刻锁位并切入 165 mA 轻柔电流，稳稳提起精密笔身！"
            ),
            object_label_cn="Ø14 mm 金属精密笔 (含笔尖/笔帽)",
            wrist_override={
                "right_wrist_roll_joint": -0.22,
                "right_wrist_pitch_joint": -0.08,
                "right_wrist_yaw_joint": 0.12,
            },
            cam_params={"azimuth": -146.0, "elevation": -14.0, "distance": 0.305, "lookat_dz": -0.018},
            object_parts=[
                # Golden metallic pen barrel held squarely between thumb, index & middle tips
                ObjectPart("cylinder", (0.056, 0.014, 0.088), (0.0072, 0.044, 0.0), (90.0, 0.0, 12.0), (0.96, 0.72, 0.16, 0.96)),
                # Dark knurled grip band right at the contact zone
                ObjectPart("cylinder", (0.056, 0.014, 0.088), (0.0076, 0.014, 0.0), (90.0, 0.0, 12.0), (0.16, 0.20, 0.28, 0.98)),
                # Fine silver pen tip at one end
                ObjectPart("cylinder", (0.066, -0.036, 0.088), (0.0035, 0.010, 0.0), (90.0, 0.0, 12.0), (0.88, 0.91, 0.96, 0.98)),
            ],
            show_pedestal=True,
            pedestal_radius_m=0.052,
            lift_shoulder_delta_rad=-0.11,
            waypoints=[
                Waypoint(0, "0A", "初始自然展开，精密笔静置桌面", 0.30,
                         [0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0], 450,
                         [0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [5, 8, 8, 2, 2], 30,
                         "精密笔静置桌面，准备进入三指对捏", lift_norm=0.0, attached=False),
                Waypoint(0, "0B", "三指预成型：拇指正对食中，无名小指让位", 0.55,
                         [0, 840, 0, 0, 180, 180], [0, 840, 0, 0, 180, 180], 380,
                         [0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [28, 36, 34, 4, 2], 50,
                         "Stage 0: 拇指对准食中指，无名/小指保持避让不挡视野", lift_norm=0.0, attached=False),
                Waypoint(1, "1A", "三指低速同步逼近（接近觉引导）", 0.65,
                         [240, 840, 380, 380, 180, 180], [310, 840, 320, 320, 180, 180], 150,
                         [0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [72, 78, 74, 5, 2], 85,
                         "Stage 1A: 接近觉检测笔杆 <10mm → 速度降至 150 精细靠近", lift_norm=0.0, attached=False),
                Waypoint(1, "1B", "轻法向接触 (>12) 立即停机锁位", 0.55,
                         [460, 840, 720, 720, 180, 180], [585, 840, 535, 535, 180, 180], 130,
                         [28, 26, 25, 0, 0], [5, 5, 4, 0, 0], [98, 98, 97, 5, 2], 145,
                         "Stage 1B: 拇/食/中三指同时触达笔杆 → 即刻锁止无偏推！", lift_norm=0.0, attached=True),
                Waypoint(2, "2A", "低电流稳捏 (165 mA) + 精准提笔离台！", 0.85,
                         [460, 840, 720, 720, 180, 180], [600, 840, 545, 545, 180, 180], 120,
                         [38, 36, 35, 0, 0], [10, 9, 9, 0, 0], [100, 100, 99, 5, 2], 165,
                         "Stage 2: 三爪卡盘 165 mA 精准提起金属笔 (+3.8 cm)，姿态稳定", lift_norm=1.0, attached=True),
                Waypoint(3, "3A", "平稳放回托台 + 三指同步微开脱离", 0.65,
                         [120, 840, 180, 180, 180, 180], [140, 840, 180, 180, 180, 180], 260,
                         [0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [32, 34, 30, 4, 2], 55,
                         "Stage 3A: 落台后三指对称撤力，精密零件原地不偏位", lift_norm=0.0, attached=True),
                Waypoint(3, "3B", "回归自然全张开", 0.55,
                         [0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0], 380,
                         [0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [6, 8, 8, 4, 2], 30,
                         "Stage 3B: 精密放置完成", lift_norm=0.0, attached=False),
            ],
            stage_summary=[
                ("Stage 0 预成型", "[0, 840, 0, 0, 180, 180]", "拇指对准食中，无名/小指避让"),
                ("Stage 1 合围", "三指低速同步靠近 (130)", "法向接触 >12 立即锁位防捏偏"),
                ("Stage 2 保压提拉", "轻电流 120–220 mA 稳捏", "三爪精准提笔，高重复定位精度"),
                ("Stage 3 放回释放", "轻放落台 → 三指对称微开", "零侧向偏推，放置精准"),
            ],
        ),

        # ======================================================================
        # P4: LATERAL_KEY — 侧捏 / 抽薄件 (门禁卡 / 钥匙)
        # ======================================================================
        PrimitiveSpec(
            num=4,
            pid="P4",
            code="LATERAL_KEY",
            name_cn="侧捏 / 抽薄件",
            short_cn="侧捏卡片钥匙",
            feix_class="Feix #16 · Lateral Key Pinch",
            objects_cn="门禁卡、钥匙、袋口边缘、拉链头",
            accent_hex="#2dd4bf",
            current_range_str="拇指 250–380 mA，四指刚性托台",
            key_feature_cn="四指先蜷曲搭托台 → 仅拇指压实门禁卡 → 抽离",
            why_cn=(
                "捏取 2mm 门禁卡、钥匙或拉链头时，指尖对指尖接触面积太小容易打滑翻滚。"
                "P4 先在 Stage 0 将四指卷曲锁成刚性托台 [0,260,780,820,840,840]，拇指高抬避让；"
                "Stage 1 保持拇指侧位 (300) 仅垂直下压，把薄卡片牢牢压死在食指桡侧面上，"
                "Stage 2 以 340 mA 强剪切力稳稳抽出并提起卡片！"
            ),
            object_label_cn="2 mm 门禁卡 (含磁条/金色芯片)",
            wrist_override={
                "right_wrist_roll_joint": 0.22,
                "right_wrist_pitch_joint": -0.05,
                "right_wrist_yaw_joint": 0.14,
            },
            cam_params={"azimuth": -125.0, "elevation": -18.0, "distance": 0.285, "lookat_dz": -0.005},
            object_parts=[
                # Crisp teal-mint PVC access card resting flat across the radial side of the curled index finger
                ObjectPart("box", (0.034, 0.032, 0.095), (0.028, 0.0018, 0.042), (0.0, 0.0, -8.0), (0.12, 0.84, 0.72, 0.96)),
                # Dark magnetic stripe along one edge
                ObjectPart("box", (0.050, 0.0342, 0.095), (0.006, 0.0005, 0.041), (0.0, 0.0, -8.0), (0.10, 0.14, 0.22, 0.98)),
                # Gold smart IC chip pad
                ObjectPart("box", (0.025, 0.0342, 0.114), (0.0065, 0.0006, 0.0075), (0.0, 0.0, -8.0), (0.96, 0.78, 0.22, 0.98)),
            ],
            show_pedestal=True,
            pedestal_radius_m=0.052,
            lift_shoulder_delta_rad=-0.11,
            waypoints=[
                Waypoint(0, "0A", "初始全张开，准备搭建侧捏托台", 0.30,
                         [0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0], 450,
                         [0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [5, 5, 4, 3, 2], 30,
                         "门禁卡就位，准备用四指搭建刚性托台", lift_norm=0.0, attached=False),
                Waypoint(0, "0B", "预成型：四指先蜷曲搭成托台，拇指高抬", 0.70,
                         [0, 260, 780, 820, 840, 840], [0, 260, 780, 820, 840, 840], 380,
                         [0, 10, 4, 2, 2], [0, 2, 1, 0, 0], [20, 68, 12, 8, 6], 160,
                         "Stage 0: 四指先锁成刚性托台托住卡片底面，拇指高抬让位", lift_norm=0.0, attached=False),
                Waypoint(1, "1A", "仅驱动拇指屈伸自上而下压向卡片", 0.60,
                         [300, 300, 780, 820, 840, 840], [560, 300, 780, 820, 840, 840], 200,
                         [14, 20, 4, 2, 2], [3, 4, 1, 0, 0], [78, 86, 14, 8, 6], 210,
                         "Stage 1A: 保持 thumb_aux=300 侧位，仅拇指垂直下压接触卡面", lift_norm=0.0, attached=False),
                Waypoint(1, "1B", "拇指压实门禁卡至食指侧壁", 0.45,
                         [480, 300, 780, 820, 840, 840], [835, 300, 780, 820, 840, 840], 180,
                         [64, 52, 8, 4, 2], [12, 10, 2, 1, 0], [100, 96, 15, 8, 6], 310,
                         "Stage 1B: 拇指指腹与食指侧壁大面积夹实门禁卡", lift_norm=0.0, attached=True),
                Waypoint(2, "2A", "强剪切侧捏 (340 mA) + 稳抽提起卡片！", 0.85,
                         [480, 300, 780, 820, 840, 840], [855, 300, 780, 820, 840, 840], 180,
                         [76, 62, 10, 5, 3], [38, 30, 4, 2, 1], [100, 98, 16, 8, 6], 340,
                         "Stage 2: 四指刚性锁台 + 拇指 340 mA 强压，稳稳抽出薄卡 (+3.8 cm)！", lift_norm=1.0, attached=True),
                Waypoint(3, "3A", "放回原位 + 先抬高拇指释放卡片", 0.65,
                         [0, 260, 780, 820, 840, 840], [0, 260, 780, 820, 840, 840], 340,
                         [0, 10, 4, 2, 2], [0, 2, 1, 0, 0], [22, 60, 12, 8, 6], 110,
                         "Stage 3A: 放回后先抬离拇指，卡片稳留托台不弹飞", lift_norm=0.0, attached=True),
                Waypoint(3, "3B", "四指展开回归自然待机", 0.55,
                         [0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0], 400,
                         [0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [6, 8, 6, 4, 2], 30,
                         "Stage 3B: 侧捏释放完成", lift_norm=0.0, attached=False),
            ],
            stage_summary=[
                ("Stage 0 预成型", "[0, 260, 780, 820, 840, 840]", "四指先卷成刚性托台，拇指高抬"),
                ("Stage 1 合围", "仅 thumb_flex→480 下压", "保持侧位垂直压紧门禁卡"),
                ("Stage 2 保压提拉", "拇指 250–380 mA，四指锁台", "强抗剪切抽拉，稳提薄卡"),
                ("Stage 3 放回释放", "放回 → 先抬拇指 → 展四指", "薄件平稳脱离不弹飞"),
            ],
        ),

        # ======================================================================
        # P5: HOOK_CARRY — 四指钩提承重 (手提袋 / 购物篮提手)
        # ======================================================================
        PrimitiveSpec(
            num=5,
            pid="P5",
            code="HOOK_CARRY",
            name_cn="四指钩提承重",
            short_cn="四指钩提重物",
            feix_class="Feix #31 · Hook / Suitcase Carry",
            objects_cn="手提袋提手、购物篮、抽屉拉手",
            accent_hex="#a78bfa",
            current_range_str="450 mA 高保压 + 承重监控",
            key_feature_cn="拇指全程让位不干涉 → 四指 90° 锁钩提包！",
            why_cn=(
                "拎手提袋、购物篮或拉抽屉时，拇指若强行内扣反而会卡住提手或顶开袋带。"
                "P5 让拇指全程留在掌侧自然让位 [0, 0]，四指先预弯成 200 浅钩盲探套入提手横杆，"
                "Stage 1 平滑收紧成 90° 骨骼承重钩 [680×4]，Stage 2 以 450 mA 高电流将整个手提袋稳稳拎起！"
            ),
            object_label_cn="手提袋提手 + 承重袋体",
            wrist_override={
                "right_wrist_roll_joint": -0.58,
                "right_wrist_pitch_joint": -0.18,
                "right_wrist_yaw_joint": 0.08,
            },
            cam_params={"azimuth": -134.0, "elevation": -10.0, "distance": 0.345, "lookat_dz": -0.042},
            object_parts=[
                # Horizontal handle bar cradled inside the 4 curled fingers
                ObjectPart("cylinder", (0.029, 0.000, 0.092), (0.009, 0.052, 0.0), (90.0, 0.0, 0.0), (0.72, 0.50, 0.99, 0.98)),
                # Two sleek vertical side straps hanging straight down (-Z in world!)
                ObjectPart("cylinder", (0.030,  0.024, -0.026), (0.0042, 0.026, 0.0), (0.0, 0.0, 0.0), (0.52, 0.34, 0.88, 0.96), hang_world_z=True),
                ObjectPart("cylinder", (-0.030, -0.024, -0.026), (0.0042, 0.026, 0.0), (0.0, 0.0, 0.0), (0.52, 0.34, 0.88, 0.96), hang_world_z=True),
                # Sleek upright tote bag body hanging strictly vertically below the handle!
                ObjectPart("box", (0.000, 0.000, -0.078), (0.046, 0.022, 0.036), (0.0, 0.0, 38.0), (0.40, 0.26, 0.76, 0.95), hang_world_z=True),
                # Bright top trim collar on the tote bag for crisp visual detail
                ObjectPart("box", (0.000, 0.000, -0.043), (0.047, 0.023, 0.004), (0.0, 0.0, 38.0), (0.82, 0.72, 1.00, 0.98), hang_world_z=True),
            ],
            show_pedestal=True,
            pedestal_radius_m=0.062,
            lift_shoulder_delta_rad=-0.14,
            waypoints=[
                Waypoint(0, "0A", "手掌伸近提手，拇指掌侧让位", 0.30,
                         [0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0], 450,
                         [0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [2, 14, 16, 14, 12], 30,
                         "手提袋提手就位，拇指全程让位不干涉", lift_norm=0.0, attached=False),
                Waypoint(0, "0B", "预成型：拇指保持 [0,0]，四指微弯 200 预钩", 0.55,
                         [0, 0, 200, 200, 200, 200], [0, 0, 200, 200, 200, 200], 400,
                         [0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [2, 48, 52, 48, 42], 65,
                         "Stage 0: 四指预弯成浅钩套入提手横杆，拇指完全避让", lift_norm=0.0, attached=False),
                Waypoint(1, "1A", "四指同步卷曲 90° 勾紧提手横杆", 0.70,
                         [0, 0, 680, 680, 680, 680], [0, 0, 620, 620, 620, 620], 260,
                         [0, 48, 54, 50, 40], [0, 18, 20, 18, 14], [4, 96, 98, 96, 92], 320,
                         "Stage 1: 四指收紧形成 90° 承重钩，牢牢包住提手", lift_norm=0.0, attached=True),
                Waypoint(2, "2A", "450 mA 高电流承重 + 稳稳拎起手提袋！", 0.90,
                         [0, 0, 680, 680, 680, 680], [0, 0, 645, 645, 645, 645], 220,
                         [0, 78, 84, 80, 64], [0, 42, 46, 42, 34], [4, 100, 100, 99, 96], 450,
                         "Stage 2: 450 mA 承重锁钩拎起整个手提袋 (+4.5 cm)，剪切负载均衡！", lift_norm=1.0, attached=True),
                Waypoint(3, "3A", "平稳落袋卸荷 → 四指放直脱钩", 0.70,
                         [0, 0, 200, 200, 200, 200], [0, 0, 200, 200, 200, 200], 320,
                         [0, 10, 12, 10, 8], [0, 4, 4, 4, 3], [2, 45, 48, 44, 38], 90,
                         "Stage 3A: 监测到重力剪切归零 → 四指平缓松钩", lift_norm=0.0, attached=True),
                Waypoint(3, "3B", "完全展开退出提手", 0.55,
                         [0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0], 380,
                         [0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [2, 10, 12, 10, 8], 30,
                         "Stage 3B: 安全退出提手完成", lift_norm=0.0, attached=False),
            ],
            stage_summary=[
                ("Stage 0 预成型", "[0, 0, 200, 200, 200, 200]", "拇指让位，四指浅钩套入提手"),
                ("Stage 1 合围", "四指平滑收至 680 (90° 钩)", "均匀包裹承重横杆"),
                ("Stage 2 保压提拉", "450 mA 高电流拎起袋体", "纯骨骼弯钩承重，监控剪切载荷"),
                ("Stage 3 落袋释放", "落袋卸荷 → 四指伸直脱钩", "平稳脱钩不勾挂袋带"),
            ],
        ),

        # ======================================================================
        # P6: SOFT_ADAPTIVE — 刚度自适应柔顺抓 (易变形薄纸杯)
        # ======================================================================
        PrimitiveSpec(
            num=6,
            pid="P6",
            code="SOFT_ADAPTIVE",
            name_cn="刚度自适应柔顺抓",
            short_cn="柔顺抓纸杯/蛋",
            feix_class="BrainCo Official · Stiffness-Adaptive",
            objects_cn="空纸杯、鸡蛋、软面包、草莓、未知软硬物体",
            accent_hex="#f472b6",
            current_range_str="极软 80 mA / 中等 300 mA / 硬物 480 mA",
            key_feature_cn="低速轻触采集 20 帧斜率 → 自动锁 80 mA 零捏瘪提杯",
            why_cn=(
                "用固定高电流抓空纸杯或鸡蛋会瞬间捏瘪捏碎；用固定低电流又提不起重物。"
                "P6 融合强脑官方刚度识别逻辑：Stage 1 以极低速 (speed=120) 轻触杯壁并采集 20 帧"
                "法向力-位移斜率 (dF/dq)，自动识别为【极软薄纸杯】，随即在 Stage 2 锁定 80 mA 轻柔电流将纸杯稳稳提离桌面，杯壁零变形！"
            ),
            object_label_cn="Ø56 mm 易变形薄纸杯 (含杯口卷边/隔热套)",
            wrist_override={
                "right_wrist_roll_joint": 0.46,
                "right_wrist_pitch_joint": -0.05,
                "right_wrist_yaw_joint": 0.12,
            },
            cam_params={"azimuth": -128.0, "elevation": -11.0, "distance": 0.345, "lookat_dz": 0.012},
            object_parts=[
                # Soft cream-white paper cup body
                ObjectPart("cylinder", (0.044, 0.004, 0.072), (0.0265, 0.045, 0.0), (90.0, 0.0, 0.0), (0.96, 0.91, 0.84, 0.96)),
                # Rich coral-rose corrugated heat sleeve around grip middle
                ObjectPart("cylinder", (0.044, 0.002, 0.072), (0.0273, 0.019, 0.0), (90.0, 0.0, 0.0), (0.86, 0.32, 0.52, 0.98)),
                # Rolled white paper lip at cup rim (+y)
                ObjectPart("cylinder", (0.044, 0.050, 0.072), (0.0285, 0.0035, 0.0), (90.0, 0.0, 0.0), (1.00, 1.00, 1.00, 0.98)),
            ],
            show_pedestal=True,
            pedestal_radius_m=0.056,
            lift_shoulder_delta_rad=-0.12,
            waypoints=[
                Waypoint(0, "0A", "自然张开，薄纸杯静置托台", 0.30,
                         [0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0], 420,
                         [0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [6, 10, 10, 8, 6], 30,
                         "薄纸杯静置桌面，准备柔顺接近", lift_norm=0.0, attached=False),
                Waypoint(0, "0B", "宽 C 口预成型：预留充足缓冲间隙", 0.55,
                         [0, 860, 0, 0, 0, 0], [0, 860, 0, 0, 0, 0], 360,
                         [0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [26, 38, 40, 35, 28], 50,
                         "Stage 0: 宽 C 口居中对准薄纸杯，电容接近觉待命", lift_norm=0.0, attached=False),
                Waypoint(1, "1A", "超低速柔顺逼近 (speed=120) 接近觉护航", 0.75,
                         [160, 860, 320, 320, 290, 260], [165, 860, 310, 310, 290, 270], 120,
                         [0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [74, 80, 82, 76, 70], 62,
                         "Stage 1A: 接近觉预警 → 超低速 120 轻柔逼近脆弱杯壁", lift_norm=0.0, attached=False),
                Waypoint(1, "1B", "轻触瞬间采集 20 帧 dF/dq 刚度探测", 0.70,
                         [340, 860, 560, 560, 520, 480], [248, 860, 455, 455, 435, 415], 110,
                         [14, 13, 14, 11, 9], [2, 2, 2, 2, 1], [98, 98, 99, 96, 94], 78,
                         "Stage 1B: 20 帧法向斜率分析 → 判定为【极软物体(薄纸杯)】！", lift_norm=0.0, attached=True),
                Waypoint(2, "2A", "自动锁 80 mA 轻柔提杯离台（零捏瘪！）", 0.85,
                         [340, 860, 560, 560, 520, 480], [258, 860, 465, 465, 445, 425], 100,
                         [18, 17, 18, 15, 12], [7, 7, 8, 6, 5], [100, 100, 100, 98, 96], 82,
                         "Stage 2A: 锁定极软档 82 mA 将纸杯稳稳提离桌面 (+4 cm)，杯壁零变形！", lift_norm=1.0, attached=True),
                Waypoint(2, "2B", "微幅防滑补偿 (+18 mA 柔顺微调)", 0.55,
                         [355, 860, 570, 570, 530, 490], [266, 860, 470, 470, 450, 430], 100,
                         [22, 21, 22, 18, 15], [16, 17, 18, 13, 10], [100, 100, 100, 98, 96], 100,
                         "轻微下滑 → 柔顺档仅增补 +18 mA (100 mA)，兼顾防滑与绝不捏碎！", slip_flash=True, lift_norm=1.0, attached=True, slip_z_mm=3.0),
                Waypoint(3, "3A", "轻放纸杯回托台 + 同步慢速卸压", 0.65,
                         [0, 860, 120, 120, 100, 100], [0, 860, 120, 120, 100, 100], 220,
                         [0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [36, 42, 44, 38, 32], 45,
                         "Stage 3A: 放回桌面后五指同步轻柔撤离，纸杯不粘手不倾倒", lift_norm=0.0, attached=True),
                Waypoint(3, "3B", "回归自然全张开", 0.55,
                         [0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0], 360,
                         [0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [6, 10, 10, 8, 6], 30,
                         "Stage 3B: 柔顺释放完成，纸杯完好如初", lift_norm=0.0, attached=False),
            ],
            stage_summary=[
                ("Stage 0 预成型", "[0, 860, 0, 0, 0, 0]", "宽 C 口对准，接近觉待命"),
                ("Stage 1 合围探测", "低速 120 轻触 + 20 帧斜率探测", "自动识别 极软/中等/硬物 刚度"),
                ("Stage 2 柔顺提杯", "分档锁流 (纸杯 80 mA 零变形)", "稳提离台 + 微幅防滑不捏瘪"),
                ("Stage 3 放回释放", "落台 → 同步慢速卸压脱离", "防止轻质纸杯粘附带倒"),
            ],
        ),
    ]


# ==============================================================================
# Trajectory Interpolation & Kinematics Utilities
# ==============================================================================
def cosine_ease(u: float) -> float:
    u = max(0.0, min(1.0, float(u)))
    return 0.5 * (1.0 - math.cos(math.pi * u))


def euler_xyz_to_rotmat(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    rx, ry, rz = math.radians(rx_deg), math.radians(ry_deg), math.radians(rz_deg)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    return Rz @ Ry @ Rx


def _interp_waypoint_pair(t_s: float, wp_a: Waypoint, wp_b: Waypoint, alpha: float) -> Dict[str, Any]:
    e = cosine_ease(alpha)
    cmd = [int(round((1 - e) * a + e * b)) for a, b in zip(wp_a.cmd_1000, wp_b.cmd_1000)]
    sim = [int(round((1 - e) * a + e * b)) for a, b in zip(wp_a.sim_1000, wp_b.sim_1000)]
    n5 = [int(round((1 - e) * a + e * b)) for a, b in zip(wp_a.normal_5, wp_b.normal_5)]
    t5 = [int(round((1 - e) * a + e * b)) for a, b in zip(wp_a.tangential_5, wp_b.tangential_5)]
    p5 = [int(round((1 - e) * a + e * b)) for a, b in zip(wp_a.proximity_5, wp_b.proximity_5)]
    cur_ma = int(round((1 - e) * wp_a.current_ma + e * wp_b.current_ma))
    lift_norm = (1 - e) * wp_a.lift_norm + e * wp_b.lift_norm
    # Micro-slip pulse peaks in the middle of the slip_flash segment, then catches cleanly
    if wp_b.slip_z_mm > 0.0:
        slip_pulse = math.sin(math.pi * min(1.0, alpha * 1.15))
        slip_z_mm = wp_b.slip_z_mm * max(0.0, slip_pulse)
    else:
        slip_z_mm = (1 - e) * wp_a.slip_z_mm
    attached = bool(wp_a.attached or (wp_b.attached and alpha >= 0.45)) if (wp_a.lift_norm > 0.01 or wp_b.lift_norm > 0.01) else bool(wp_b.attached)
    return {
        "t": round(t_s, 3),
        "stage_idx": wp_b.stage_idx,
        "sub_code": wp_b.sub_code,
        "sub_label_cn": wp_b.sub_label_cn,
        "cmd_1000": cmd,
        "sim_1000": sim,
        "speed_1000": wp_b.speed_1000,
        "normal_5": n5,
        "tangential_5": t5,
        "proximity_5": p5,
        "current_ma": cur_ma,
        "event_tag": wp_b.event_tag,
        "slip_flash": bool(wp_b.slip_flash and alpha >= 0.25),
        "lift_norm": round(lift_norm, 4),
        "attached": attached,
        "slip_z_mm": round(slip_z_mm, 3),
    }


def sample_primitive_timeline(spec: PrimitiveSpec, fps: float = 12.0) -> List[Dict[str, Any]]:
    """Sample a PrimitiveSpec into evenly spaced frames across all 4 stages."""
    frames: List[Dict[str, Any]] = []
    wps = spec.waypoints
    t_acc = 0.0
    prev = wps[0]
    frames.append(_interp_waypoint_pair(0.0, prev, prev, 1.0))
    for idx in range(1, len(wps)):
        wp = wps[idx]
        n_steps = max(2, int(round(wp.duration_s * fps)))
        for k in range(1, n_steps + 1):
            alpha = k / n_steps
            t_cur = t_acc + wp.duration_s * alpha
            frames.append(_interp_waypoint_pair(t_cur, prev, wp, alpha))
        t_acc += wp.duration_s
        prev = wp
    return frames


def interpolate_at_time(spec: PrimitiveSpec, t_s: float) -> Dict[str, Any]:
    """Continuous interpolation of a PrimitiveSpec at arbitrary time t_s (for 60 FPS live sim)."""
    wps = spec.waypoints
    total_dur = sum(w.duration_s for w in wps[1:])
    t_clamped = 0.0 if total_dur <= 1e-6 else max(0.0, min(total_dur, t_s))

    t_cursor = 0.0
    prev = wps[0]
    for wp in wps[1:]:
        if t_clamped <= t_cursor + wp.duration_s + 1e-9:
            alpha = (t_clamped - t_cursor) / max(wp.duration_s, 1e-6)
            out = _interp_waypoint_pair(t_clamped, prev, wp, alpha)
            out["total_t"] = total_dur
            out["done"] = False
            return out
        t_cursor += wp.duration_s
        prev = wp

    last = wps[-1]
    out = _interp_waypoint_pair(total_dur, last, last, 1.0)
    out["total_t"] = total_dur
    out["done"] = True
    return out


# ==============================================================================
# MuJoCo Kinematic Showcase Rig (Silver-Grey G1 EDU U8 + Revo2 + Physical Objects)
# ==============================================================================
class MuJoCoRevo2Showcase:
    def __init__(self, xml_path: Path = DEFAULT_XML_PATH):
        import mujoco

        self.mj = mujoco
        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.data = mujoco.MjData(self.model)

        self.arm_qadr: Dict[str, int] = {}
        for jname in BASE_ARM_POSE:
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jname)
            self.arm_qadr[jname] = int(self.model.jnt_qposadr[jid])

        self.right_active_qadr = [
            int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jn)])
            for jn in RIGHT_ACTIVE_JOINTS
        ]
        self.right_mimic_qadr = {
            f: int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"right_{f}_distal_joint")])
            for f in MIMIC_RATIO
        }
        self.left_active_qadr = [
            int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jn)])
            for jn in LEFT_ACTIVE_JOINTS
        ]
        self.left_mimic_qadr = {
            f: int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"left_{f}_distal_joint")])
            for f in MIMIC_RATIO
        }

        self.right_base_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "right_base_link")
        self.right_wrist_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_yaw_link")
        self.right_mid_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "right_middle_proximal_link")
        self.current_arm_pose = dict(BASE_ARM_POSE)

    def apply_pose(
        self,
        right_6dof_1000: Sequence[float],
        arm_pose: Optional[Dict[str, float]] = None,
        left_6dof_1000: Sequence[float] = (0, 0, 0, 0, 0, 0),
    ) -> None:
        mj = self.mj
        self.data.qpos[:] = 0.0
        self.data.qvel[:] = 0.0
        self.data.qpos[2] = 0.793
        self.data.qpos[3] = 1.0

        pose_map = arm_pose if arm_pose is not None else self.current_arm_pose
        for jname, qadr in self.arm_qadr.items():
            self.data.qpos[qadr] = float(pose_map.get(jname, BASE_ARM_POSE[jname]))

        r_rad = np.clip(np.asarray(right_6dof_1000, dtype=np.float64) / 1000.0, 0.0, 1.0) * UPPER_LIMITS_RAD
        for i, qadr in enumerate(self.right_active_qadr):
            self.data.qpos[qadr] = r_rad[i]
        for f, idx in (("thumb", 0), ("index", 2), ("middle", 3), ("ring", 4), ("pinky", 5)):
            self.data.qpos[self.right_mimic_qadr[f]] = r_rad[idx] * MIMIC_RATIO[f]

        l_rad = np.clip(np.asarray(left_6dof_1000, dtype=np.float64) / 1000.0, 0.0, 1.0) * UPPER_LIMITS_RAD
        for i, qadr in enumerate(self.left_active_qadr):
            self.data.qpos[qadr] = l_rad[i]
        for f, idx in (("thumb", 0), ("index", 2), ("middle", 3), ("ring", 4), ("pinky", 5)):
            self.data.qpos[self.left_mimic_qadr[f]] = l_rad[idx] * MIMIC_RATIO[f]

        mj.mj_forward(self.model, self.data)

    def hand_lookat(self, dz: float = -0.010) -> np.ndarray:
        w = self.data.xpos[self.right_wrist_bid]
        mp = self.data.xpos[self.right_mid_bid]
        return 0.22 * w + 0.78 * mp + np.array([0.0, 0.0, dz], dtype=np.float64)

    def compute_resting_anchor(self, spec: PrimitiveSpec) -> Dict[str, Any]:
        """Compute exact resting world frame of right_base_link & object bottom Z for pedestal placement."""
        rest_arm = dict(BASE_ARM_POSE)
        rest_arm.update(spec.wrist_override)
        self.apply_pose([0, 0, 0, 0, 0, 0], arm_pose=rest_arm)
        p0 = self.data.xpos[self.right_base_bid].copy()
        R0 = self.data.xmat[self.right_base_bid].reshape(3, 3).copy()
        lookat0 = self.hand_lookat(spec.cam_params.get("lookat_dz", -0.010)).copy()

        # Estimate world-space lowest point (min Z) and XY center of the resting target object
        min_z = 999.0
        xy_acc = np.zeros(2, dtype=np.float64)
        first_part_w = p0 + R0 @ np.asarray(spec.object_parts[0].pos_local_m, dtype=np.float64)
        for part in spec.object_parts:
            if part.hang_world_z:
                pw = first_part_w + np.asarray(part.pos_local_m, dtype=np.float64)
                Rw = euler_xyz_to_rotmat(*part.euler_local_deg)
            else:
                pw = p0 + R0 @ np.asarray(part.pos_local_m, dtype=np.float64)
                Rw = R0 @ euler_xyz_to_rotmat(*part.euler_local_deg)
            xy_acc += pw[:2]
            if part.geom_type == "sphere":
                z_ext = part.size_m[0]
            elif part.geom_type == "cylinder":
                r, h = part.size_m[0], part.size_m[1]
                uz = abs(Rw[2, 2])
                z_ext = h * uz + r * math.sqrt(max(0.0, 1.0 - uz * uz))
            else:  # box
                s = np.asarray(part.size_m, dtype=np.float64)
                z_ext = float(np.sum(np.abs(Rw[2, :]) * s))
            min_z = min(min_z, float(pw[2] - z_ext))

        center_xy = xy_acc / max(1, len(spec.object_parts))
        return {
            "p0": p0,
            "R0": R0,
            "lookat0": lookat0,
            "pedestal_pos": np.array([center_xy[0], center_xy[1], min_z - 0.006], dtype=np.float64),
        }

    def inject_object_and_pedestal(
        self,
        scene: Any,
        spec: PrimitiveSpec,
        anchor: Dict[str, Any],
        attached: bool,
        slip_z_mm: float = 0.0,
        slip_flash: bool = False,
    ) -> None:
        """Render the solid physical target object + resting dark-slate tabletop pedestal."""
        mj = self.mj
        type_map = {
            "cylinder": mj.mjtGeom.mjGEOM_CYLINDER,
            "sphere": mj.mjtGeom.mjGEOM_SPHERE,
            "box": mj.mjtGeom.mjGEOM_BOX,
        }

        # 1. Fixed tabletop pedestal (stays stationary in world so Stage 2 lift air-gap is crystal clear!)
        if spec.show_pedestal and scene.ngeom + 2 < scene.maxgeom:
            ped_p = anchor["pedestal_pos"]
            eye3 = np.eye(3, dtype=np.float64).reshape(9)
            # Sleek slate circular coaster top
            mj.mjv_initGeom(
                scene.geoms[scene.ngeom],
                int(mj.mjtGeom.mjGEOM_CYLINDER),
                np.array([spec.pedestal_radius_m, 0.006, 0.0], dtype=np.float64),
                ped_p,
                eye3,
                np.array([0.22, 0.27, 0.36, 0.94], dtype=np.float32),
            )
            scene.ngeom += 1
            # Subtle bright rim ring below coaster for depth contrast
            mj.mjv_initGeom(
                scene.geoms[scene.ngeom],
                int(mj.mjtGeom.mjGEOM_CYLINDER),
                np.array([spec.pedestal_radius_m + 0.003, 0.002, 0.0], dtype=np.float64),
                ped_p - np.array([0.0, 0.0, 0.005], dtype=np.float64),
                eye3,
                np.array([0.35, 0.56, 0.78, 0.55], dtype=np.float32),
            )
            scene.ngeom += 1

        # 2. Target object (stationary on pedestal in Stage 0/1, lifted rigidly with hand in Stage 2!)
        if attached:
            p_ref = self.data.xpos[self.right_base_bid].copy()
            R_ref = self.data.xmat[self.right_base_bid].reshape(3, 3).copy()
            if slip_z_mm > 0.0:
                p_ref[2] -= slip_z_mm * 0.001
        else:
            p_ref = anchor["p0"]
            R_ref = anchor["R0"]

        first_part_w = p_ref + R_ref @ np.asarray(spec.object_parts[0].pos_local_m, dtype=np.float64)
        for part in spec.object_parts:
            if scene.ngeom >= scene.maxgeom:
                break
            if part.hang_world_z:
                pos_w = first_part_w + np.asarray(part.pos_local_m, dtype=np.float64)
                R_w = euler_xyz_to_rotmat(*part.euler_local_deg).reshape(9)
            else:
                pos_w = p_ref + R_ref @ np.asarray(part.pos_local_m, dtype=np.float64)
                R_w = (R_ref @ euler_xyz_to_rotmat(*part.euler_local_deg)).reshape(9)
            rgba = np.array(part.rgba, dtype=np.float32)
            if slip_flash:
                # Subtle bright highlight tint on slip reflex frame
                rgba[0] = min(1.0, rgba[0] + 0.14)
            mj.mjv_initGeom(
                scene.geoms[scene.ngeom],
                int(type_map[part.geom_type]),
                np.asarray(part.size_m, dtype=np.float64),
                pos_w,
                R_w,
                rgba,
            )
            scene.ngeom += 1


# ==============================================================================
# Mode 1: Live Interactive 3D MuJoCo Viewer (--backend sim)
# ==============================================================================
def run_sim_interactive(primitives: List[PrimitiveSpec], start_idx: int = 0, show_object: bool = True) -> None:
    import mujoco
    import mujoco.viewer

    rig = MuJoCoRevo2Showcase()
    by_num = {p.num: p for p in primitives}
    anchors = {p.num: rig.compute_resting_anchor(p) for p in primitives}

    current_spec = primitives[start_idx]
    target_arm = dict(BASE_ARM_POSE)
    target_arm.update(current_spec.wrist_override)
    rig.current_arm_pose = dict(target_arm)
    rig.apply_pose([0, 0, 0, 0, 0, 0], arm_pose=rig.current_arm_pose)

    speed_mult = 1.0
    paused = False
    auto_tour = False
    open_override = False
    sim_t = 0.0
    last_wall = time.monotonic()
    last_print_t = 0.0

    print("\n" + "=" * 82)
    print("  BrainCo Revo2 Touch · 6 大核心分阶段原子动作库 (实时 3D MuJoCo 交互演示 · 含实体物体)")
    print("=" * 82)
    for p in primitives:
        print(f"  [{p.num}] {p.pid} {p.code:17s} | {p.name_cn:10s} | 物体: {p.object_label_cn}")
    print("-" * 82)
    print("  终端快捷键:  [1-6] 选择动作   [a] 全部循环连播   [0] 自然全张开")
    print("              [r] 重播当前动作  [p/空格] 暂停    [s] 切换 0.4x 慢动作")
    print("              [o] 开关目标物体  [c] 重置特写视角 [q] 退出")
    print("  3D 窗口内:   鼠标左键旋转 / 右键平移 / 滚轮缩放，自由观察手物接触与提拉全过程！")
    print("=" * 82 + "\n")

    def apply_camera(viewer: Any, spec: PrimitiveSpec) -> None:
        cp = spec.cam_params
        viewer.cam.azimuth = cp["azimuth"]
        viewer.cam.elevation = cp["elevation"]
        viewer.cam.distance = cp["distance"]
        viewer.cam.lookat[:] = anchors[spec.num]["lookat0"] + np.array([0.0, 0.0, 0.012])

    is_tty = sys.stdin.isatty()
    old_term = termios.tcgetattr(sys.stdin) if is_tty else None
    try:
        if is_tty:
            tty.setcbreak(sys.stdin.fileno())

        with mujoco.viewer.launch_passive(rig.model, rig.data) as viewer:
            apply_camera(viewer, current_spec)

            while viewer.is_running():
                now = time.monotonic()
                dt = min(0.05, now - last_wall)
                last_wall = now

                if is_tty and select.select([sys.stdin], [], [], 0.0)[0]:
                    ch = sys.stdin.read(1).lower()
                    if ch == "q":
                        break
                    elif ch in ("1", "2", "3", "4", "5", "6"):
                        current_spec = by_num[int(ch)]
                        sim_t = 0.0
                        open_override = False
                        auto_tour = False
                        paused = False
                        apply_camera(viewer, current_spec)
                        print(f"\n>>> 切换动作 [{current_spec.pid}] {current_spec.name_cn} ({current_spec.object_label_cn})")
                    elif ch == "a":
                        auto_tour = not auto_tour
                        open_override = False
                        paused = False
                        print(f"\n>>> 全部连播 Auto-Tour: {'开启' if auto_tour else '关闭'}")
                    elif ch == "0":
                        open_override = True
                        auto_tour = False
                        print("\n>>> 回到自然全张开 [0, 0, 0, 0, 0, 0]")
                    elif ch == "r":
                        sim_t = 0.0
                        open_override = False
                        paused = False
                        print(f"\n>>> 重播 [{current_spec.pid}] {current_spec.name_cn}")
                    elif ch in ("p", " "):
                        paused = not paused
                        print(f"\n>>> {'已暂停 (可自由拖转 3D 视角观察指节与物体接触!)' if paused else '继续播放'}")
                    elif ch == "s":
                        speed_mult = 0.40 if speed_mult > 0.6 else 1.0
                        print(f"\n>>> 播放速度: {speed_mult:.2f}x {'(慢动作拆解)' if speed_mult < 1.0 else '(原速)'}")
                    elif ch == "o":
                        show_object = not show_object
                        print(f"\n>>> 目标物体: {'显示 (含桌面与提拉)' if show_object else '隐藏 (空抓全行程)'}")
                    elif ch == "c":
                        apply_camera(viewer, current_spec)
                        print("\n>>> 已重置手部特写视角")

                if open_override:
                    target_arm = dict(BASE_ARM_POSE)
                    target_arm.update(current_spec.wrist_override)
                    blend = min(1.0, dt * 8.0)
                    for k, tv in target_arm.items():
                        rig.current_arm_pose[k] += (tv - rig.current_arm_pose[k]) * blend
                    rig.apply_pose([0, 0, 0, 0, 0, 0], arm_pose=rig.current_arm_pose)
                    viewer.user_scn.ngeom = 0
                else:
                    if not paused:
                        sim_t += dt * speed_mult
                    st = interpolate_at_time(current_spec, sim_t)
                    if st["done"]:
                        if auto_tour:
                            nxt = (current_spec.num % len(primitives)) + 1
                            current_spec = by_num[nxt]
                            apply_camera(viewer, current_spec)
                            print(f"\n>>> [连播] 自动切换至 [{current_spec.pid}] {current_spec.name_cn}")
                        sim_t = 0.0
                        st = interpolate_at_time(current_spec, 0.0)

                    target_arm = dict(BASE_ARM_POSE)
                    target_arm.update(current_spec.wrist_override)
                    target_arm["right_shoulder_pitch_joint"] += current_spec.lift_shoulder_delta_rad * st["lift_norm"]
                    # Compensate slight wrist pitch tilt during shoulder lift so bottle/cup stays upright
                    target_arm["right_wrist_pitch_joint"] -= 0.30 * current_spec.lift_shoulder_delta_rad * st["lift_norm"]

                    blend = min(1.0, dt * 10.0)
                    for k, tv in target_arm.items():
                        rig.current_arm_pose[k] += (tv - rig.current_arm_pose[k]) * blend

                    q_vis = st["sim_1000"] if show_object else st["cmd_1000"]
                    rig.apply_pose(q_vis, arm_pose=rig.current_arm_pose)

                    viewer.user_scn.ngeom = 0
                    if show_object:
                        rig.inject_object_and_pedestal(
                            viewer.user_scn,
                            current_spec,
                            anchors[current_spec.num],
                            attached=st["attached"],
                            slip_z_mm=st["slip_z_mm"],
                            slip_flash=st["slip_flash"],
                        )

                    if now - last_print_t >= 0.12:
                        last_print_t = now
                        s_name = STAGE_META[st["stage_idx"]][1]
                        lift_txt = "↑提离" if st["lift_norm"] > 0.35 else " 落台"
                        line = (
                            f"\r[{current_spec.pid} {current_spec.short_cn}] {s_name} ({lift_txt}) | "
                            f"{st['sub_label_cn'][:18]:18s} | Cmd={st['cmd_1000']} | {st['current_ma']:3d}mA  "
                        )
                        sys.stdout.write(line)
                        sys.stdout.flush()

                viewer.sync()
                time.sleep(max(0.0, (1.0 / 60.0) - (time.monotonic() - now)))
    finally:
        if is_tty and old_term is not None:
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_term)
        print("\n[Sim Demo] 已退出 3D 交互演示。")


# ==============================================================================
# Mode 2: Safe Hands-Only Real Robot Demo (--backend real)
# ==============================================================================
def _check_pico_bridge_running() -> bool:
    try:
        out = subprocess.check_output(["pgrep", "-f", "pico_revo2_hand_bridge.py"], text=True).strip()
        return bool(out)
    except Exception:
        return False


def run_real_interactive(
    primitives: List[PrimitiveSpec],
    host: str,
    port: int,
    side: str,
    hold_pause: bool,
    speed_scale: float,
) -> None:
    from g1_edu_u8.revo2_hand.unified_client import UnifiedHandClient

    print("\n" + "=" * 78)
    print("  BrainCo Revo2 Touch · 6 大核心分阶段原子动作库 (真机纯灵巧手演示)")
    print("  安全声明: 本程序仅向 G1 Orin :8765 发送双手 6-DOF 指令，零躯干/零机械臂动作！")
    print(f"  目标设备: http://{host}:{port} | 控制侧: {side} | thumb_flex 硬限幅 <= 500")
    print("=" * 78)

    if _check_pico_bridge_running():
        print("\n[⚠️ 警告] 检测到本机正在运行 pico_revo2_hand_bridge.py！")
        print("         两个进程同时发手部指令会互相覆盖。请先停止 PICO 手部桥接终端，")
        ans = input("         确认已停止或仍要继续？(y/N): ").strip().lower()
        if ans != "y":
            print("已取消真机演示。")
            return

    client = UnifiedHandClient(mode="real", real_host=host, real_port=port)
    try:
        st0 = client.get_state()
        print(f"[Orin] 连接成功！当前右手={st0.get('right_pos_1000')} 左手={st0.get('left_pos_1000')}")
    except Exception as exc:
        print(f"[ERROR] 无法连接 G1 Orin http://{host}:{port}: {exc}")
        print("        请确认 G1 已开机且 g1-onboard-teleop.service 正在运行。")
        return

    def send_cmd(cmd6: Sequence[int], speed: int) -> None:
        safe = [int(np.clip(v, 0, 1000)) for v in cmd6]
        safe[0] = min(safe[0], 500)
        l_cmd = safe if side in ("left", "both") else None
        r_cmd = safe if side in ("right", "both") else None
        client.set_positions_1000(left_1000=l_cmd, right_1000=r_cmd, speed_1000=max(80, min(600, int(speed))))

    def print_tactile() -> None:
        try:
            st = client.get_state()
            key = "left_touch" if side == "left" else "right_touch"
            pos_k = "left_pos_1000" if side == "left" else "right_pos_1000"
            print(f"    ↳ 实测位置={st.get(pos_k)} | 5指触觉({st.get('touch_unit', 'raw')})={st.get(key)}")
        except Exception:
            pass

    def execute_primitive_real(spec: PrimitiveSpec) -> None:
        print(f"\n>>> 开始执行 [{spec.pid}] {spec.name_cn} ({spec.objects_cn})")
        print(f"    说明: {spec.key_feature_cn}")
        paused_once = False
        for wp in spec.waypoints:
            if wp.sub_code == "0A":
                send_cmd(wp.cmd_1000, wp.speed_1000)
                time.sleep(0.35 / speed_scale)
                continue
            s_label = STAGE_META[wp.stage_idx][1]
            print(f"  [{s_label}] {wp.sub_label_cn} -> Cmd={wp.cmd_1000} (speed={wp.speed_1000})")
            send_cmd(wp.cmd_1000, wp.speed_1000)
            time.sleep(max(0.25, wp.duration_s / speed_scale))
            if wp.stage_idx in (1, 2):
                print_tactile()
            if hold_pause and wp.stage_idx == 2 and not paused_once:
                paused_once = True
                input("  [保压测试中] 可递入/轻拉实物测试抓力；按 Enter 继续 Stage 3 逆序释放...")
        print(f"<<< [{spec.pid}] 演示完毕，已安全回归全张开。\n")

    by_num = {p.num: p for p in primitives}
    try:
        send_cmd([0, 0, 0, 0, 0, 0], 350)
        while True:
            print("请选择要真机演示的原子动作：")
            for p in primitives:
                print(f"  [{p.num}] {p.pid} {p.name_cn:10s} — {p.objects_cn} ({p.key_feature_cn})")
            print("  [a] 依次演示全部 6 个动作 | [0] 全张开 | [t] 读取当前 5 指触觉 | [q] 退出")
            choice = input("输入编号 > ").strip().lower()
            if choice == "q":
                break
            elif choice == "0":
                send_cmd([0, 0, 0, 0, 0, 0], 350)
                print("已归位自然全张开 [0, 0, 0, 0, 0, 0]\n")
            elif choice == "t":
                print_tactile()
            elif choice == "a":
                for p in primitives:
                    execute_primitive_real(p)
            elif choice in ("1", "2", "3", "4", "5", "6"):
                execute_primitive_real(by_num[int(choice)])
            else:
                print("无效输入，请输入 1-6 / a / 0 / t / q。\n")
    except KeyboardInterrupt:
        print("\n检测到 Ctrl+C，正在安全张开灵巧手...")
    finally:
        try:
            send_cmd([0, 0, 0, 0, 0, 0], 350)
            print("[Real Demo] 已安全归位 [0, 0, 0, 0, 0, 0]，程序退出。")
        except Exception:
            pass


# ==============================================================================
# Mode 3: Offscreen 3D Render -> Interactive HTML5 Demo + Visual Preview PNG
# ==============================================================================
def render_and_export(
    primitives: List[PrimitiveSpec],
    html_path: Optional[Path],
    preview_path: Optional[Path],
    width: int = 520,
    height: int = 390,
    fps: float = 12.0,
    jpeg_quality: int = 80,
) -> None:
    import mujoco

    rig = MuJoCoRevo2Showcase()
    renderer = mujoco.Renderer(rig.model, height=height, width=width)
    cam = mujoco.MjvCamera()

    exported_primitives: List[Dict[str, Any]] = []
    preview_rows: List[np.ndarray] = []

    print(f"[Export] 正在渲染真实 G1 EDU U8 + Revo2 + 6大实体目标物 ({width}x{height} @ {fps:.0f}fps)...")
    t0 = time.monotonic()

    for spec in primitives:
        anchor = rig.compute_resting_anchor(spec)
        cp = spec.cam_params
        cam.azimuth = cp["azimuth"]
        cam.elevation = cp["elevation"]
        cam.distance = cp["distance"]
        # Fixed world camera lookat slightly above resting hand center so Stage 2 upward lift is unmistakable!
        cam.lookat[:] = anchor["lookat0"] + np.array([0.0, 0.0, 0.014], dtype=np.float64)

        samples = sample_primitive_timeline(spec, fps=fps)
        frames_b64: List[str] = []
        preview_snapshots: Dict[str, np.ndarray] = {}

        stage0_end = max(i for i, s in enumerate(samples) if s["sub_code"] == "0B")
        stage1_end = max(i for i, s in enumerate(samples) if s["sub_code"] == "1A")
        stage2_end = max(i for i, s in enumerate(samples) if s["sub_code"] == "2A")
        key_map = {stage0_end: "S0 Pre-Shape", stage1_end: "S1A Enclose", stage2_end: "S2 Lift & Hold"}

        for fi, s in enumerate(samples):
            arm_pose = dict(BASE_ARM_POSE)
            arm_pose.update(spec.wrist_override)
            arm_pose["right_shoulder_pitch_joint"] += spec.lift_shoulder_delta_rad * s["lift_norm"]
            arm_pose["right_wrist_pitch_joint"] -= 0.30 * spec.lift_shoulder_delta_rad * s["lift_norm"]

            rig.apply_pose(s["sim_1000"], arm_pose=arm_pose)
            renderer.update_scene(rig.data, camera=cam)
            rig.inject_object_and_pedestal(
                renderer.scene,
                spec,
                anchor,
                attached=s["attached"],
                slip_z_mm=s["slip_z_mm"],
                slip_flash=s["slip_flash"],
            )
            rgb = renderer.render()

            if preview_path is not None and fi in key_map:
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                lbl = f"{spec.pid} {spec.code.split('_')[0]} | {key_map[fi]}"
                cv2.rectangle(bgr, (0, 0), (width, 30), (14, 20, 32), -1)
                cv2.putText(bgr, lbl, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (120, 230, 255), 1, cv2.LINE_AA)
                preview_snapshots[key_map[fi]] = bgr

            if html_path is not None:
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
                if not ok:
                    raise RuntimeError("JPEG encode failed")
                frames_b64.append("data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii"))

        if preview_path is not None:
            row_imgs = [
                cv2.resize(preview_snapshots[k], (360, 270), interpolation=cv2.INTER_AREA)
                for k in ("S0 Pre-Shape", "S1A Enclose", "S2 Lift & Hold")
            ]
            preview_rows.append(np.hstack(row_imgs))

        stage_starts = {}
        for sidx in (0, 1, 2, 3):
            found = next((i for i, s in enumerate(samples) if s["stage_idx"] == sidx), 0)
            stage_starts[str(sidx)] = found

        exported_primitives.append({
            "num": spec.num,
            "pid": spec.pid,
            "code": spec.code,
            "name_cn": spec.name_cn,
            "short_cn": spec.short_cn,
            "feix_class": spec.feix_class,
            "objects_cn": spec.objects_cn,
            "accent_hex": spec.accent_hex,
            "current_range_str": spec.current_range_str,
            "key_feature_cn": spec.key_feature_cn,
            "why_cn": spec.why_cn,
            "object_label_cn": spec.object_label_cn,
            "stage_summary": spec.stage_summary,
            "stage_starts": stage_starts,
            "fps": fps,
            "frames": frames_b64,
            "meta": samples,
        })
        print(f"  ✓ {spec.pid} {spec.name_cn} ({spec.object_label_cn}): 渲染 {len(samples)} 帧完成")

    renderer.close()

    if preview_path is not None and preview_rows:
        preview_path.parent.mkdir(parents=True, exist_ok=True)
        sheet = np.vstack(preview_rows)
        cv2.imwrite(str(preview_path), sheet)
        print(f"[Export] 已保存 6x3 关键帧质检拼图: {preview_path} ({sheet.shape[1]}x{sheet.shape[0]})")

    if html_path is not None:
        html_path.parent.mkdir(parents=True, exist_ok=True)
        html_text = _build_interactive_html(exported_primitives, width=width, height=height)
        html_path.write_text(html_text, encoding="utf-8")
        sz_mb = html_path.stat().st_size / (1024 * 1024)
        print(f"[Export] 已生成离线交互式 3D Demo: {html_path} ({sz_mb:.2f} MB, 耗时 {time.monotonic() - t0:.1f}s)")


def _build_interactive_html(exported_primitives: List[Dict[str, Any]], width: int, height: int) -> str:
    payload_json = json.dumps(
        {
            "stageMeta": [{"code": c, "label": l, "color": col} for c, l, col in STAGE_META],
            "jointMeta": [{"code": c, "label": l, "max": mx} for c, l, mx in JOINT_LABELS_CN],
            "fingerNames": FINGER_NAMES_CN,
            "primitives": exported_primitives,
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>BrainCo Revo2 Touch · 6大核心分阶段原子动作库 Demo</title>
<style>
  :root {{
    --bg: #080d17;
    --panel: #11192b;
    --panel-2: #162238;
    --border: rgba(148, 163, 184, 0.16);
    --text: #e2e8f0;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --s0: #38bdf8;
    --s1: #fbbf24;
    --s2: #34d399;
    --s3: #a78bfa;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
    background: radial-gradient(circle at 18% 12%, #13223e 0%, var(--bg) 55%);
    color: var(--text);
    min-height: 100vh;
    padding: 16px 20px 28px;
  }}
  header {{
    max-width: 1480px;
    margin: 0 auto 14px;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    padding: 12px 18px;
    background: rgba(17, 25, 43, 0.88);
    border: 1px solid var(--border);
    border-radius: 14px;
  }}
  .title-block h1 {{ font-size: 19px; font-weight: 700; letter-spacing: 0.3px; }}
  .title-block p {{ font-size: 12.5px; color: var(--muted); margin-top: 3px; }}
  .pill-row {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }}
  .badge {{
    font-size: 11.5px;
    padding: 4px 10px;
    border-radius: 999px;
    background: rgba(56, 189, 248, 0.12);
    border: 1px solid rgba(56, 189, 248, 0.3);
    color: #7dd3fc;
    font-weight: 600;
  }}
  .badge.green {{
    background: rgba(52, 211, 153, 0.12);
    border-color: rgba(52, 211, 153, 0.3);
    color: #6ee7b7;
  }}
  .picker-grid {{
    max-width: 1480px;
    margin: 0 auto 14px;
    display: grid;
    grid-template-columns: repeat(6, minmax(0, 1fr));
    gap: 10px;
  }}
  @media (max-width: 1160px) {{ .picker-grid {{ grid-template-columns: repeat(3, minmax(0, 1fr)); }} }}
  @media (max-width: 680px) {{ .picker-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
  .pick-card {{
    cursor: pointer;
    text-align: left;
    background: var(--panel);
    border: 1.5px solid var(--border);
    border-radius: 12px;
    padding: 10px 12px;
    transition: all 0.16s ease;
    color: var(--text);
  }}
  .pick-card:hover {{ transform: translateY(-2px); border-color: rgba(148,163,184,0.45); background: var(--panel-2); }}
  .pick-card.active {{
    border-color: var(--card-accent, var(--accent));
    background: linear-gradient(155deg, rgba(56, 189, 248, 0.14), var(--panel-2));
    box-shadow: 0 0 0 1px var(--card-accent, var(--accent)), 0 8px 22px rgba(0,0,0,0.35);
  }}
  .pick-top {{ display: flex; align-items: center; justify-content: space-between; margin-bottom: 4px; }}
  .pick-id {{
    font-size: 11.5px; font-weight: 800; padding: 2px 7px; border-radius: 6px;
    background: rgba(255,255,255,0.08); color: var(--card-accent, var(--accent));
  }}
  .pick-key {{ font-size: 11px; color: var(--muted); font-family: ui-monospace, monospace; }}
  .pick-title {{ font-size: 13.5px; font-weight: 700; line-height: 1.25; margin-bottom: 3px; }}
  .pick-obj {{ font-size: 11.5px; color: var(--muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}

  .main-grid {{
    max-width: 1480px;
    margin: 0 auto;
    display: grid;
    grid-template-columns: minmax(0, 1.38fr) minmax(0, 1fr);
    gap: 14px;
    align-items: start;
  }}
  @media (max-width: 1024px) {{ .main-grid {{ grid-template-columns: 1fr; }} }}
  .card {{ background: var(--panel); border: 1px solid var(--border); border-radius: 14px; padding: 14px 16px; }}
  .viewport-wrap {{
    position: relative;
    width: 100%;
    aspect-ratio: {width} / {height};
    background: #0a1220;
    border-radius: 12px;
    overflow: hidden;
    border: 1px solid rgba(148, 163, 184, 0.22);
  }}
  .viewport-wrap img {{ width: 100%; height: 100%; object-fit: contain; display: block; user-select: none; }}
  .hud-top {{
    position: absolute; top: 10px; left: 10px; right: 10px;
    display: flex; justify-content: space-between; align-items: flex-start; gap: 8px; pointer-events: none;
  }}
  .stage-pill {{
    display: inline-flex; align-items: center; gap: 7px;
    padding: 6px 12px; border-radius: 999px;
    background: rgba(8, 13, 23, 0.84); border: 1.5px solid var(--s0);
    font-size: 12.5px; font-weight: 700;
  }}
  .stage-dot {{ width: 8px; height: 8px; border-radius: 50%; background: var(--s0); box-shadow: 0 0 8px var(--s0); }}
  .obj-pill {{
    padding: 5px 10px; border-radius: 8px;
    background: rgba(8, 13, 23, 0.80); border: 1px solid rgba(255, 255, 255, 0.14);
    font-size: 11.5px; color: #e2e8f0;
  }}
  .hud-bottom {{
    position: absolute; left: 10px; right: 10px; bottom: 10px;
    padding: 9px 13px; border-radius: 10px;
    background: rgba(8, 13, 23, 0.85); border: 1px solid rgba(148, 163, 184, 0.22);
    display: flex; align-items: center; justify-content: space-between; gap: 10px;
  }}
  .hud-bottom.slip {{
    border-color: #fb7185; background: rgba(70, 14, 30, 0.90);
    box-shadow: 0 0 18px rgba(251, 113, 133, 0.35);
  }}
  .event-text {{ font-size: 12.5px; font-weight: 600; color: #f8fafc; }}
  .sub-tag {{
    font-size: 11px; font-weight: 700; padding: 2px 7px; border-radius: 6px;
    background: rgba(255,255,255,0.12); color: #e2e8f0; white-space: nowrap;
  }}
  .stage-jumps {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 8px; margin-top: 11px; }}
  .stage-btn {{
    cursor: pointer; background: var(--panel-2); border: 1.5px solid var(--border);
    border-radius: 9px; padding: 7px 6px; color: var(--muted);
    font-size: 11.5px; font-weight: 700; text-align: center; transition: all 0.15s;
  }}
  .stage-btn:hover {{ color: var(--text); border-color: rgba(255,255,255,0.3); }}
  .stage-btn.active {{
    color: #fff; border-color: var(--btn-col); background: rgba(255,255,255,0.08);
    box-shadow: inset 0 -2px 0 var(--btn-col);
  }}
  .scrubber-row {{ margin-top: 10px; display: flex; align-items: center; gap: 10px; }}
  input[type="range"] {{ flex: 1; accent-color: var(--accent); height: 6px; cursor: pointer; }}
  .time-lbl {{ font-size: 12px; font-family: ui-monospace, monospace; color: var(--muted); min-width: 96px; text-align: right; }}
  .controls-row {{ margin-top: 10px; display: flex; flex-wrap: wrap; align-items: center; gap: 7px; }}
  .ctrl-btn {{
    cursor: pointer; background: var(--panel-2); border: 1px solid var(--border);
    color: var(--text); font-size: 12.5px; font-weight: 600; padding: 6px 12px; border-radius: 8px;
  }}
  .ctrl-btn:hover {{ border-color: rgba(148,163,184,0.5); background: #1d2c48; }}
  .ctrl-btn.primary {{ background: #0284c7; border-color: #38bdf8; color: #fff; }}
  .ctrl-btn.on {{ background: rgba(52, 211, 153, 0.18); border-color: #34d399; color: #6ee7b7; }}
  .spacer {{ flex: 1; }}
  .sec-title {{ font-size: 13px; font-weight: 700; color: #cbd5e1; margin-bottom: 9px; display: flex; align-items: center; justify-content: space-between; }}
  .sec-sub {{ font-size: 11px; font-weight: 500; color: var(--muted); }}
  .dof-list {{ display: flex; flex-direction: column; gap: 7px; }}
  .dof-row {{ display: grid; grid-template-columns: 104px 1fr 84px; align-items: center; gap: 8px; font-size: 12px; }}
  .dof-name {{ color: #cbd5e1; font-weight: 600; }}
  .dof-name span {{ color: var(--muted); font-size: 10.5px; font-weight: 400; }}
  .bar-track {{
    height: 11px; background: rgba(15, 23, 42, 0.9);
    border: 1px solid rgba(148,163,184,0.18); border-radius: 999px; position: relative; overflow: hidden;
  }}
  .bar-fill-sim {{
    position: absolute; left: 0; top: 0; bottom: 0; border-radius: 999px;
    background: linear-gradient(90deg, #0284c7, #38bdf8); transition: width 0.06s linear;
  }}
  .bar-fill-sim.thumb {{ background: linear-gradient(90deg, #d97706, #fbbf24); }}
  .bar-cmd-tick {{ position: absolute; top: 0; bottom: 0; width: 3px; background: #fff; box-shadow: 0 0 6px #fff; transform: translateX(-1px); }}
  .dof-val {{ font-family: ui-monospace, monospace; font-size: 11.5px; text-align: right; color: #e2e8f0; }}
  .tactile-grid {{ display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 7px; margin-top: 4px; }}
  .tac-col {{ background: rgba(10, 17, 31, 0.72); border: 1px solid var(--border); border-radius: 9px; padding: 7px 6px; text-align: center; }}
  .tac-col.slip {{ border-color: #fb7185; background: rgba(136, 19, 55, 0.28); }}
  .tac-fname {{ font-size: 11.5px; font-weight: 700; margin-bottom: 5px; }}
  .tac-bars {{ display: flex; justify-content: center; align-items: flex-end; gap: 4px; height: 52px; margin-bottom: 4px; }}
  .vbar-wrap {{ width: 11px; height: 100%; background: rgba(148,163,184,0.12); border-radius: 4px; display: flex; align-items: flex-end; overflow: hidden; }}
  .vbar {{ width: 100%; border-radius: 4px; transition: height 0.06s linear; }}
  .vbar.norm {{ background: #34d399; }}
  .vbar.tang {{ background: #fb7185; }}
  .vbar.prox {{ background: #38bdf8; }}
  .tac-nums {{ font-size: 10px; font-family: ui-monospace, monospace; color: var(--muted); }}
  .tac-legend {{ display: flex; justify-content: space-between; align-items: center; margin-top: 8px; font-size: 11px; color: var(--muted); }}
  .dot-lbl {{ display: inline-flex; align-items: center; gap: 4px; margin-right: 9px; }}
  .dot-sq {{ width: 8px; height: 8px; border-radius: 2px; display: inline-block; }}
  .current-box {{
    margin-top: 10px; padding: 8px 11px; border-radius: 9px;
    background: rgba(15, 23, 42, 0.78); border: 1px solid var(--border);
    display: flex; align-items: center; justify-content: space-between; font-size: 12px;
  }}
  .current-val {{ font-family: ui-monospace, monospace; font-size: 16px; font-weight: 800; color: #34d399; }}
  .why-box {{
    margin-top: 12px; padding: 11px 13px; border-radius: 10px;
    background: rgba(56, 189, 248, 0.07); border-left: 3px solid var(--accent);
    font-size: 12.5px; line-height: 1.6; color: #dbeafe;
  }}
  .spec-table {{ width: 100%; border-collapse: collapse; margin-top: 10px; font-size: 11.8px; }}
  .spec-table th, .spec-table td {{ padding: 6px 8px; border-bottom: 1px solid var(--border); text-align: left; }}
  .spec-table th {{ color: var(--muted); font-weight: 600; }}
  .spec-table code {{ font-family: ui-monospace, monospace; font-size: 11px; color: #7dd3fc; }}
  .cmd-box {{
    margin-top: 8px; padding: 9px 11px; border-radius: 9px;
    background: #070b13; border: 1px solid var(--border);
    font-family: ui-monospace, monospace; font-size: 11.5px; color: #a5f3fc;
    overflow-x: auto; white-space: nowrap;
  }}
  .stack-gap {{ display: flex; flex-direction: column; gap: 12px; }}
</style>
</head>
<body>
<header>
  <div class="title-block">
    <h1>🤖 BrainCo Revo2 Touch · 6 大核心分阶段原子动作库 Demo (含实体目标物抓提演示)</h1>
    <p>基于 Unitree G1 EDU U8 + 强脑 Revo2 真实 3D 模型渲染 · 展示「预成型 → 门控合围 → 保压提离桌面+防滑 → 放回逆序释放」全流程</p>
  </div>
  <div class="pill-row">
    <span class="badge">快捷键: 1–6 切换 · 空格 暂停 · ←/→ 逐帧</span>
    <span class="badge green">水瓶 / 苹果 / 笔 / 门禁卡 / 提包 / 纸杯</span>
  </div>
</header>

<section class="picker-grid" id="pickerGrid"></section>

<main class="main-grid">
  <section class="card">
    <div class="viewport-wrap">
      <img id="frameImg" alt="Revo2 3D Hand Frame" />
      <div class="hud-top">
        <div class="stage-pill" id="stagePill">
          <span class="stage-dot" id="stageDot"></span>
          <span id="stageLabel">Stage 0</span>
        </div>
        <div class="obj-pill" id="objPill">目标物</div>
      </div>
      <div class="hud-bottom" id="eventBanner">
        <span class="event-text" id="eventText">准备就绪</span>
        <span class="sub-tag" id="subTag">0A</span>
      </div>
    </div>

    <div class="stage-jumps" id="stageJumps"></div>

    <div class="scrubber-row">
      <input type="range" id="scrubber" min="0" max="10" value="0" />
      <div class="time-lbl" id="timeLbl">0.00s · 1/60</div>
    </div>

    <div class="controls-row">
      <button class="ctrl-btn primary" id="btnPlay">⏸ 暂停</button>
      <button class="ctrl-btn" id="btnReplay">↺ 重播</button>
      <button class="ctrl-btn" id="btnPrev">◀ 上一帧</button>
      <button class="ctrl-btn" id="btnNext">下一帧 ▶</button>
      <span class="spacer"></span>
      <button class="ctrl-btn" data-speed="0.35">0.35× 慢拆</button>
      <button class="ctrl-btn" data-speed="0.65">0.65×</button>
      <button class="ctrl-btn on" data-speed="1.0">1.0× 原速</button>
      <button class="ctrl-btn" data-speed="1.5">1.5×</button>
      <button class="ctrl-btn" id="btnAutoTour">🔁 全部连播</button>
    </div>

    <div class="why-box" id="whyBox"></div>
    <table class="spec-table">
      <thead><tr><th>阶段</th><th>关键参数 / 时序</th><th>物理作用</th></tr></thead>
      <tbody id="specTbody"></tbody>
    </table>
  </section>

  <aside class="stack-gap">
    <div class="card">
      <div class="sec-title">
        <span>实时 6-DOF 关节指令 vs 接触止位</span>
        <span class="sec-sub">白线=Stark目标指令 · 彩条=物体表面实位</span>
      </div>
      <div class="dof-list" id="dofList"></div>
      <div class="current-box">
        <div>
          <div style="font-weight:700; color:#e2e8f0;">当前工作电流 / 推荐保压档位</div>
          <div style="font-size:11px; color:var(--muted);" id="curRangeLbl">--</div>
        </div>
        <div class="current-val" id="curValLbl">0 mA</div>
      </div>
    </div>

    <div class="card">
      <div class="sec-title">
        <span>5 指三维触觉 & 接近觉遥测 (参考曲线)</span>
        <span class="sec-sub">法向力 / 切向滑移 / 电容接近觉</span>
      </div>
      <div class="tactile-grid" id="tactileGrid"></div>
      <div class="tac-legend">
        <div>
          <span class="dot-lbl"><span class="dot-sq" style="background:#34d399"></span>法向力</span>
          <span class="dot-lbl"><span class="dot-sq" style="background:#fb7185"></span>切向剪切</span>
          <span class="dot-lbl"><span class="dot-sq" style="background:#38bdf8"></span>接近觉</span>
        </div>
        <span id="speedMetaLbl">speed=260</span>
      </div>
    </div>

    <div class="card">
      <div class="sec-title">
        <span>实时 3D 交互 / 真机运行命令</span>
        <span class="sec-sub" id="feixLbl">Feix Class</span>
      </div>
      <div style="font-size:11.5px; color:var(--muted);">1) 实时 3D MuJoCo 交互演示（含实体目标物，鼠标 360° 旋转、按 1–6 切换）：</div>
      <div class="cmd-box" id="simCmdBox">python g1_edu_u8/scripts/demo_revo2_primitives.py --primitive 1</div>
      <div style="font-size:11.5px; color:var(--muted); margin-top:9px;">2) 真机纯灵巧手演示（零躯干动作，可递入实物测试抓力）：</div>
      <div class="cmd-box">python g1_edu_u8/scripts/demo_revo2_primitives.py --backend real --side right --hold-pause</div>
    </div>
  </aside>
</main>

<script>
const DATA = {payload_json};

let curIdx = 0, frameIdx = 0, playing = true, speed = 1.0, autoTour = false;
let lastTick = performance.now(), accMs = 0;

const pickerGrid = document.getElementById("pickerGrid");
const stageJumps = document.getElementById("stageJumps");
const dofList = document.getElementById("dofList");
const tactileGrid = document.getElementById("tactileGrid");
const frameImg = document.getElementById("frameImg");
const scrubber = document.getElementById("scrubber");
const timeLbl = document.getElementById("timeLbl");
const stagePill = document.getElementById("stagePill");
const stageDot = document.getElementById("stageDot");
const stageLabel = document.getElementById("stageLabel");
const objPill = document.getElementById("objPill");
const eventBanner = document.getElementById("eventBanner");
const eventText = document.getElementById("eventText");
const subTag = document.getElementById("subTag");
const whyBox = document.getElementById("whyBox");
const specTbody = document.getElementById("specTbody");
const curRangeLbl = document.getElementById("curRangeLbl");
const curValLbl = document.getElementById("curValLbl");
const speedMetaLbl = document.getElementById("speedMetaLbl");
const feixLbl = document.getElementById("feixLbl");
const simCmdBox = document.getElementById("simCmdBox");
const btnPlay = document.getElementById("btnPlay");
const btnAutoTour = document.getElementById("btnAutoTour");

DATA.primitives.forEach((p, idx) => {{
  const btn = document.createElement("button");
  btn.className = "pick-card";
  btn.style.setProperty("--card-accent", p.accent_hex);
  btn.innerHTML = `
    <div class="pick-top">
      <span class="pick-id">${{p.pid}}</span>
      <span class="pick-key">按 ${{p.num}}</span>
    </div>
    <div class="pick-title">${{p.name_cn}}</div>
    <div class="pick-obj">${{p.object_label_cn}}</div>
  `;
  btn.onclick = () => selectPrimitive(idx, true);
  pickerGrid.appendChild(btn);
}});

DATA.stageMeta.forEach((sm, sidx) => {{
  const b = document.createElement("button");
  b.className = "stage-btn";
  b.style.setProperty("--btn-col", sm.color);
  b.textContent = sm.label;
  b.onclick = () => {{
    frameIdx = DATA.primitives[curIdx].stage_starts[String(sidx)] || 0;
    renderFrame();
  }};
  stageJumps.appendChild(b);
}});

DATA.jointMeta.forEach((jm, i) => {{
  const row = document.createElement("div");
  row.className = "dof-row";
  row.innerHTML = `
    <div class="dof-name">${{jm.label}} <span>[${{i}}]</span></div>
    <div class="bar-track">
      <div class="bar-fill-sim ${{i < 2 ? 'thumb' : ''}}" id="barSim${{i}}"></div>
      <div class="bar-cmd-tick" id="barCmd${{i}}"></div>
    </div>
    <div class="dof-val" id="dofVal${{i}}">0</div>
  `;
  dofList.appendChild(row);
}});

DATA.fingerNames.forEach((fn, i) => {{
  const col = document.createElement("div");
  col.className = "tac-col";
  col.id = `tacCol${{i}}`;
  col.innerHTML = `
    <div class="tac-fname">${{fn}}</div>
    <div class="tac-bars">
      <div class="vbar-wrap"><div class="vbar norm" id="vNorm${{i}}"></div></div>
      <div class="vbar-wrap"><div class="vbar tang" id="vTang${{i}}"></div></div>
      <div class="vbar-wrap"><div class="vbar prox" id="vProx${{i}}"></div></div>
    </div>
    <div class="tac-nums" id="tacNum${{i}}">0/0/0</div>
  `;
  tactileGrid.appendChild(col);
}});

function selectPrimitive(idx, resetFrame = true) {{
  curIdx = idx;
  const p = DATA.primitives[curIdx];
  if (resetFrame) frameIdx = 0;

  [...pickerGrid.children].forEach((el, i) => el.classList.toggle("active", i === curIdx));
  scrubber.max = String(p.frames.length - 1);
  objPill.textContent = `实体目标: ${{p.object_label_cn}}`;
  whyBox.innerHTML = `<strong style="color:${{p.accent_hex}}">为什么这样设计 [${{p.pid}} ${{p.name_cn}}]？</strong><br/>${{p.why_cn}}`;
  curRangeLbl.textContent = p.current_range_str;
  feixLbl.textContent = p.feix_class;
  simCmdBox.textContent = `python g1_edu_u8/scripts/demo_revo2_primitives.py --primitive ${{p.num}}`;
  specTbody.innerHTML = p.stage_summary.map(row => `
    <tr>
      <td style="font-weight:700;white-space:nowrap;">${{row[0]}}</td>
      <td><code>${{row[1]}}</code></td>
      <td style="color:#cbd5e1;">${{row[2]}}</td>
    </tr>
  `).join("");
  renderFrame();
}}

function renderFrame() {{
  const p = DATA.primitives[curIdx];
  frameIdx = Math.max(0, Math.min(p.frames.length - 1, frameIdx));
  const m = p.meta[frameIdx];
  const sm = DATA.stageMeta[m.stage_idx];

  frameImg.src = p.frames[frameIdx];
  scrubber.value = String(frameIdx);
  timeLbl.textContent = `${{m.t.toFixed(2)}}s · ${{frameIdx + 1}}/${{p.frames.length}}`;

  stagePill.style.borderColor = sm.color;
  stageDot.style.background = sm.color;
  stageDot.style.boxShadow = `0 0 8px ${{sm.color}}`;
  stageLabel.textContent = `${{sm.label}} · ${{m.sub_label_cn}}`;

  eventText.textContent = m.event_tag || m.sub_label_cn;
  subTag.textContent = `${{p.pid}}-${{m.sub_code}}`;
  eventBanner.classList.toggle("slip", !!m.slip_flash);

  [...stageJumps.children].forEach((el, sidx) => el.classList.toggle("active", sidx === m.stage_idx));

  for (let i = 0; i < 6; i++) {{
    const cmd = m.cmd_1000[i];
    const sim = m.sim_1000[i];
    const maxV = DATA.jointMeta[i].max;
    const cmdPct = Math.min(100, (cmd / maxV) * 100);
    const simDenom = (i === 0) ? 1000 : maxV;
    const simPct = Math.min(100, (sim / simDenom) * 100);
    document.getElementById(`barSim${{i}}`).style.width = `${{simPct.toFixed(1)}}%`;
    document.getElementById(`barCmd${{i}}`).style.left = `${{cmdPct.toFixed(1)}}%`;
    document.getElementById(`dofVal${{i}}`).textContent = `${{cmd}} / ${{maxV}}`;
  }}

  curValLbl.textContent = `${{m.current_ma}} mA`;
  curValLbl.style.color = m.slip_flash ? "#fb7185" : (m.current_ma <= 120 ? "#f472b6" : "#34d399");
  speedMetaLbl.textContent = `电机速度 speed=${{m.speed_1000}}`;

  for (let i = 0; i < 5; i++) {{
    const n = m.normal_5[i], t = m.tangential_5[i], pr = m.proximity_5[i];
    document.getElementById(`vNorm${{i}}`).style.height = `${{Math.min(100, n)}}%`;
    document.getElementById(`vTang${{i}}`).style.height = `${{Math.min(100, t * 1.8)}}%`;
    document.getElementById(`vProx${{i}}`).style.height = `${{Math.min(100, pr)}}%`;
    document.getElementById(`tacNum${{i}}`).textContent = `${{n}}/${{t}}/${{pr}}`;
    document.getElementById(`tacCol${{i}}`).classList.toggle("slip", !!m.slip_flash && t >= 25);
  }}
}}

scrubber.addEventListener("input", () => {{ frameIdx = Number(scrubber.value); renderFrame(); }});
btnPlay.onclick = () => {{ playing = !playing; btnPlay.textContent = playing ? "⏸ 暂停" : "▶ 播放"; }};
document.getElementById("btnReplay").onclick = () => {{ frameIdx = 0; playing = true; btnPlay.textContent = "⏸ 暂停"; renderFrame(); }};
document.getElementById("btnPrev").onclick = () => {{ playing = false; btnPlay.textContent = "▶ 播放"; const n = DATA.primitives[curIdx].frames.length; frameIdx = (frameIdx - 1 + n) % n; renderFrame(); }};
document.getElementById("btnNext").onclick = () => {{ playing = false; btnPlay.textContent = "▶ 播放"; const n = DATA.primitives[curIdx].frames.length; frameIdx = (frameIdx + 1) % n; renderFrame(); }};
document.querySelectorAll("[data-speed]").forEach(btn => {{
  btn.onclick = () => {{
    speed = Number(btn.dataset.speed);
    document.querySelectorAll("[data-speed]").forEach(b => b.classList.remove("on"));
    btn.classList.add("on");
  }};
}});
btnAutoTour.onclick = () => {{ autoTour = !autoTour; btnAutoTour.classList.toggle("on", autoTour); }};

document.addEventListener("keydown", (e) => {{
  if (e.key >= "1" && e.key <= "6") selectPrimitive(Number(e.key) - 1, true);
  else if (e.code === "Space") {{ e.preventDefault(); btnPlay.click(); }}
  else if (e.key === "ArrowLeft") document.getElementById("btnPrev").click();
  else if (e.key === "ArrowRight") document.getElementById("btnNext").click();
  else if (e.key.toLowerCase() === "r") document.getElementById("btnReplay").click();
}});

function tick(now) {{
  const dt = Math.min(120, now - lastTick);
  lastTick = now;
  if (playing) {{
    const p = DATA.primitives[curIdx];
    const stepMs = 1000.0 / (p.fps * speed);
    accMs += dt;
    if (accMs >= stepMs) {{
      accMs %= stepMs;
      if (frameIdx + 1 >= p.frames.length) {{
        if (autoTour) selectPrimitive((curIdx + 1) % DATA.primitives.length, true);
        else {{ frameIdx = 0; renderFrame(); }}
      }} else {{
        frameIdx += 1;
        renderFrame();
      }}
    }}
  }}
  requestAnimationFrame(tick);
}}

selectPrimitive(0, true);
requestAnimationFrame(tick);
</script>
</body>
</html>
"""


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Interactive Demo for the 6 Core Staged Atomic Action Primitives (BrainCo Revo2 Touch)"
    )
    ap.add_argument(
        "--backend",
        choices=["sim", "real"],
        default="sim",
        help="sim: 实时 MuJoCo 3D 交互演示 (默认，含实体目标物) | real: 真机纯灵巧手演示 (零躯干动作)",
    )
    ap.add_argument("--primitive", type=int, default=1, choices=[1, 2, 3, 4, 5, 6], help="初始展示的动作编号 (1-6)")
    ap.add_argument("--no-object", action="store_true", help="sim 模式下默认隐藏目标物体（空抓全行程）")
    ap.add_argument("--real-host", default="192.168.123.164", help="G1 Orin IP 地址 (real 模式)")
    ap.add_argument("--real-port", type=int, default=8765, help="G1 Orin HTTP 服务端口 (real 模式)")
    ap.add_argument("--side", choices=["right", "left", "both"], default="right", help="real 模式控制哪只手")
    ap.add_argument("--hold-pause", action="store_true", help="real 模式在 Stage 2 保压阶段暂停，方便递入实物测试")
    ap.add_argument("--speed-scale", type=float, default=1.0, help="real 模式时间倍率 (<1 更慢更柔和)")
    ap.add_argument("--export-html", type=str, default="", help="导出零依赖离线 3D 交互式 HTML Demo 路径")
    ap.add_argument("--export-preview", type=str, default="", help="导出 6x3 关键帧质检拼图 PNG 路径")
    ap.add_argument("--fps", type=float, default=12.0, help="HTML 导出动画帧率 (默认 12 fps)")
    ap.add_argument("--width", type=int, default=520, help="HTML 导出画幅宽度 (默认 520)")
    ap.add_argument("--height", type=int, default=390, help="HTML 导出画幅高度 (默认 390)")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    primitives = build_primitive_library()

    if args.export_html or args.export_preview:
        render_and_export(
            primitives=primitives,
            html_path=Path(args.export_html) if args.export_html else None,
            preview_path=Path(args.export_preview) if args.export_preview else None,
            width=args.width,
            height=args.height,
            fps=args.fps,
        )
        return

    if args.backend == "real":
        run_real_interactive(
            primitives=primitives,
            host=args.real_host,
            port=args.real_port,
            side=args.side,
            hold_pause=args.hold_pause,
            speed_scale=max(0.25, args.speed_scale),
        )
    else:
        run_sim_interactive(
            primitives=primitives,
            start_idx=args.primitive - 1,
            show_object=not args.no_object,
        )


if __name__ == "__main__":
    main()

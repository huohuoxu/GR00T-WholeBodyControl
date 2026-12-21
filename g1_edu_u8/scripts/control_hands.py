#!/usr/bin/env python3
"""Unified Sim / Real CLI controller and tactile monitor for BrainCo Revo2 5-finger hands.

Supports MuJoCo simulation (`--backend sim`), G1 Orin NX onboard HTTP server (`--backend orin`),
and PC ROS2 dual RS-485 hardware (`--backend real` via `ros2_stark_ws`) with identical 6-DOF channel ordering:
  [0] thumb_flex : 拇指屈伸 (0 ~ 1.04720 rad <-> 0 ~ 1000)
  [1] thumb_aux  : 拇指外展 (0 ~ 1.55334 rad <-> 0 ~ 1000)
  [2] index      : 食指屈伸 (0 ~ 1.41000 rad <-> 0 ~ 1000)
  [3] middle     : 中指屈伸 (0 ~ 1.41000 rad <-> 0 ~ 1000)
  [4] ring       : 无名指   (0 ~ 1.41000 rad <-> 0 ~ 1000)
  [5] pinky      : 小指屈伸 (0 ~ 1.41000 rad <-> 0 ~ 1000)
"""

import argparse
from pathlib import Path
import sys
import time
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from g1_edu_u8.revo2_hand import (  # noqa: E402
    FINGER_NAMES,
    JOINT_LABELS,
    PRESET_POSES_RAD,
    Revo2HandController,
    UPPER_LIMITS_RAD,
)


def print_state_summary(state: dict, title: str = ""):
    tag = f"[{title}] " if title else ""
    t_val = state.get("timestamp", 0.0)
    b_name = state.get("backend", "sim")
    print(f"=== Revo2 Hand State {tag}(backend={b_name}, t={t_val:.2f}s) ===")
    lq = state["left_q_rad"]
    rq = state["right_q_rad"]
    l1000 = state["left_pos_1000"]
    r1000 = state["right_pos_1000"]

    print("  Channel            :  " + "  ".join(f"{lbl:>10s}" for lbl in JOINT_LABELS))
    print("    Left  (rad)      :  " + "  ".join(f"{v:10.3f}" for v in lq))
    print("    Right (rad)      :  " + "  ".join(f"{v:10.3f}" for v in rq))
    print("    Left  (0~1000)   :  " + "  ".join(f"{int(v):10d}" for v in l1000))
    print("    Right (0~1000)   :  " + "  ".join(f"{int(v):10d}" for v in r1000))

    l_all = state.get("left_q_all", {})
    if l_all:
        print(
            f"  Mimic Distal (Left):  thumb_dist={l_all.get('left_thumb_distal_joint', 0):.3f}  "
            f"index_dist={l_all.get('left_index_distal_joint', 0):.3f}  "
            f"middle_dist={l_all.get('left_middle_distal_joint', 0):.3f}"
        )

    tf = state.get("touch_forces", {})
    unit = state.get("touch_unit", "N")
    if unit == "N":
        l_tf = "  ".join(f"{f}:{tf.get(f'left_{f}_touch', 0.0):5.2f}N" for f in FINGER_NAMES)
        r_tf = "  ".join(f"{f}:{tf.get(f'right_{f}_touch', 0.0):5.2f}N" for f in FINGER_NAMES)
    else:
        l_tf = "  ".join(f"{f}:{int(tf.get(f'left_{f}_touch', 0)):5d}" for f in FINGER_NAMES)
        r_tf = "  ".join(f"{f}:{int(tf.get(f'right_{f}_touch', 0)):5d}" for f in FINGER_NAMES)
    print(f"  Tactile Left ({unit:>3s}) :  {l_tf}")
    print(f"  Tactile Right({unit:>3s}) :  {r_tf}")
    print()


def run_demo(ctrl: Revo2HandController):
    print(f"启动 BrainCo Revo2 五指灵巧手自动演示 (backend={ctrl.backend_name})...\n")
    state = ctrl.set_pose("open", duration=0.5)
    print_state_summary(state, "1/5 五指张开 (open)")
    time.sleep(0.4)

    print(">>> 单指依次独立屈伸 (食指 -> 中指 -> 无名指 -> 小指 -> 拇指)...")
    for idx in [2, 3, 4, 5, 0]:
        pose = np.zeros(6)
        if idx == 0:
            pose[1] = 0.90  # thumb_aux (外展)
            pose[0] = 0.50  # thumb_flex (屈伸, 实机硬件安全上限 <= 500)
        else:
            pose[idx] = 1.35
        ctrl.smooth_move_rad(pose, pose, duration=0.35)
        ctrl.set_pose("open", duration=0.30)
    print_state_summary(ctrl.get_state(), "2/5 单指波浪完成")

    ctrl.set_pose("pinch", duration=0.8)
    time.sleep(0.2)
    print_state_summary(ctrl.get_state(), "3/5 拇指-食指对捏 (pinch - 观察指尖触觉读数)")
    time.sleep(0.6)

    ctrl.set_pose("fist", duration=0.8)
    time.sleep(0.2)
    print_state_summary(ctrl.get_state(), "4/5 五指握拳 (fist)")
    time.sleep(0.6)

    state = ctrl.set_pose("open", duration=0.7)
    print_state_summary(state, "5/5 恢复张开 (open)")


def run_interactive(ctrl: Revo2HandController):
    help_text = (
        "\n可用指令 (6通道顺序: [0]thumb_flex [1]thumb_aux [2]index [3]middle [4]ring [5]pinky):\n"
        "  open | pinch | ok | point | fist      -- 双手平滑切换预设手势\n"
        "  left <pose> | right <pose>            -- 单手独立切换手势 (例: left fist)\n"
        "  rad  both|left|right v0 v1 v2 v3 v4 v5 -- 按弧度控制 6 个通道\n"
        "  1000 both|left|right p0 p1 p2 p3 p4 p5 -- 按实机 Stark 千分比 (0~1000) 控制 6 个通道\n"
        "  wave                                  -- 运行自动演示序列\n"
        "  status                                -- 读取当前关节角与 10 指尖触觉数据\n"
        "  help                                  -- 查看帮助\n"
        "  q / quit                              -- 退出\n"
    )
    print_state_summary(ctrl.get_state(), "已连接 Revo2 控制器")
    print(help_text)

    while True:
        try:
            line = input(f"revo2({ctrl.backend_name})> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        parts = line.split()
        cmd = parts[0].lower()

        if cmd in ("q", "quit", "exit"):
            break
        elif cmd == "help":
            print(help_text)
        elif cmd == "status":
            print_state_summary(ctrl.get_state(), "实时状态")
        elif cmd == "wave":
            run_demo(ctrl)
        elif cmd in PRESET_POSES_RAD:
            ctrl.set_pose(cmd, side="both", duration=0.6)
            time.sleep(0.1)
            print_state_summary(ctrl.get_state(), cmd)
        elif cmd in ("left", "right") and len(parts) == 2 and parts[1].lower() in PRESET_POSES_RAD:
            ctrl.set_pose(parts[1].lower(), side=cmd, duration=0.6)
            time.sleep(0.1)
            print_state_summary(ctrl.get_state(), f"{cmd} {parts[1]}")
        elif cmd in ("rad", "1000") and len(parts) == 8 and parts[1].lower() in ("both", "left", "right"):
            try:
                vals = np.array([float(x) for x in parts[2:8]], dtype=np.float64)
            except ValueError:
                print("请输入 6 个数值。")
                continue
            if cmd == "1000":
                vals = np.clip(vals / 1000.0, 0.0, 1.0) * UPPER_LIMITS_RAD
            side = parts[1].lower()
            l_g = vals if side in ("both", "left") else None
            r_g = vals if side in ("both", "right") else None
            ctrl.smooth_move_rad(l_g, r_g, duration=0.6)
            time.sleep(0.1)
            print_state_summary(ctrl.get_state(), f"{cmd} {side}")
        else:
            print("未知指令，输入 `help` 查看说明。")


def main():
    parser = argparse.ArgumentParser(description="Unified Sim/Real BrainCo Revo2 Hand Controller")
    parser.add_argument(
        "--backend",
        choices=["sim", "orin", "real"],
        default="sim",
        help="Control backend: 'sim' (MuJoCo ZMQ), 'orin' (G1 Orin HTTP :8765), or 'real' (PC ROS2 Stark RS-485)",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Sim ZMQ host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=5560, help="Sim ZMQ port (default: 5560)")
    parser.add_argument("--orin-host", default="192.168.123.164", help="G1 Orin HTTP host (default: 192.168.123.164)")
    parser.add_argument("--orin-port", type=int, default=8765, help="G1 Orin HTTP port (default: 8765)")
    parser.add_argument(
        "--mode",
        choices=["demo", "interactive"],
        default="demo",
        help="Execution mode when --pose is omitted (default: demo)",
    )
    parser.add_argument(
        "--pose",
        choices=list(PRESET_POSES_RAD.keys()),
        default=None,
        help="Execute a single preset pose (open/pinch/ok/point/fist) and exit",
    )
    args = parser.parse_args()

    try:
        ctrl = Revo2HandController(
            backend=args.backend,
            host=args.host,
            port=args.port,
            orin_host=args.orin_host,
            orin_port=args.orin_port,
        )
    except RuntimeError as exc:
        print(f"错误: {exc}", file=sys.stderr)
        sys.exit(1)

    try:
        if args.pose is not None:
            ctrl.set_pose(args.pose, side="both", duration=0.7)
            time.sleep(0.15)
            print_state_summary(ctrl.get_state(), f"pose={args.pose}")
        elif args.mode == "interactive":
            run_interactive(ctrl)
        else:
            run_demo(ctrl)
    except RuntimeError as exc:
        print(f"错误: {exc}", file=sys.stderr)
        sys.exit(1)
    finally:
        ctrl.close()


if __name__ == "__main__":
    main()

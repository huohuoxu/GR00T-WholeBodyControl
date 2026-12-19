#!/usr/bin/env bash
# g1_edu_u8/setup_revo2.sh
# 纯增量配置脚本：在已按官方 SONIC 流程配好基座环境的基础上，
# 增量拉取/校验 G1 EDU U8 + 强脑 Revo2 双子模块资产，并可选编译实机双 485 ROS2 灵巧手驱动。
#
# 用法:
#   bash g1_edu_u8/setup_revo2.sh          # 仿真增量配置（同步双子模块 + 校验48个网格软链接 + 基座体检）
#   bash g1_edu_u8/setup_revo2.sh --real   # 实机增量配置（额外下载 libbc_stark_sdk 并 colcon 编译双485驱动）

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
BUILD_REAL=false

for arg in "$@"; do
    case "$arg" in
        --real)
            BUILD_REAL=true
            ;;
        -h|--help)
            echo "用法:"
            echo "  bash g1_edu_u8/setup_revo2.sh          # 仿真增量配置（同步双子模块 + 校验软链接）"
            echo "  bash g1_edu_u8/setup_revo2.sh --real   # 实机增量配置（额外下载 Stark SDK 并编译 ROS2 双485驱动）"
            exit 0
            ;;
        *)
            echo "[ERROR] 未知参数: $arg (使用 --help 查看说明)"
            exit 1
            ;;
    esac
done

cd "$REPO_ROOT"

echo "══════════════════════════════════════════════════════════════════"
echo "  [1/3] 同步 BrainCo 强脑灵巧手双 Git 子模块"
echo "══════════════════════════════════════════════════════════════════"
git -c http.version=HTTP/1.1 submodule update --init --recursive \
    external_dependencies/revo2_description \
    external_dependencies/unitree-g1-brainco-hand

echo "[OK] revo2_description       @ $(git -C external_dependencies/revo2_description rev-parse --short HEAD)"
echo "[OK] unitree-g1-brainco-hand @ $(git -C external_dependencies/unitree-g1-brainco-hand rev-parse --short HEAD)"

echo ""
echo "══════════════════════════════════════════════════════════════════"
echo "  [2/3] 校验/自愈 48 个 Revo2 3D 网格软链接"
echo "══════════════════════════════════════════════════════════════════"
G1_MESH_DIR="$REPO_ROOT/gear_sonic/data/robot_model/model_data/g1/meshes"
COUNT=0
for stl in \
    external_dependencies/revo2_description/meshes/revo2_left_hand/*.STL \
    external_dependencies/revo2_description/meshes/revo2_right_hand/*.STL; do
    bn="$(basename "$stl")"
    link_path="$G1_MESH_DIR/revo2_${bn}"
    ln -sfn "../../../../../../$stl" "$link_path"
    if [ ! -r "$link_path" ]; then
        echo "[ERROR] 软链接目标不可读: $link_path"
        exit 1
    fi
    COUNT=$((COUNT + 1))
done
echo "[OK] 已就绪并校验 $COUNT 个 Revo2 STL 网格软链接 (含 10 指尖触觉垫网格)"

echo ""
echo "══════════════════════════════════════════════════════════════════"
echo "  [3/3] 检查第一阶段官方 SONIC 基座环境状态"
echo "══════════════════════════════════════════════════════════════════"
if [ -x "$REPO_ROOT/.venv_sim/bin/python" ]; then
    echo "[OK] MuJoCo 仿真虚拟环境 (.venv_sim) 已就绪"
else
    echo "[WARN] 尚未检测到 .venv_sim -> 请先按官方流程执行: bash install_scripts/install_mujoco_sim.sh"
fi

if [ -f "$REPO_ROOT/gear_sonic_deploy/policy/release/model_decoder.onnx" ] && \
   [ -f "$REPO_ROOT/gear_sonic_deploy/planner/target_vel/V2/planner_sonic.onnx" ]; then
    echo "[OK] SONIC 部署 ONNX 策略与 Planner 权重已就绪"
else
    echo "[WARN] 尚未检测到完整 ONNX 权重 -> 请执行: python download_from_hf.py"
fi

if [ -x "$REPO_ROOT/gear_sonic_deploy/target/release/g1_deploy_onnx_ref" ]; then
    echo "[OK] SONIC C++ 部署程序 (g1_deploy_onnx_ref) 已编译"
else
    echo "[WARN] 尚未编译 g1_deploy_onnx_ref -> 请进入 gear_sonic_deploy/ 按官方流程编译 (just build)"
fi

if [ "$BUILD_REAL" = true ]; then
    echo ""
    echo "══════════════════════════════════════════════════════════════════"
    echo "  [实机增量] 下载强脑 Stark SDK 并编译 ROS2 双 485 灵巧手驱动"
    echo "══════════════════════════════════════════════════════════════════"
    if [ ! -f "/opt/ros/humble/setup.bash" ]; then
        echo "[ERROR] 未检测到 /opt/ros/humble/setup.bash！实机灵巧手驱动依赖 Ubuntu 22.04 ROS2 Humble。"
        exit 1
    fi

    STARK_WS="$REPO_ROOT/external_dependencies/unitree-g1-brainco-hand/ros2_stark_ws"
    (
        # 隔离 Python 虚拟环境 / Conda 变量，确保 colcon 使用系统 ROS2 Python 3.10
        unset VIRTUAL_ENV PYTHONHOME PYTHONPATH
        for var in $(env | grep -i conda | cut -d= -f1 2>/dev/null || true); do
            unset "$var" 2>/dev/null || true
        done
        export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"

        cd "$STARK_WS"
        echo "[INFO] 正在下载匹配当前架构的 libbc_stark_sdk 动态库..."
        bash ./download-lib.sh

        # shellcheck disable=SC1091
        source /opt/ros/humble/setup.bash
        echo "[INFO] 正在编译 ros2_stark_msgs 与 ros2_stark_controller_new ..."
        colcon build --packages-select ros2_stark_msgs ros2_stark_controller_new
    )
    echo "[OK] 实机强脑双 485 ROS2 驱动编译完成 ($STARK_WS/install)"
fi

echo ""
echo "✅ G1 EDU U8 + BrainCo Revo2 增量环境配置完成！详见 g1_edu_u8/README.md"

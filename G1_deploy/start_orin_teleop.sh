#!/usr/bin/env bash
# ==============================================================================
# Unitree G1 Orin NX 一键启动脚本（Revo2 双手 + Gemini 335 RGB-D + 双腕）
# 存放位置（Orin 上）: /home/unitree/g1-bringup/start_orin_teleop.sh
# 用法:
#   bash /home/unitree/g1-bringup/start_orin_teleop.sh             # 默认：双手 + 头部 RGB-D + 双腕
#   bash /home/unitree/g1-bringup/start_orin_teleop.sh --head-only # 双手 + 头部彩色（无深度、无双腕）
#   bash /home/unitree/g1-bringup/start_orin_teleop.sh --no-camera # 仅双手（不开相机）
# ==============================================================================
set -euo pipefail

PORT="${ORIN_PORT:-8765}"
PYTHON_BIN="/home/unitree/miniconda3/envs/g1-sdk311/bin/python"
SERVER_PY="/home/unitree/g1-bringup/g1_onboard_server.py"
CAMERA_ARGS=(--hands-only --tri-cameras)
EXTRA_ARGS=()

for arg in "$@"; do
    case "$arg" in
        --no-camera|--hands-only)
            CAMERA_ARGS=(--hands-only)
            ;;
        --head-only|--head-camera)
            CAMERA_ARGS=(--hands-only --head-camera)
            ;;
        --tri-cameras)
            CAMERA_ARGS=(--hands-only --tri-cameras)
            ;;
        --full-cameras)
            CAMERA_ARGS=()
            ;;
        -h|--help)
            echo "用法: bash $0 [--tri-cameras(默认) | --head-only | --no-camera | --full-cameras]"
            exit 0
            ;;
        *)
            EXTRA_ARGS+=("$arg")
            ;;
    esac
done

echo "=================================================================="
echo "  Unitree G1 Orin NX 遥操机载一键启动 (Revo2 双手 / Gemini 335 / Abham 双腕)"
echo "=================================================================="

if [ ! -x "$PYTHON_BIN" ]; then
    echo "[ERROR] 未找到预装环境: $PYTHON_BIN" >&2
    exit 1
fi
if [ ! -f "$SERVER_PY" ]; then
    echo "[ERROR] 未找到机载服务脚本: $SERVER_PY" >&2
    exit 1
fi

# 只检查 Python 依赖，不在旧服务仍持有设备时打开相机。
if [[ "${CAMERA_ARGS[*]}" != "--hands-only" ]] && ! "$PYTHON_BIN" -c 'import cv2, numpy, pyorbbecsdk'; then
    echo "[ERROR] 请按 G1_deploy/README.md 在 g1-sdk311 中检查 Gemini 335 SDK (pyorbbecsdk2)。" >&2
    exit 1
fi

# 1. 若 systemd 永久自启动服务正在运行，先提示/停止，避免与前台模式争抢串口和 8765 端口
if command -v systemctl >/dev/null 2>&1 && systemctl is-active --quiet g1-onboard-teleop.service 2>/dev/null; then
    echo "[Orin] 检测到 systemd 自启动服务 g1-onboard-teleop.service 正在后台运行！"
    echo "       如需后台重启：sudo systemctl restart g1-onboard-teleop.service"
    echo "       正在尝试临时停止后台服务以便前台运行（需要 sudo）..."
    sudo systemctl stop g1-onboard-teleop.service
fi

# 2. 安全清理任何残留的旧 g1_onboard_server.py（绝不误杀当前脚本）
OLD_PIDS=$(pgrep -f '[g]1_onboard_server\.py' || true)
if [ -n "$OLD_PIDS" ]; then
    echo "[Orin] 检测到残留 g1_onboard_server.py (PID: $OLD_PIDS)，正在停止并释放串口..."
    kill $OLD_PIDS 2>/dev/null || true
    for _ in 1 2 3 4 5; do
        sleep 0.5
        if ! pgrep -f '[g]1_onboard_server\.py' >/dev/null 2>&1; then
            break
        fi
    done
    # 若旧进程卡在 V4L2 阻塞读中，强制清理确保端口与串口释放
    STILL_PIDS=$(pgrep -f '[g]1_onboard_server\.py' || true)
    if [ -n "$STILL_PIDS" ]; then
        echo "[Orin] 旧进程未响应 SIGTERM，执行 SIGKILL 清理 ($STILL_PIDS)..."
        kill -9 $STILL_PIDS 2>/dev/null || true
        sleep 1
    fi
fi

# 3. 诊断信息；头部由 SDK 按 USB VID:PID 选择，不按视频节点编号选择
echo "[Orin] 检测强脑 RS-485 串口:"
ls -la /dev/ttyCH343USB* 2>/dev/null || echo "  (未发现 /dev/ttyCH343USB*，请检查强脑手供电灯)"
if command -v lsusb >/dev/null; then
    echo "[Orin] Gemini 335 (USB 2bc5:0800):"
    lsusb -d 2bc5:0800 || echo "  (未发现 Gemini 335)"
fi
echo "[Orin] 双腕视频节点:"
ls -l /dev/g1_cam_left_wrist /dev/g1_cam_right_wrist 2>/dev/null || true

EXTRA_ARGS=(--port "$PORT" "${CAMERA_ARGS[@]}" "${EXTRA_ARGS[@]}")
echo "[Orin] 启动参数: ${EXTRA_ARGS[*]}"
echo "[Orin] 提示: 按 Ctrl+C 可干净退出。"
echo "------------------------------------------------------------------"

exec "$PYTHON_BIN" -u "$SERVER_PY" "${EXTRA_ARGS[@]}"

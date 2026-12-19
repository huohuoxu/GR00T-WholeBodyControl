#!/usr/bin/env bash
# ==============================================================================
# G1 Orin 机载服务永久开机自启动安装脚本 (systemd + 摄像头 udev 固定映射)
# 在 G1 Orin (192.168.123.164) 上运行一次即可永久生效：
#   bash /home/unitree/g1-bringup/install_orin_autostart.sh
# 卸载/停用自启动：
#   bash /home/unitree/g1-bringup/install_orin_autostart.sh --uninstall
#
# 安全说明：
#   g1_onboard_server.py --port 8765 --hands-only --tri-cameras 启动时为纯只读初始化
#   （ZERO MOTOR MOTION，绝不向躯干或灵巧手发送任何动作指令），只等待 HTTP 请求与采集相机流。
# ==============================================================================
set -euo pipefail

SERVICE_NAME="g1-onboard-teleop.service"
UNIT_PATH="/etc/systemd/system/${SERVICE_NAME}"
ORIN_DIR="/home/unitree/g1-bringup"
PYTHON_BIN="/home/unitree/miniconda3/envs/g1-sdk311/bin/python"
SERVER_PY="${ORIN_DIR}/g1_onboard_server.py"
UDEV_SCRIPT="${ORIN_DIR}/setup_orin_camera_udev.sh"
PORT="${ORIN_PORT:-8765}"
EXTRA_ARGS="--port ${PORT} --hands-only --tri-cameras"
ACTION="install"

for arg in "$@"; do
    case "$arg" in
        --uninstall|--disable) ACTION="uninstall" ;;
        --head-only) EXTRA_ARGS="--port ${PORT} --hands-only --head-camera" ;;
        --no-camera) EXTRA_ARGS="--port ${PORT} --hands-only" ;;
        --tri-cameras) EXTRA_ARGS="--port ${PORT} --hands-only --tri-cameras" ;;
        -h|--help)
            echo "用法: bash $0 [--tri-cameras(默认) | --head-only | --no-camera | --uninstall]"
            exit 0
            ;;
    esac
done

if [ "$ACTION" = "uninstall" ]; then
    echo "[Autostart] 正在停用并移除 ${SERVICE_NAME}..."
    sudo systemctl disable --now "${SERVICE_NAME}" 2>/dev/null || true
    sudo rm -f "${UNIT_PATH}"
    sudo systemctl daemon-reload
    echo "[Autostart] ✅ 已移除开机自启动。"
    exit 0
fi

echo "=================================================================="
echo "  Unitree G1 Orin 永久开机自启动安装 (udev 固定映射 + systemd 服务)"
echo "=================================================================="

if [ ! -x "$PYTHON_BIN" ]; then
    echo "[ERROR] 未找到预装环境: $PYTHON_BIN" >&2
    exit 1
fi
if [ ! -f "$SERVER_PY" ]; then
    echo "[ERROR] 未找到机载服务脚本: $SERVER_PY" >&2
    exit 1
fi

# 1. 先安装并触发三摄厂商+序列号 udev 持久化规则
if [ -f "$UDEV_SCRIPT" ]; then
    bash "$UDEV_SCRIPT"
else
    echo "[WARN] 未找到 $UDEV_SCRIPT，跳过 udev 规则安装。"
fi

# 2. 停止已有服务与手动残留进程，释放强脑手串口和 8765 端口
echo ""
echo "[Autostart] 清理旧进程并安装 systemd 服务 ${UNIT_PATH}..."
sudo systemctl stop "${SERVICE_NAME}" 2>/dev/null || true
OLD_PIDS=$(pgrep -f '[g]1_onboard_server\.py' || true)
if [ -n "$OLD_PIDS" ]; then
    echo "[Autostart] 停止手动运行中的旧 g1_onboard_server.py (PID: $OLD_PIDS)..."
    kill $OLD_PIDS 2>/dev/null || true
    sleep 1
    STILL_PIDS=$(pgrep -f '[g]1_onboard_server\.py' || true)
    if [ -n "$STILL_PIDS" ]; then
        sudo kill -9 $STILL_PIDS 2>/dev/null || true
        sleep 1
    fi
fi

# 3. 写入 systemd unit 文件
TMP_UNIT="/tmp/${SERVICE_NAME}.generated"
cat > "$TMP_UNIT" <<EOF
[Unit]
Description=Unitree G1 EDU U8 Onboard Teleop Server (Revo2 Hands + Tri-Cameras)
After=network-online.target multi-user.target
Wants=network-online.target

[Service]
Type=simple
User=unitree
Group=unitree
SupplementaryGroups=dialout video
WorkingDirectory=${ORIN_DIR}
Environment=PYTHONUNBUFFERED=1
ExecStart=${PYTHON_BIN} -u ${SERVER_PY} ${EXTRA_ARGS}
Restart=always
RestartSec=3
KillMode=control-group
TimeoutStopSec=5
StandardOutput=journal
StandardError=journal

[Install]
WantedBy=multi-user.target
EOF

sudo cp "$TMP_UNIT" "$UNIT_PATH"
sudo chmod 644 "$UNIT_PATH"
sudo systemctl daemon-reload
sudo systemctl enable "${SERVICE_NAME}"
sudo systemctl restart "${SERVICE_NAME}"

# 4. 等待服务启动并验证 /health
echo "[Autostart] 等待 http://127.0.0.1:${PORT}/health 就绪..."
READY=0
for _ in 1 2 3 4 5 6 7 8 9 10; do
    if curl -sS --max-time 1 "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
        READY=1
        break
    fi
    sleep 1
done

echo ""
echo "[Autostart] systemd 状态:"
sudo systemctl status "${SERVICE_NAME}" --no-pager -l | head -n 20 || true

echo ""
if [ "$READY" -eq 1 ]; then
    echo "[Autostart] ✅ 机载服务已永久加入开机自启动，当前实时 /health:"
    curl -sS --max-time 2 "http://127.0.0.1:${PORT}/health" | python3 -m json.tool
else
    echo "[WARN] 服务尚未在 10s 内响应 /health，请查看日志: journalctl -u ${SERVICE_NAME} -n 50 --no-pager"
    journalctl -u "${SERVICE_NAME}" -n 25 --no-pager || true
fi

echo ""
echo "=================================================================="
echo "  常用维护命令（在 Orin 上）："
echo "    查看状态: sudo systemctl status ${SERVICE_NAME}"
echo "    查看日志: journalctl -u ${SERVICE_NAME} -f"
echo "    重启服务: sudo systemctl restart ${SERVICE_NAME}"
echo "    停用自启: bash ${ORIN_DIR}/install_orin_autostart.sh --uninstall"
echo "=================================================================="

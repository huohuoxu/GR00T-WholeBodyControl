#!/usr/bin/env bash
# ==============================================================================
# 本机一键同步、配置永久自启动或重启 Unitree G1 Orin 机载服务
# 用法:
#   ./G1_deploy/deploy_and_start_orin.sh --install-autostart   # 同步 + 配置 Gemini 335 与双腕 udev + 配永久开机自启动(推荐首次一次性安装)
#   ./G1_deploy/deploy_and_start_orin.sh                       # 同步最新版并自动重启 systemd 服务（或前台启动）
#   ./G1_deploy/deploy_and_start_orin.sh --no-sync             # 跳过 scp，直接重启/启动
#   ./G1_deploy/deploy_and_start_orin.sh --setup-udev          # 同步 + 迁移 Gemini 335 与双腕 udev 规则 + 重启/启动
#   ./G1_deploy/deploy_and_start_orin.sh --uninstall-autostart # 停用并移除开机自启动
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ORIN_USER="${ORIN_USER:-unitree}"
ORIN_HOST="${ORIN_HOST:-192.168.123.164}"
ORIN_DIR="/home/unitree/g1-bringup"

DO_SYNC=1
SETUP_UDEV=0
INSTALL_AUTOSTART=0
UNINSTALL_AUTOSTART=0
FORCE_FOREGROUND=0
REMOTE_ARGS=()
for arg in "$@"; do
    case "$arg" in
        --no-sync) DO_SYNC=0 ;;
        --sync) DO_SYNC=1 ;;
        --setup-udev) SETUP_UDEV=1 ;;
        --install-autostart|--autostart) INSTALL_AUTOSTART=1 ;;
        --uninstall-autostart) UNINSTALL_AUTOSTART=1 ;;
        --foreground) FORCE_FOREGROUND=1 ;;
        -h|--help)
            echo "用法: $0 [--install-autostart | --uninstall-autostart] [--sync | --no-sync] [--setup-udev] [--foreground] [--tri-cameras | --head-only | --no-camera]"
            exit 0
            ;;
        *) REMOTE_ARGS+=("$arg") ;;
    esac
done

echo "[PC->Orin] 检查 G1 Orin ($ORIN_HOST) 连通性..."
if ! ping -c 1 -W 1 "$ORIN_HOST" >/dev/null 2>&1; then
    echo "[ERROR] 无法 ping 通 $ORIN_HOST，请检查本机有线网口、路由和 G1 电源！" >&2
    exit 1
fi

if [ "$UNINSTALL_AUTOSTART" -eq 1 ]; then
    echo "[PC->Orin] 正在 Orin 上移除开机自启动..."
    exec ssh -t "$ORIN_USER@$ORIN_HOST" "bash $ORIN_DIR/install_orin_autostart.sh --uninstall"
fi

# ssh 会让远端 shell 再解析一次参数。保留参数边界，避免拼接原始输入。
REMOTE_FLAGS=""
if (( ${#REMOTE_ARGS[@]} )); then
    printf -v REMOTE_FLAGS ' %q' "${REMOTE_ARGS[@]}"
fi

if [ "$DO_SYNC" -eq 1 ]; then
    echo "[PC->Orin] 正在同步最新机载脚本到 $ORIN_USER@$ORIN_HOST:$ORIN_DIR ..."
    scp \
        "$SCRIPT_DIR/g1_onboard_server.py" \
        "$SCRIPT_DIR/start_orin_teleop.sh" \
        "$SCRIPT_DIR/setup_orin_camera_udev.sh" \
        "$SCRIPT_DIR/install_orin_autostart.sh" \
        "$ORIN_USER@$ORIN_HOST:$ORIN_DIR/"
fi

if [ "$INSTALL_AUTOSTART" -eq 1 ]; then
    echo "[PC->Orin] 正在 Orin 上安装 Gemini 335 权限与双腕软链 + systemd 永久开机自启动..."
    exec ssh -t "$ORIN_USER@$ORIN_HOST" \
        "bash $ORIN_DIR/install_orin_autostart.sh${REMOTE_FLAGS}"
fi

if [ "$SETUP_UDEV" -eq 1 ]; then
    echo "[PC->Orin] 正在 Orin 上安装 Gemini 335 权限、双腕软链与 USB 电源规则..."
    ssh -t "$ORIN_USER@$ORIN_HOST" "bash $ORIN_DIR/setup_orin_camera_udev.sh"
fi

if [ "$FORCE_FOREGROUND" -eq 0 ]; then
    echo "[PC->Orin] 检查 Orin 是否已启用 systemd 后台自启动服务..."
    exec ssh -t "$ORIN_USER@$ORIN_HOST" "set -o pipefail; \
        if systemctl is-enabled --quiet g1-onboard-teleop.service 2>/dev/null; then \
            echo '[Orin] 检测到永久自启动服务已启用，正在重启 g1-onboard-teleop.service...'; \
            sudo systemctl restart g1-onboard-teleop.service && \
            curl --noproxy '*' -fsS --retry 10 --retry-delay 1 --retry-connrefused --max-time 3 \
                http://127.0.0.1:8765/health | python3 -m json.tool; \
        else \
            bash $ORIN_DIR/start_orin_teleop.sh${REMOTE_FLAGS}; \
        fi"
else
    echo "[PC->Orin] 前台启动 Orin 机载服务 (SSH PTY，按 Ctrl+C 可随时停止)..."
    exec ssh -t "$ORIN_USER@$ORIN_HOST" "bash $ORIN_DIR/start_orin_teleop.sh${REMOTE_FLAGS}"
fi

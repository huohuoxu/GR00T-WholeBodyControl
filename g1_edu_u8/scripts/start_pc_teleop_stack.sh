#!/usr/bin/env bash
# ==============================================================================
# 本机一键启动脚本 1 — 遥操外设全家桶（非运控，绝不动机器人身体！）
# 统一拉起并托管：
#   1. XRoboToolkit RoboticsServiceProcess (:60061，若未运行则自动启动)
#   2. [FPV ] 第一视角 720p@30fps 图传 (pico_g1_fpv_streamer.py -> :13579)
#   3. [PICO] PICO 全身动捕服务 (pico_manager_thread_server.py -> :5556 + UDP :5561)
#   4. [HAND] Revo2 强脑五指灵巧手桥接 (pico_revo2_hand_bridge.py -> Orin :8765 / Sim :5560)
#
# 用法:
#   ./g1_edu_u8/scripts/start_pc_teleop_stack.sh                  # 真机默认（FPV + PICO + 强脑手）
#   ./g1_edu_u8/scripts/start_pc_teleop_stack.sh --tactile-guard  # 真机 + 指尖触觉限力
#   ./g1_edu_u8/scripts/start_pc_teleop_stack.sh --no-fpv         # 真机不启图传
#   ./g1_edu_u8/scripts/start_pc_teleop_stack.sh --mode sim       # 仿真模式（配合 run_sim_loop.py）
#
# 退出：直接按一次 Ctrl+C，自动安全退出全部子进程并将双手归位自然全张开！
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
LOG_DIR="/tmp/sonic_teleop_logs"
mkdir -p "$LOG_DIR"

MODE="real"
ENABLE_FPV=1
FPV_SOURCE="auto"
FPV_STEREO="sbs"
FPV_LAYOUT="auto"
FPV_BITRATE="${G1_FPV_BITRATE:-3500000}"
WRIST_SCALE="0.25"
ROTATE_LEFT="180"
ROTATE_RIGHT="180"
CROSSHAIR=1
TACTILE_GUARD=0
HAND_CONTROL_MODE="auto"
GRIP_PRIMITIVE="cylinder_power"
TRIGGER_PRIMITIVE="spherical_apple"
NO_FORCE_HOLD=0
FORCE_SCALE="1.0"
AUTO_CALIBRATE_TOUCH=0
HAND_CONTROL_PORT="5562"
HAND_IDLE_POSE="open"
HAND_PINCH_STYLE="tripod"
POSE_TRANSITION_SEC="1.5"
REAL_HOST="${ORIN_HOST:-192.168.123.164}"
REAL_PORT="${ORIN_PORT:-8765}"
# 命令行和调用方的选择优先；激活 sonic 后再读取本机环境中的默认网卡。
NET_IFACE="${G1_NET_IFACE:-}"
WIFI_IFACE="${G1_WIFI_IFACE:-}"

while [ $# -gt 0 ]; do
    case "$1" in
        --mode) MODE="$2"; shift 2 ;;
        sim) MODE="sim"; shift ;;
        real) MODE="real"; shift ;;
        --no-fpv) ENABLE_FPV=0; shift ;;
        --fpv-source) FPV_SOURCE="$2"; shift 2 ;;
        --stereo) FPV_STEREO="$2"; shift 2 ;;
        --layout) FPV_LAYOUT="$2"; shift 2 ;;
        --fpv-bitrate) FPV_BITRATE="$2"; shift 2 ;;
        --wrist-scale) WRIST_SCALE="$2"; shift 2 ;;
        --rotate-left) ROTATE_LEFT="$2"; shift 2 ;;
        --rotate-right) ROTATE_RIGHT="$2"; shift 2 ;;
        --no-crosshair) CROSSHAIR=0; shift ;;
        --tactile-guard) TACTILE_GUARD=1; shift ;;
        --hand-mode|--control-mode) HAND_CONTROL_MODE="$2"; shift 2 ;;
        --grip-primitive) GRIP_PRIMITIVE="$2"; shift 2 ;;
        --trigger-primitive) TRIGGER_PRIMITIVE="$2"; shift 2 ;;
        --no-force-hold) NO_FORCE_HOLD=1; shift ;;
        --force-scale) FORCE_SCALE="$2"; shift 2 ;;
        --auto-calibrate-touch) AUTO_CALIBRATE_TOUCH=1; shift ;;
        --hand-control-port) HAND_CONTROL_PORT="$2"; shift 2 ;;
        --hand-pregrasp) HAND_IDLE_POSE="pregrasp"; shift ;;
        --hand-twofinger) HAND_PINCH_STYLE="twofinger"; shift ;;
        --pose-transition-sec) POSE_TRANSITION_SEC="$2"; shift 2 ;;
        --real-host) REAL_HOST="$2"; shift 2 ;;
        --iface) NET_IFACE="$2"; shift 2 ;;
        -h|--help)
            sed -n '2,20p' "$0"
            echo "三摄布局选项: --layout auto|pip|dock|head  --wrist-scale 0.25  --rotate-left 0|90|180|270  --rotate-right 0|90|180|270"
            echo "灵巧手原语选项: --hand-mode auto|primitive|position  --grip-primitive p1..p6  --trigger-primitive p1..p6"
            echo "               --no-force-hold  --force-scale 1.0  --auto-calibrate-touch  --hand-control-port 5562"
            echo "平滑过渡选项: --pose-transition-sec 1.5 (A+X / B+Y 进入 POSE 时上肢平滑过渡秒数)"
            exit 0
            ;;
        *)
            echo "[ERROR] 未知参数: $1 (使用 --help 查看用法)" >&2
            exit 1
            ;;
    esac
done

if [ "$MODE" = "sim" ] && [ "$FPV_SOURCE" = "auto" ]; then
    FPV_SOURCE="sim"
elif [ "$MODE" = "real" ] && [ "$FPV_SOURCE" = "auto" ]; then
    # 本机 G1 EDU U8 已更换为 Orin 直采 Gemini 335（无旧 DDS frontvideostream），直指 orin 支持冷启动自动重连
    FPV_SOURCE="orin"
fi

# 自动激活 Miniconda/Anaconda sonic 环境；若本机无 sonic 环境则回退仓库内 .venv_teleop / .venv_sim
CONDA_ENV_NAME="${SONIC_CONDA_ENV:-sonic}"
CONDA_SH=""
for cand in "${CONDA_SH_OVERRIDE:-}" "$HOME/miniconda3/etc/profile.d/conda.sh" "$HOME/anaconda3/etc/profile.d/conda.sh"; do
    if [ -n "$cand" ] && [ -f "$cand" ]; then
        CONDA_SH="$cand"
        break
    fi
done
ENV_ACTIVATED=0
if [ -n "$CONDA_SH" ]; then
    set +u
    # shellcheck disable=SC1090
    source "$CONDA_SH"
    if conda activate "$CONDA_ENV_NAME" >/dev/null 2>&1; then
        ENV_ACTIVATED=1
    fi
    set -u
fi
if [ "$ENV_ACTIVATED" -eq 0 ]; then
    for vcand in "$REPO_ROOT/.venv_teleop/bin/activate" "$REPO_ROOT/.venv_sim/bin/activate"; do
        if [ -f "$vcand" ]; then
            set +u
            # shellcheck disable=SC1090
            source "$vcand"
            set -u
            ENV_ACTIVATED=1
            break
        fi
    done
fi
if [ -z "$NET_IFACE" ]; then
    AUTO_NET=$(ip -4 -o addr show 2>/dev/null | awk '$4 ~ /^192\.168\.123\./ {print $2; exit}' || true)
    NET_IFACE="${AUTO_NET:-${G1_NET_IFACE:-enp46s0}}"
fi
if [ -z "$WIFI_IFACE" ]; then
    AUTO_WIFI=$(ip -4 -o addr show scope global 2>/dev/null | awk '$2 ~ /^wl/ {print $2; exit}' || true)
    WIFI_IFACE="${AUTO_WIFI:-${G1_WIFI_IFACE:-wlp0s20f3}}"
fi
cd "$REPO_ROOT"

# 彩色前缀工具（将各进程日志写入独立文件并汇聚到主终端）
C_FPV='\033[1;36m'
C_PICO='\033[1;33m'
C_HAND='\033[1;32m'
C_RST='\033[0m'

echo "========================================================================"
echo "  本机一键遥操外设全家桶 (非运控 | mode=$MODE | fpv=$ENABLE_FPV)"
echo "  日志目录 : $LOG_DIR/{fpv,pico,hand}.log"
echo "  安全退出 : 按一次 Ctrl+C 自动全停止并恢复双强脑手自然全张开"
echo "========================================================================"

# 1. 安全清理旧的非运控残留进程（绝不触碰 g1_deploy_onnx_ref 与 RoboticsServiceProcess！）
for pat in '[p]ico_g1_fpv_streamer\.py' '[p]ico_manager_thread_server\.py' '[p]ico_revo2_hand_bridge\.py'; do
    old_pids=$(pgrep -f "$pat" || true)
    if [ -n "$old_pids" ]; then
        echo "[Stack] 清理残留进程 ($pat): $old_pids"
        kill $old_pids 2>/dev/null || true
    fi
done
sleep 0.6

# 2. 确保 XRoboToolkit PC Service (RoboticsServiceProcess :60061) 正在运行
# (注意 Linux /proc/pid/comm 最多 15 字符会被截断成 RoboticsService，须用 pgrep -f 匹配完整命令行)
if ! pgrep -f '[R]oboticsServiceProcess' >/dev/null 2>&1; then
    echo "[Stack] 启动本地 XRoboToolkit PC Service (RoboticsServiceProcess)..."
    nohup bash /opt/apps/roboticsservice/runService.sh >"$LOG_DIR/robotics_service.log" 2>&1 &
    sleep 1.5
fi
if pgrep -f '[R]oboticsServiceProcess' >/dev/null 2>&1; then
    echo "[Stack] ✅ RoboticsServiceProcess 已在线 (:60061)"
else
    echo "[WARN] RoboticsServiceProcess 未检测到，请检查 /opt/apps/roboticsservice/runService.sh"
fi

# 2b. 补齐 wlo* 无线网卡 UDP :29888 自动发现广播（修复官方服务将 wlo1 误判为 lo 的问题，使头显自动弹窗连入）
WIFI_IP=$(ip -4 -o addr show dev "$WIFI_IFACE" scope global 2>/dev/null |
    awk 'NR == 1 {split($4, ip, "/"); print ip[1]}' || true)
BEACON_SCRIPT="$SCRIPT_DIR/xrt_wifi_beacon.py"
if [ ! -f "$BEACON_SCRIPT" ]; then
    BEACON_SCRIPT="$HOME/workspace/sonic/xrt_wifi_beacon.py"
fi
if [ -f "$BEACON_SCRIPT" ] && [[ "$WIFI_IFACE" == *lo* ]]; then
    if ! pgrep -f '[x]rt_wifi_beacon\.py' >/dev/null 2>&1; then
        nohup python3 -Bu "$BEACON_SCRIPT" --iface "$WIFI_IFACE" >"$LOG_DIR/xrt_wifi_beacon.log" 2>&1 &
    fi
    if [ -n "$WIFI_IP" ]; then
        echo "[Stack] ✅ Wi-Fi 自动发现广播已开启 ($WIFI_IFACE: $WIFI_IP -> UDP :29888，头显打开 XRoboToolkit 将自动弹出连接确认窗)"
    fi
fi

# 3. 真机模式下检查 Orin :8765 状态并提示头显下拉分辨率
if [ "$MODE" = "real" ]; then
    if [ -z "$WIFI_IP" ]; then
        echo "[WARN] $WIFI_IFACE 无可用 IPv4，请检查 Wi-Fi 或设置 G1_WIFI_IFACE。"
    fi
    HEALTH_JSON=$(curl --noproxy '*' -sS -m 2 "http://${REAL_HOST}:${REAL_PORT}/health" 2>/dev/null || true)
    if [ -n "$HEALTH_JSON" ]; then
        echo "[Stack] ✅ G1 Orin 机载服务在线 ($REAL_HOST:$REAL_PORT)"
        CAM_INFO=$(python -c "import json,sys; d=json.loads(sys.argv[1]).get('cameras',{}); print(f\"head={d.get('head_stream_tag','off')} | L={d.get('left_wrist_tag','off') or ('ready' if d.get('left_wrist_ready') else 'off')} | R={d.get('right_wrist_tag','off') or ('ready' if d.get('right_wrist_ready') else 'off')}\")" "$HEALTH_JSON" 2>/dev/null || echo "")
        CAM_TAG=$(python -c "import json,sys; d=json.loads(sys.argv[1]); print(d.get('cameras',{}).get('head_stream_tag',''))" "$HEALTH_JSON" 2>/dev/null || echo "")
        echo "[Stack]    三摄状态: ${CAM_INFO:-disabled}"
        echo "[Stack] 👉 推荐：头显下拉选【PICO4U】(双眼融合：上74%无遮挡 16:9 头部 + 下26%左/右双腕，零重影！注：菜单小窗是原始双目流预览，看主视野即为1头+2腕) -> Listen -> 输入【${WIFI_IP:-本机 Wi-Fi IPv4}】"
    else
        echo "[WARN] 暂未连上 Orin http://${REAL_HOST}:${REAL_PORT}/health（请先执行 ./G1_deploy/deploy_and_start_orin.sh，脚本会自动等待重连）"
    fi
fi

PIDS=()
CLEANED_UP=0

cleanup() {
    if [ "$CLEANED_UP" -eq 1 ]; then
        return
    fi
    CLEANED_UP=1
    echo ""
    echo "[Stack] 正在安全停止全部外设服务（强脑手优先归位自然全张开）..."
    # 1) 优先向强脑手桥接发 SIGINT，让它执行 finally 里的 [0,0,0,0,0,0] 全张开归位
    pkill -INT -f '[p]ico_revo2_hand_bridge\.py' 2>/dev/null || true
    sleep 0.7
    # 2) 平滑停止 PICO 全身服务与 FPV 图传（绝不碰 g1_deploy_onnx_ref 与 RoboticsServiceProcess）
    pkill -INT -f '[p]ico_manager_thread_server\.py' 2>/dev/null || true
    pkill -INT -f '[p]ico_g1_fpv_streamer\.py' 2>/dev/null || true
    sleep 0.6
    # 3) 清理残留及日志管道子进程
    pkill -9 -f '[p]ico_revo2_hand_bridge\.py' 2>/dev/null || true
    pkill -9 -f '[p]ico_manager_thread_server\.py' 2>/dev/null || true
    pkill -9 -f '[p]ico_g1_fpv_streamer\.py' 2>/dev/null || true
    for p in "${PIDS[@]}"; do
        kill "$p" 2>/dev/null || true
    done
    echo "[Stack] ✅ 外设全家桶已全部干净退出。"
}
trap cleanup INT TERM EXIT

# 辅助函数：把进程输出写入独立日志并带彩色前缀实时打印到主终端
launch_tagged() {
    local tag="$1"
    local color="$2"
    local logfile="$3"
    shift 3
    : > "$logfile"
    (
        "$@" 2>&1 | tee -a "$logfile" | while IFS= read -r line; do
            printf "%b[%s]%b %s\n" "$color" "$tag" "$C_RST" "$line"
        done
    ) &
    PIDS+=($!)
}

# 4. 启动 [FPV ] 第一视角推流（如有开启）
if [ "$ENABLE_FPV" -eq 1 ]; then
    FPV_CMD=(
        python -u g1_edu_u8/scripts/pico_g1_fpv_streamer.py
        --source "$FPV_SOURCE"
        --stereo "$FPV_STEREO"
        --layout "$FPV_LAYOUT"
        --bitrate "$FPV_BITRATE"
        --wrist-scale "$WRIST_SCALE"
        --rotate-left "$ROTATE_LEFT"
        --rotate-right "$ROTATE_RIGHT"
        --orin-host "$REAL_HOST"
        --orin-port "$REAL_PORT"
        --iface "$NET_IFACE"
    )
    if [ "$CROSSHAIR" -eq 1 ]; then
        FPV_CMD+=(--crosshair)
    fi
    echo "[Stack] 启动 [FPV ] 三摄第一视角推流 (layout=$FPV_LAYOUT)..."
    launch_tagged "FPV " "$C_FPV" "$LOG_DIR/fpv.log" "${FPV_CMD[@]}"
    sleep 0.4
fi

# 5. 启动 [PICO] 全身动捕服务（唯一 xrt.init() 客户端，自动向 UDP :5561 转发手柄扳机/握把）
echo "[Stack] 启动 [PICO] 全身动捕与手柄中继 (pico_manager_thread_server.py, pose_transition=${POSE_TRANSITION_SEC}s)..."
launch_tagged "PICO" "$C_PICO" "$LOG_DIR/pico.log" \
    python -u gear_sonic/scripts/pico_manager_thread_server.py --manager --waist_tracking --pose_transition_sec "$POSE_TRANSITION_SEC"
sleep 0.5

# 6. 启动 [HAND] Revo2 强脑五指灵巧手桥接
HAND_CMD=(
    python -u g1_edu_u8/scripts/pico_revo2_hand_bridge.py
    --mode "$MODE"
    --control-mode "$HAND_CONTROL_MODE"
    --grip-primitive "$GRIP_PRIMITIVE"
    --trigger-primitive "$TRIGGER_PRIMITIVE"
    --force-scale "$FORCE_SCALE"
    --control-port "$HAND_CONTROL_PORT"
    --real-host "$REAL_HOST"
    --real-port "$REAL_PORT"
    --idle-pose "$HAND_IDLE_POSE"
    --pinch-style "$HAND_PINCH_STYLE"
    --status-interval 2.0
)
if [ "$NO_FORCE_HOLD" -eq 1 ]; then
    HAND_CMD+=(--no-force-hold)
fi
if [ "$AUTO_CALIBRATE_TOUCH" -eq 1 ]; then
    HAND_CMD+=(--auto-calibrate-touch)
fi
if [ "$TACTILE_GUARD" -eq 1 ]; then
    HAND_CMD+=(--tactile-guard)
fi
echo "[Stack] 启动 [HAND] Revo2 强脑手桥接 (mode=$MODE, control=$HAND_CONTROL_MODE, Grip=$GRIP_PRIMITIVE, Trigger=$TRIGGER_PRIMITIVE)..."
launch_tagged "HAND" "$C_HAND" "$LOG_DIR/hand.log" "${HAND_CMD[@]}"
sleep 0.4

echo "------------------------------------------------------------------------"
echo "[Stack] ✅ 外设全家桶已全部启动！现在可先在头显确认画面 + 试动双强脑手。"
if [ "$MODE" = "real" ] && [ "$HAND_CONTROL_PORT" -gt 0 ]; then
    echo "[Stack] 💡 灵巧手 P1~P6 热切换接口: http://127.0.0.1:${HAND_CONTROL_PORT} (无需重启运控!)"
    echo "           例: curl --noproxy '*' -X POST http://127.0.0.1:${HAND_CONTROL_PORT}/config -d '{\"trigger\":\"p6\"}'"
fi
echo "[Stack] 👉 确认无误后，另开终端运行运控脚本："
echo "           ./g1_edu_u8/scripts/start_pc_sonic_control.sh $( [ "$MODE" = "sim" ] && echo "--mode sim" )"
echo "------------------------------------------------------------------------"

# 持续守候子进程，直到用户按 Ctrl+C
wait

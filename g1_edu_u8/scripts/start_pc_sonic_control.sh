#!/usr/bin/env bash
# ==============================================================================
# 本机一键启动脚本 2 — SONIC 全身运控独立前台终端 (g1_deploy_onnx_ref)
# 独立独占前台 TTY，确保紧急情况下按键 'o' (软阻尼退出) 零延迟即时生效！
#
# 用法:
#   ./g1_edu_u8/scripts/start_pc_sonic_control.sh            # 真机默认 (enp46s0，强制开启 CRC)
#   ./g1_edu_u8/scripts/start_pc_sonic_control.sh --mode sim # 仿真模式 (lo，自动关闭 CRC)
#   ./g1_edu_u8/scripts/start_pc_sonic_control.sh --yes      # 跳过启动前按回车确认
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
DEPLOY_DIR="$REPO_ROOT/gear_sonic_deploy"

MODE="real"
IFACE="${G1_NET_IFACE:-}"
AUTO_YES=0

while [ $# -gt 0 ]; do
    case "$1" in
        --mode) MODE="$2"; shift 2 ;;
        sim) MODE="sim"; shift ;;
        real) MODE="real"; shift ;;
        --iface) IFACE="$2"; shift 2 ;;
        -y|--yes) AUTO_YES=1; shift ;;
        -h|--help)
            sed -n '2,12p' "$0"
            exit 0
            ;;
        *)
            echo "[ERROR] 未知参数: $1 (使用 --help 查看用法)" >&2
            exit 1
            ;;
    esac
done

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
if [ -z "$IFACE" ]; then
    AUTO_IFACE=$(ip -4 -o addr show 2>/dev/null | awk '$4 ~ /^192\.168\.123\./ {print $2; exit}' || true)
    IFACE="${AUTO_IFACE:-${G1_NET_IFACE:-enp46s0}}"
fi

echo "========================================================================"
echo "  SONIC 全身运控独立启动器 (mode=$MODE)"
echo "========================================================================"

# 1. 前置检查 GPU 与驱动（防止 CUDA 804）
if ! nvidia-smi --query-gpu=name,driver_version,memory.used,memory.total --format=csv,noheader >/tmp/sonic_gpu_check.txt 2>&1; then
    echo "[ERROR] nvidia-smi 异常，请先检查显卡驱动:" >&2
    cat /tmp/sonic_gpu_check.txt >&2
    exit 1
fi
echo "[Check] ✅ GPU 就绪: $(cat /tmp/sonic_gpu_check.txt)"

# 2. 检查 C++ 可执行文件与 FP16 TRT 缓存
if [ ! -x "$DEPLOY_DIR/target/release/g1_deploy_onnx_ref" ]; then
    echo "[ERROR] 未找到可执行文件: $DEPLOY_DIR/target/release/g1_deploy_onnx_ref" >&2
    exit 1
fi
for trt in \
    "$DEPLOY_DIR/policy/release/policy_model_decoder.trt" \
    "$DEPLOY_DIR/policy/release/encoder_model_encoder.trt" \
    "$DEPLOY_DIR/planner/target_vel/V2/planner_fp16_planner_sonic.trt"; do
    if [ ! -f "$trt" ]; then
        echo "[WARN] 缺少预编译 TRT 缓存: $trt (首次运行将自动编译)"
    fi
done

# 3. 检查是否已有残留的 g1_deploy_onnx_ref
if pgrep -x g1_deploy_onnx_ref >/dev/null 2>&1; then
    echo "[ERROR] 检测到已有 g1_deploy_onnx_ref 正在运行！请先在该终端按 'o' 安全切阻尼退出后再重启。" >&2
    exit 1
fi

# 4. 检查 pico_manager (:5556) 是否已运行
if ss -tln 2>/dev/null | grep -q ':5556 '; then
    echo "[Check] ✅ pico_manager_thread_server.py (:5556) 已在线"
else
    echo "[WARN] 未检测到 pico_manager (:5556) 监听！建议先在另一个终端运行:"
    echo "       ./g1_edu_u8/scripts/start_pc_teleop_stack.sh $( [ "$MODE" = "sim" ] && echo "--mode sim" )"
fi

cd "$DEPLOY_DIR"

if [ "$MODE" = "sim" ]; then
    echo "[Check] 仿真模式：接口 lo，禁用 CRC 校验，FP16 Planner (--planner-precision 16)"
    echo "------------------------------------------------------------------------"
    exec ./target/release/g1_deploy_onnx_ref lo \
        policy/release/model_decoder.onnx \
        reference/example/ \
        --obs-config policy/release/observation_config.yaml \
        --encoder-file policy/release/model_encoder.onnx \
        --planner-file planner/target_vel/V2/planner_sonic.onnx \
        --planner-precision 16 \
        --input-type zmq_manager \
        --disable-crc-check
else
    # 真机模式严格校验直连网口与 G1 PC1
    if ! ping -c 1 -W 1 192.168.123.161 >/dev/null 2>&1; then
        echo "[ERROR] 无法 ping 通 G1 PC1 (192.168.123.161)，请检查有线直连网卡 $IFACE！" >&2
        exit 1
    fi
    echo "[Check] ✅ G1 本体直连正常 ($IFACE -> 192.168.123.161)"
    echo ""
    echo "====================== ⚠️  真机起机安全确认  ======================"
    echo "  1. 吊绳已挂好兜底，周围清空 >= 2 m，安全员已就位；"
    echo "  2. 宇树物理遥控器在手边（异常随时按 L2 + B 硬件强制阻尼）；"
    echo "  3. 程序启动瞬间会 ReleaseMode 释放宇树自带运控；"
    echo "  4. 全程停机/急停请在本终端按字母【o】软阻尼退出，严禁按 Ctrl+C！"
    echo "  5. 操控速记：A+B+X+Y 启动站稳 -> A+X 切 POSE -> 左手 Menu 暂停。"
    echo "==================================================================="
    if [ "$AUTO_YES" -eq 0 ]; then
        read -r -p "确认上述安全项无误后，按 [Enter] 启动真机 SONIC（Ctrl+C 取消）: "
    fi
    exec ./target/release/g1_deploy_onnx_ref "$IFACE" \
        policy/release/model_decoder.onnx \
        reference/example/ \
        --obs-config policy/release/observation_config.yaml \
        --encoder-file policy/release/model_encoder.onnx \
        --planner-file planner/target_vel/V2/planner_sonic.onnx \
        --planner-precision 16 \
        --input-type zmq_manager
fi

#!/usr/bin/env bash
# ==============================================================================
# 本机一键启动：G1 EDU U8 + Revo2 真机双 Expert VLA 闭环推理控制台 (:8090)
# （替代遥操时的 start_pc_teleop_stack.sh，与 start_pc_sonic_control.sh 配合使用）
#
# 用法:
#   ./g1_edu_u8/scripts/start_vla_real_inference.sh
#   ./g1_edu_u8/scripts/start_vla_real_inference.sh --vla-host 172.17.27.172 --vla-port 8012
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

HOST="${VLA_INFER_HOST:-127.0.0.1}"
PORT="${VLA_INFER_PORT:-8090}"
OPEN_BROWSER=1
EXTRA_ARGS=()

while [ $# -gt 0 ]; do
    case "$1" in
        --host) HOST="$2"; shift 2 ;;
        --port) PORT="$2"; shift 2 ;;
        --no-browser) OPEN_BROWSER=0; shift ;;
        *) EXTRA_ARGS+=("$1"); shift ;;
    esac
done

# 防止与 PICO 遥操进程抢占 ZMQ :5556 端口
if pgrep -f '[p]ico_manager_thread_server\.py' >/dev/null 2>&1; then
    echo "[ERROR] 检测到 pico_manager_thread_server.py 正在运行并占用 :5556！" >&2
    echo "        跑 VLA 自动推理前请先关闭 start_pc_teleop_stack.sh（避免 PICO 与 VLA 双重发指令）。" >&2
    exit 1
fi

PYTHON_BIN=""
for cand in \
    "${VLA_INFER_PYTHON:-}" \
    "$REPO_ROOT/.venv_sim/bin/python" \
    "$REPO_ROOT/.venv_teleop/bin/python"; do
    if [ -n "$cand" ] && [ -x "$cand" ]; then
        if "$cand" -c "import cv2, zmq, msgpack, PIL, scipy, paramiko" >/dev/null 2>&1; then
            PYTHON_BIN="$cand"
            break
        fi
    fi
done

if [ -z "$PYTHON_BIN" ]; then
    echo "[ERROR] 未找到具备 cv2/zmq/msgpack/PIL/scipy/paramiko 的虚拟环境！" >&2
    exit 1
fi

URL="http://${HOST}:${PORT}"
if [ "$OPEN_BROWSER" -eq 1 ] && command -v xdg-open >/dev/null 2>&1; then
    (sleep 1.2 && xdg-open "$URL" >/dev/null 2>&1 || true) &
fi

cd "$REPO_ROOT"
exec "$PYTHON_BIN" -u g1_edu_u8/vla_inference/web_inference_console.py \
    --host "$HOST" \
    --port "$PORT" \
    "${EXTRA_ARGS[@]}"

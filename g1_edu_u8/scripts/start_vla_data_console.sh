#!/usr/bin/env bash
# ==============================================================================
# 本机一键启动：G1 EDU U8 + Revo2 真机遥操 VLA 数据采集控制台
# 纯旁路只读采集（ZMQ SUB :5557 + Orin :8765 三摄/强脑手），绝不干扰运控！
#
# 用法:
#   ./g1_edu_u8/scripts/start_vla_data_console.sh
#   ./g1_edu_u8/scripts/start_vla_data_console.sh --repo-id g1_brainco_data/g1_brainco_real_shelf46
#   ./g1_edu_u8/scripts/start_vla_data_console.sh --no-browser --port 8088
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

HOST="${VLA_CONSOLE_HOST:-127.0.0.1}"
PORT="${VLA_CONSOLE_PORT:-8088}"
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

# 优先使用指定 Python / .venv_sim / .venv_teleop / conda sonic / 当前激活环境
PYTHON_BIN=""
ACTIVE_PY="$(command -v python || true)"
CONDA_ENV_NAME="${SONIC_CONDA_ENV:-sonic}"
for cand in \
    "${VLA_CONSOLE_PYTHON:-}" \
    "$REPO_ROOT/.venv_sim/bin/python" \
    "$REPO_ROOT/.venv_teleop/bin/python" \
    "$HOME/miniconda3/envs/$CONDA_ENV_NAME/bin/python" \
    "$HOME/anaconda3/envs/$CONDA_ENV_NAME/bin/python" \
    "$ACTIVE_PY"; do
    if [ -n "$cand" ] && [ -x "$cand" ]; then
        if "$cand" -c "import cv2, zmq, msgpack, msgpack_numpy, scipy, PIL, pyarrow, paramiko" >/dev/null 2>&1; then
            PYTHON_BIN="$cand"
            break
        fi
    fi
done

if [ -z "$PYTHON_BIN" ]; then
    echo "[ERROR] 未找到具备 cv2/zmq/msgpack/msgpack_numpy/scipy/PIL/pyarrow/paramiko 的 Python 环境！" >&2
    echo "        请按 g1_edu_u8/vla_data_collector/README.md 安装依赖（注意 pyarrow<20 兼容 numpy 1.26）：" >&2
    echo "        uv pip install --python .venv_sim/bin/python -i https://pypi.tuna.tsinghua.edu.cn/simple \"pyarrow<20\" pillow paramiko" >&2
    exit 1
fi

echo "[VLA Console] 使用 Python: $PYTHON_BIN"
URL="http://${HOST}:${PORT}"

if [ "$OPEN_BROWSER" -eq 1 ] && command -v xdg-open >/dev/null 2>&1; then
    (sleep 1.2 && xdg-open "$URL" >/dev/null 2>&1 || true) &
fi

cd "$REPO_ROOT"
# 低 CPU/IO 优先级 + 单线程 BLAS，严格让路给 SONIC 50Hz / pico_manager / FPV 推流
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
PRIO_PREFIX=(nice -n 12)
if command -v ionice >/dev/null 2>&1; then
    PRIO_PREFIX=(ionice -c 2 -n 7 nice -n 12)
fi
exec "${PRIO_PREFIX[@]}" "$PYTHON_BIN" -u g1_edu_u8/vla_data_collector/web_console.py \
    --host "$HOST" \
    --port "$PORT" \
    "${EXTRA_ARGS[@]}"

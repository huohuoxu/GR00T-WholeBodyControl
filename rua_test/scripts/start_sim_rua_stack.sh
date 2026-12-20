#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
python_bin=${PYTHON:-/home/xuk/miniconda3/envs/sonic/bin/python}
scene=edu_u8_rua_bench
web=1
usage() {
    echo "Usage: $0 [--with-web-console | --no-web-console] [--wbc-version edu_u8_rua_bench|edu_u8_rua_sim]"
}
while (($#)); do
    case "$1" in
        --with-web-console) web=1 ;;
        --no-web-console) web=0 ;;
        --wbc-version)
            case "${2:-}" in
                edu_u8_rua_bench|edu_u8_rua_sim) scene=$2; shift ;;
                *) usage >&2; exit 2 ;;
            esac ;;
        -h|--help) usage; exit 0 ;;
        *) usage >&2; exit 2 ;;
    esac
    shift
done

echo "Run g1_deploy_onnx_ref --input-type zmq_manager in its OWN foreground terminal."
echo "Keep that terminal focused for the 'o' damping E-stop. See rua_test/README.md for full arguments."
echo "Ctrl+C here stops the Python stack only."
pids=()
cleanup() {
    trap - EXIT
    trap '' INT TERM
    for pid in "${pids[@]}"; do
        # Each setsid group includes its camera or perception subprocesses.
        kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
    done
    wait || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

MUJOCO_GL="${MUJOCO_GL:-egl}" setsid "$python_bin" gear_sonic/scripts/run_sim_loop.py \
    --wbc-version "$scene" --enable-offscreen --enable-image-publish &
pids+=("$!")
setsid "$python_bin" rua_test/rua_daemon.py --mode sim --no-hud &
pids+=("$!")
if ((web)); then
    setsid "$python_bin" -m rua_test.web_console.server &
    pids+=("$!")
fi
wait -n

#!/usr/bin/env bash
# Ensure camera evaluation and the combined results also complete on CPU-only hosts.
set -euo pipefail
cd "$(dirname "$0")/../../.."
s=experiments/mujoco_push_t/paired15
out=runs/mujoco-pusht/four-teachers-15s
exec 6>"$out/finish.lock"
flock -n 6 || exit 0
check_camera() {
    for algorithm in bc ppo; do
        while [[ ! -f "$out/$algorithm-camera/complete" ]]; do
            if [[ -e "$out/$algorithm-camera/stopped" ]]; then return 0; fi
            sleep 30
        done
        while [[ ! -s "$out/$algorithm-camera/evaluation.json" ]]; do
            ICL_FALLBACK=1 bash "$s/cpu.sh" policies eval camera --algo "$algorithm" || return 1
            sleep 5
        done
    done
}
check_camera >>"$out/eval-fallback.log" 2>&1 & pid=$!
MUJOCO_GL=glfw OPENBLAS_NUM_THREADS=1 PYTHONPATH=experiments/mujoco_push_t:experiments/mujoco_push_t/paired15 \
    nice -n 15 .local/mujoco-oc/venv/bin/python "$s/results.py"
wait "$pid"

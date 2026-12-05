#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
source experiments/reserve_idle_gpu.sh
src=experiments/mujoco_push_t
export PYTHONPATH="experiments:$src:$src/shared_xy:$src/teacher_icl:$src/direct15"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES='' MUJOCO_GL=glfw
base=runs/mujoco-pusht/direct15/teacher-icl
teacher=direct-script
data="$base/data/$teacher"
student="$base/student/$teacher"
model="$student/context-motor-chunks"
mkdir -p "$data" "$model"
mode=${1:?Pass collect or train}
case "$mode" in collect|train) ;; *) exit 2 ;; esac
exec 8>"$student/$mode.lock"
flock -n 8 || exit 0
exec >>"$student/$mode.log" 2>&1
echo "$(date -Is) starting $mode"
physics() { nice -n 19 .local/mujoco-oc/venv/bin/python -u "$src/direct15/$1.py" "${@:2}" --source "$teacher"; }
chunks() { nice -n 19 .venv/bin/python -u "$src/direct15/icl_chunk_train.py" "$@" --source "$teacher"; }
confirm() { nice -n 19 .venv/bin/python -u "$src/direct15/icl_confirmation.py" "$@" --source "$teacher"; }
if [[ $mode == collect ]]; then
    physics icl_data
    physics icl_extra_rollouts --rounds 4
    confirm collect
    exit 0
fi

cores=$(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc)
turn() (
    exec 9>.local/teacher-training.lock
    if flock -w 3 9 && reserve_idle_gpu; then
        export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$ICL_GPU_UUID"
        chunks train --chunk 200 --device cuda
        exit
    fi
    exec 9>&-
    if awk -v n="$cores" '$1 < .625*n {exit 0} {exit 1}' /proc/loadavg; then
        exec 9>.local/teacher-numerical-cpu.lock
        if flock -n 9; then chunks train --chunk 40 --device cpu; fi
    fi
)
wait_for_data() {
    while [[ ! -f "$1" ]]; do
        if flock -n "$student/collect.lock" true; then
            echo "Collector stopped before writing $1"
            exit 1
        fi
        sleep 8
    done
}
chunks register
wait_for_data "$data/train/complete.json"
for step in 600 1500 3200 6000 10000; do
    case "$step" in
        3200) wait_for_data "$data/extra-train/round-0/complete.json" ;;
        6000) wait_for_data "$data/extra-train/round-1/complete.json" ;;
        10000) wait_for_data "$data/extra-train/round-3/complete.json" ;;
    esac
    while [[ ! -f "$model/step-$step.pt" ]]; do
        turn
        sleep 4
    done
    wait_for_data "$data/validation/complete.json"
    if [[ ! -f "$model/development-one-$step.json" ]]; then chunks dev --step "$step"; fi
done
wait_for_data "$data/complete.json"
if [[ ! -f "$model/test-q4-one.json" || ! -f "$model/test-in-one.json" ]]; then chunks test; fi
wait_for_data "$student/confirmation/data-complete.json"
confirm evaluate
echo "$(date -Is) finished training and closed-loop evaluation"

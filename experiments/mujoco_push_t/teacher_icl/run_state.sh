#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
source experiments/reserve_idle_gpu.sh
source_name=${1:-state-ppo}
case "$source_name" in state-ppo|state-bc) ;; *) exit 2 ;; esac
root=runs/mujoco-pusht/teacher-icl
output="$root/student/$source_name/full"
available_cores=$(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc)
mkdir -p "$output"
exec 8>"$output/runner.lock"
flock -n 8 || exit 0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=1
export MUJOCO_GL=glfw PYTHONPATH=experiments:experiments/mujoco_push_t:experiments/mujoco_push_t/shared_xy:experiments/mujoco_push_t/repair26
entry=experiments/mujoco_push_t/teacher_icl/state_student.py
until [[ -f "$root/data/$source_name/complete" ]]; do sleep 5; done
while [[ ! -f "$output/trained.json" ]]; do
(
    has_gpu_slot=true
    exec 9>.local/teacher-training.lock
    if ! flock -n 9; then
        exec 9>&-
        exec 9>.local/teacher-vision.lock
        # The render jobs queue for this slot. Join that queue for one bounded
        # turn so a steady stream of renders cannot starve a training chunk.
        flock -w 45 9 || has_gpu_slot=false
    fi
    if [[ $has_gpu_slot == true ]] && reserve_idle_gpu; then
        export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$ICL_GPU_UUID"
        echo "Training on the reserved GPU for up to 250 updates"
        nice -n 15 .venv/bin/python -u "$entry" train "$source_name" full --device cuda --chunk 250
    else
        exec 9>&-
        if awk -v cores="$available_cores" '$1 < .625*cores { exit 0 } { exit 1 }' /proc/loadavg; then
            exec 7>.local/teacher-numerical-cpu.lock
            flock -n 7 || exit 0
            export CUDA_VISIBLE_DEVICES=''
            echo "Training on one low-priority CPU thread for up to 20 updates"
            nice -n 19 .venv/bin/python -u "$entry" train "$source_name" full --device cpu --chunk 20
        fi
    fi
)
sleep 3
done
export CUDA_VISIBLE_DEVICES=''
nice -n 15 .venv/bin/python -u "$entry" select "$source_name" full
exec nice -n 15 .venv/bin/python -u "$entry" test "$source_name" full

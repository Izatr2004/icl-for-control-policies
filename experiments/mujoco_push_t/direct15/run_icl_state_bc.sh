#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
source experiments/reserve_idle_gpu.sh
src=experiments/mujoco_push_t
out=runs/mujoco-pusht/direct15/teacher-icl
export PYTHONPATH="experiments:$src:$src/shared_xy:$src/teacher_icl:$src/direct15"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES='' MUJOCO_GL=glfw
mkdir -p "$out"
exec 8>"$out/state-bc-runner.lock"
flock -n 8 || exit 0
nice -n 19 .venv/bin/python -u "$src/direct15/icl_student.py" register
nice -n 19 .local/mujoco-oc/venv/bin/python -u "$src/direct15/icl_data.py"
cores=$(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc)
optimizer_turn() (
    exec 9>.local/teacher-training.lock
    if flock -w 5 9 && reserve_idle_gpu; then
        export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$ICL_GPU_UUID"
        echo "$(date -Is) reserving shared $ICL_GPU_UUID for up to 50 pilot updates"
        exec nice -n 19 .venv/bin/python -u "$src/direct15/icl_student.py" train --chunk 50 --device cuda
    fi
    exec 9>&-
    if ! awk -v n="$cores" '$1 < .625*n {exit 0} {exit 1}' /proc/loadavg; then return 0; fi
    exec 9>.local/teacher-numerical-cpu.lock
    flock -n 9 || return 0
    exec nice -n 19 .venv/bin/python -u "$src/direct15/icl_student.py" train --chunk 50 --device cpu
)
while [[ ! -f "$out/student/direct-state-bc-1024/pilot/trained.json" ]]; do
    optimizer_turn
    sleep 10
done
exec nice -n 19 .venv/bin/python -u "$src/direct15/icl_student.py" evaluate

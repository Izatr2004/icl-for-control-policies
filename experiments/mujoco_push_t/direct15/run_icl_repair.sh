#!/usr/bin/env bash
{
set -euo pipefail
cd "$(dirname "$0")/../../.."
source experiments/reserve_idle_gpu.sh
src=experiments/mujoco_push_t
export PYTHONPATH="experiments:$src:$src/shared_xy:$src/teacher_icl:$src/direct15"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES='' MUJOCO_GL=glfw
study=${1:-transition}
case "$study" in
    transition) module=icl_transition; run=transition-balanced; stages=(400 1000 2000); block=120 ;;
    chunks) module=icl_chunk_train; run=context-motor-chunks; stages=(600 1500 3200 6000 10000); block=200 ;;
    recovery) module=icl_corrective_train; run=context-motor-corrections; stages=(400 1200 2400); block=200 ;;
    motor) module=icl_motor_refit; run=context-motor-refit; stages=(500 1500 3200); block=250 ;;
    contact) module=icl_contact_readout; run=context-contact-readout; stages=(1); block=1 ;;
    *) exit 2 ;;
esac
dir="runs/mujoco-pusht/direct15/teacher-icl/student/direct-state-bc-1024/$run"
mkdir -p "$dir"
exec 8>"$dir/worker.lock"
flock 8
py=.venv/bin/python
run_py() { nice -n 19 "$py" -u "$src/direct15/$module.py" "$@"; }
cores=$(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc)
turn() (
    exec 9>.local/teacher-training.lock
    if flock -w 3 9 && reserve_idle_gpu; then
        export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$ICL_GPU_UUID"
        run_py train --chunk "$block" --device cuda
        exit
    fi
    exec 9>&-
    if awk -v n="$cores" '$1 < .625*n {exit 0} {exit 1}' /proc/loadavg; then
        exec 9>.local/teacher-numerical-cpu.lock
        if flock -n 9; then run_py train --chunk 40 --device cpu; fi
    fi
)
run_py register
if [[ $study == recovery ]]; then
    while [[ ! -f "${dir%/*}/context-motor-chunks/development-one-10000.json" ||
          ! -f "runs/mujoco-pusht/direct15/teacher-icl/data/direct-state-bc-1024/corrective-train/complete.json" ]]; do
        sleep 30
    done
fi
for step in "${stages[@]}"; do
    while [[ ! -f "$dir/step-$step.pt" ]]; do
        turn
        sleep 4
    done
    if [[ ! -f "$dir/development-$step.json" ]]; then run_py dev --step "$step"; fi
done
if [[ ! -f "$dir/test-in.json" || ! -f "$dir/test-q4.json" ||
      ( $study == chunks && ( ! -f "$dir/test-in-one.json" || ! -f "$dir/test-q4-one.json" ) ) ]]; then
    run_py test
fi
if [[ $study == motor && ( ! -f "$dir/confirmation/fresh-in.json" || ! -f "$dir/confirmation/fresh-q4.json" ) ]]; then
    run_py confirm
fi
exit 0
}

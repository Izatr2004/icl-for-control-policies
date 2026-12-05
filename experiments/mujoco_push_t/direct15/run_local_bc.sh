#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
src=experiments/mujoco_push_t
export PYTHONPATH="$src:$src/shared_xy:$src/repair26:$src/teacher_icl"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl CUDA_VISIBLE_DEVICES=''
py=.local/mujoco-oc/venv/bin/python
out=runs/mujoco-pusht/direct15/direct-teachers-v2/bc-state-local
mkdir -p "$out"
exec 8>"$out/runner.lock"
flock -n 8 || exit 0
for args in "64 3000" "256 7000"; do
    read -r n steps <<<"$args"
    until nice -n 19 "$py" -u "$src/direct15/motor_bc.py" ready state --per-q "$n" --val-per-q 4; do sleep 15; done
    nice -n 19 "$py" -u "$src/direct15/local_motor_bc.py" train "$n" "$steps"
    for cut in "$steps" "$((steps/2))"; do
        nice -n 19 "$py" -u "$src/direct15/local_motor_bc.py" dev "$n" "$cut"
    done
    nice -n 19 "$py" "$src/direct15/motor_bc.py" select state
    if [[ -f "$out/../bc-state/selection.json" ]]; then
        nice -n 19 "$py" "$src/direct15/motor_bc.py" test state
        exit 0
    fi
done
touch "$out/complete"

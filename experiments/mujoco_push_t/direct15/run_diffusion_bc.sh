#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
src=experiments/mujoco_push_t
export PYTHONPATH="$src:$src/shared_xy:$src/repair26:$src/teacher_icl"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES='' MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
py=.local/mujoco-oc/venv/bin/python
mode=${1:?state or camera}; base=runs/mujoco-pusht/direct15/direct-teachers-v2
family=${2:-diffusion}
case "$family" in
    diffusion) module=motor_diffusion.py ;;
    rest) module=rest_motor_bc.py ;;
    *) exit 2 ;;
esac
role=${3:-study}
dir="$base/bc-$mode-$family"
mkdir -p "$dir"
exec 8>"$dir/$role.lock"
flock -n 8 || exit 0
cohorts=("64 6000" "256 15000")
[[ $mode == state ]] || cohorts=("4 1200" "16 3000" "64 6000" "256 15000")
if [[ $family == rest ]]; then
    cohorts=("64 3500" "256 9000" "512 14000" "1024 26000")
    [[ $mode == state ]] || cohorts=("4 1000" "16 2500" "64 5000" "256 9000")
fi
for entry in "${cohorts[@]}"; do
    read -r n steps <<<"$entry"
    [[ ! -f "$base/bc-$mode/selection.json" ]] || exit 0
    until nice -n 19 "$py" "$src/direct15/motor_bc.py" ready "$mode" --per-q "$n" --val-per-q 4; do sleep 15; done
    nice -n 19 "$py" -u "$src/direct15/$module" train "$mode" "$n" "$steps"
    [[ $role != fit ]] || continue
    for cut in "$steps" "$((steps/2))"; do
        if [[ $mode == state ]]; then
            nice -n 19 "$py" -u "$src/direct15/$module" dev "$mode" "$n" "$cut"
        else
            report="$dir/q$n/development-$cut.json"
            until [[ -f "$report" ]] && "$py" -c 'import json,sys;raise SystemExit(int(len(json.load(open(sys.argv[1]))["rows"])!=12))' "$report"; do
                bash "$src/direct15/render_direct_bc.sh" "$module" dev "$mode" "$n" "$cut" --block 2
                sleep 1
            done
        fi
    done
    nice -n 19 "$py" "$src/direct15/motor_bc.py" select "$mode"
    if [[ -f "$base/bc-$mode/selection.json" ]]; then
        while [[ $mode == camera ]]; do
            bash "$src/direct15/render_direct_bc.sh" motor_bc.py test "$mode" --block 2
            "$py" -c 'import json,sys;raise SystemExit(int(len(json.load(open(sys.argv[1]))["rows"])!=40))' "$base/bc-$mode/qualification.json" && break
        done
        if [[ $mode == state ]]; then
            nice -n 19 "$py" "$src/direct15/motor_bc.py" test "$mode"
        fi
        exit 0
    fi
done
touch "$dir/complete"

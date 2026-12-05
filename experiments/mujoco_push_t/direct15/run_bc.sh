#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
src=experiments/mujoco_push_t
py=.local/mujoco-oc/venv/bin/python
export PYTHONPATH="$src:$src/shared_xy:$src/repair26:$src/teacher_icl"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl CUDA_VISIBLE_DEVICES=''
mode=${1:?state or camera}
role=${2:?fit or evaluate}
dir="runs/mujoco-pusht/direct15/direct-teachers-v2/bc-$mode"
mkdir -p "$dir"
exec 8>"$dir/$role.lock"
flock -n 8 || exit 0
run() { nice -n 19 "$py" -u "$src/direct15/motor_bc.py" "$@"; }
score() {
    if [[ $mode == camera ]]; then
        bash "$src/direct15/render_direct_bc.sh" motor_bc.py "$@" --block 2
    else
        run "$@" --block 4
    fi
}
complete_rows() {
    [[ -f $1 ]] && "$py" -c 'import json,sys; raise SystemExit(int(len(json.load(open(sys.argv[1]))["rows"])!=int(sys.argv[2])))' "$1" "$2"
}
if [[ $role == fit ]]; then
    for entry in "2 1 500" "16 4 2000" "64 4 4000" "256 4 8000"; do
        read -r n v steps <<<"$entry"
        [[ ! -f "$dir/selection.json" ]] || exit 0
        until run ready "$mode" --per-q "$n" --val-per-q "$v"; do sleep 15; done
        run train "$mode" --per-q "$n" --val-per-q "$v" --updates "$steps"
    done
elif [[ $role == evaluate ]]; then
    while [[ ! -f "$dir/selection.json" ]]; do
        remaining=0
        # Score the largest trained cohort first, with one fair render turn per checkpoint.
        for entry in "256 8000" "64 4000" "16 2000" "2 500"; do
            read -r n steps <<<"$entry"
            for cut in "$steps" "$((steps/2))"; do
                report="$dir/q$n/development-$cut.json"
                complete_rows "$report" 12 && continue
                remaining=1
                [[ -f "$dir/q$n/step-$cut.pt" ]] || continue
                score dev "$mode" --per-q "$n" --step "$cut"
            done
        done
        run select "$mode"
        if [[ $remaining == 0 && ! -f "$dir/selection.json" ]]; then
            echo "No candidate qualified on development; heldout remains sealed."
            exit 0
        fi
        sleep 2
    done
    until complete_rows "$dir/qualification.json" 40; do score test "$mode"; done
else
    exit 2
fi

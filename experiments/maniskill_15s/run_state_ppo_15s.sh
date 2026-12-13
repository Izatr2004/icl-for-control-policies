#!/usr/bin/env bash
# One resumable state PPO, bounded turns on Clifford's teacher slots.
set -euo pipefail
cd "$(dirname "$0")/../.."
out=runs/maniskill-state-ppo-15s-scratch
entry=experiments/maniskill_15s/state_ppo_15s.py
mkdir -p "$out/completed"
exec 8>"$out/pipeline.lock"
flock -n 8 || { echo "The state PPO launcher is already active."; exit 0; }
exec >>"$out/pipeline.log" 2>&1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONUNBUFFERED=1
export PYTHONPATH=.local/vargoal/state_rl:experiments/maniskill_15s
source experiments/reserve_idle_gpu.sh

run_turn() (
    exec 9>.local/teacher-training.lock
    ICL_STATE_SLOT=training
    if ! flock -n 9; then
        exec 9>&-
        exec 9>.local/teacher-vision.lock
        flock -n 9 || return 75
        ICL_STATE_SLOT=vision
    fi
    # Keep a spare pair of cards available on the shared host when starting a turn.
    local idle
    idle=$(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits |
        awk -F', *' '$1 ~ /^[0-9]+$/ && $2 ~ /^[0-9]+$/ && $1 < 128 && $2 == 0 {n++} END {print n+0}') || return 75
    (( idle >= 3 )) || return 75
    reserve_idle_gpu || return 75
    CUDA_VISIBLE_DEVICES=$ICL_GPU_UUID
    ICL_STATE_GPU_INDEX=$(nvidia-smi -i "$ICL_GPU_UUID" --query-gpu=index --format=csv,noheader,nounits) || return 75
    export CUDA_VISIBLE_DEVICES ICL_STATE_GPU_INDEX ICL_STATE_SLOT
    echo "$(date -Is) $1 on GPU $ICL_STATE_GPU_INDEX ($ICL_GPU_UUID), $idle idle before admission, $ICL_STATE_SLOT slot"
    exec nice -n 15 .venv/bin/python -u "$entry" guard "$1"
)

phases=$(.venv/bin/python "$entry" plan)
for phase in $phases; do
    [[ -s "$out/completed/$phase" ]] && continue
    echo "$(date -Is) Queued $phase"
    failures=0
    while true; do
        code=0
        run_turn "$phase" || code=$?
        if (( code == 0 )); then
            date -Is > "$out/completed/$phase.tmp"
            mv "$out/completed/$phase.tmp" "$out/completed/$phase"
            break
        fi
        if (( code != 75 )); then
            failures=$(( failures + 1 ))
            echo "$(date -Is) $phase exited $code, attempt $failures"
            if (( failures >= 3 )); then exit "$code"; fi
        fi
        sleep 30
    done
    sleep 2
done
echo "$(date -Is) State PPO training and held-out evaluation complete"

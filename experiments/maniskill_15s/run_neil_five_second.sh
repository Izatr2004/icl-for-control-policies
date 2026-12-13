#!/usr/bin/env bash
# Reference recipe, with a 50-million-step pilot and paired native 5/15-second scoring.
set -euo pipefail
cd "$(dirname "$0")/../.."
out=runs/maniskill-neil-camera-5s-native
mkdir -p "$out"
exec >>"$out/pipeline.log" 2>&1
exec 8>"$out/pipeline.lock"
flock -n 8 || exit 0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONPATH=.local/vargoal/state_rl:experiments/maniskill_15s
source experiments/reserve_idle_gpu.sh
turn() (
    exec 9>.local/teacher-training.lock
    flock -n 9 || return 75
    exec 6>.local/teacher-vision.lock
    flock -n 6 || return 75
    exec 7>.local/teacher-gpu-admission.lock
    flock 7
    local id fd target i
    local -a free=() fds=() chosen=()
    while read -r id; do
        if flock -n ".local/teacher-${id}.lock" true; then free+=("$id"); fi
    done < <(nvidia-smi --query-gpu=uuid,memory.used,utilization.gpu --format=csv,noheader,nounits |
        awk -F', *' '$1 ~ /^GPU-/ && $2 ~ /^[0-9]+$/ && $3 ~ /^[0-9]+$/ && $2 < 128 && $3 == 0 {print $1}' | tac)
    target=4
    if (( ${#free[@]} < 6 )); then target=2; fi
    if (( ${#free[@]} < target + 2 )); then return 75; fi
    for id in "${free[@]}"; do
        exec {fd}>".local/teacher-${id}.lock"
        if flock -n "$fd" && gpu_is_idle "$id"; then
            fds+=("$fd")
            chosen+=("$id")
            if (( ${#chosen[@]} == target )); then break; fi
        else
            exec {fd}>&-
        fi
    done
    (( ${#chosen[@]} == target )) || return 75
    CUDA_VISIBLE_DEVICES=$(IFS=,; echo "${chosen[*]}")
    export CUDA_VISIBLE_DEVICES
    exec 7>&-
    echo "$(date -Is) Granted $target GPUs with ${#free[@]} idle before admission"
    exec nice -n 15 .venv/bin/python -u experiments/maniskill_15s/neil_five_second.py guard
)
failures=0
while [[ ! -s "$out/evaluation.json" ]]; do
    code=0
    turn || code=$?
    if (( code == 75 )); then sleep 30; continue; fi
    if (( code != 0 )); then
        failures=$((failures+1))
        echo "$(date -Is) Worker exited $code (attempt $failures)"
        if (( failures >= 3 )); then
            echo "$(date -Is) repeated worker error $code" > "$out/launcher-failed"
            exit "$code"
        fi
        sleep 30
        continue
    fi
    failures=0
done
echo "$(date -Is) Native five-second PPO held-out scoring complete"

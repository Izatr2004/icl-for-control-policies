#!/usr/bin/env bash
# Reserve idle devices for one synchronous PPO team. The benchmark writes outside the training lineage.
set -euo pipefail
cd "$(dirname "$0")/../.."
stage=${1:?stage required}
count=${2:?GPU count required}
mode=${3:-train}
[[ "$count" == 2 || "$count" == 4 ]]
[[ "$mode" == benchmark || "$mode" == train ]]
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH=.local/vargoal/state_rl:experiments/maniskill_15s
source experiments/reserve_idle_gpu.sh
if [[ "$mode" == train ]]; then
    exec 9>.local/teacher-training.lock
    flock 9
fi
while :; do
    devices=()
    fds=()
    while read -r uuid; do
        exec {fd}>".local/teacher-${uuid}.lock"
        if flock -n "$fd" && gpu_is_idle "$uuid"; then
            devices+=("$uuid")
            fds+=("$fd")
            if (( ${#devices[@]} == count )); then break; fi
        else
            exec {fd}>&-
        fi
    done < <(nvidia-smi --query-gpu=uuid,memory.used,utilization.gpu --format=csv,noheader,nounits |
        awk -F', *' '$1 ~ /^GPU-/ && $2 ~ /^[0-9]+$/ && $3 ~ /^[0-9]+$/ && $2 < 128 && $3 == 0 {print $1}' | tac)
    available=${#devices[@]}
    if (( available == count )); then break; fi
    if [[ "$mode" == train ]] && (( available >= 1 )); then
        if (( available >= 2 )); then count=2; else count=1; fi
        for ((idx=count; idx<available; idx++)); do fd=${fds[idx]}; exec {fd}>&-; done
        devices=("${devices[@]:0:count}")
        break
    fi
    for fd in "${fds[@]}"; do exec {fd}>&-; done
    if [[ "$mode" == benchmark ]]; then echo "Waiting for $count idle GPUs for the timing run"; fi
    sleep 30
done
CUDA_VISIBLE_DEVICES=$(IFS=,; echo "${devices[*]}")
export CUDA_VISIBLE_DEVICES
echo "$(date -Is) Reserved $count GPU(s) for $mode: $CUDA_VISIBLE_DEVICES"
entry=experiments/maniskill_15s/neil_camera_15s.py
if [[ "$count" == 1 ]]; then exec nice -n 15 .venv/bin/python "$entry" train "$stage"; fi
extra=()
if [[ "$mode" == benchmark ]]; then extra+=(--benchmark); fi
exec nice -n 15 .venv/bin/python "$entry" parallel-stage "$stage" "$count" "${extra[@]}"

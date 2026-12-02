#!/usr/bin/env bash
# Run one stage under Clifford's shared teacher lock, on one freshly idle GPU.
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONUNBUFFERED=1 PYTHONPATH=.local/vargoal/state_rl:experiments/maniskill_15s
exec 9>.local/teacher-training.lock
flock 9
while true; do
    uuid=$(nvidia-smi --query-gpu=uuid,memory.used,utilization.gpu --format=csv,noheader,nounits |
        awk -F', *' '$1 ~ /^GPU-/ && $2 ~ /^[0-9]+$/ && $3 ~ /^[0-9]+$/ && $2 < 128 && $3 == 0 {gpu=$1} END {print gpu}')
    if [[ -n "$uuid" ]]; then break; fi
    sleep 60
done
export CUDA_VISIBLE_DEVICES="$uuid"
echo "$(date -Is) starting on $uuid" >&2
exec nice -n 15 .venv/bin/python "$@"

#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONUNBUFFERED=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONPATH=.local/vargoal/state_rl:.local/vargoal/state_bc:teachers
exec 9>.local/teacher-training.lock
echo "$(date -Is) Waiting for the active experiment to release its GPU slot"
flock 9
while :; do
    gpu=$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits |
        awk -F', *' '$2 < 128 && $3 == 0 {gpu=$1} END {print gpu}')
    if [[ -n "$gpu" ]]; then break; fi
    sleep 60
done
export CUDA_VISIBLE_DEVICES="$gpu"
echo "$(date -Is) Goal diagnostics on GPU $gpu"
timeout 45m .venv/bin/python experiments/diagnose_goal_control.py data/variable-goal-15s/icl/manifest.json \
    runs/variable-goal-15s/seed-1 runs/variable-goal-15s/diagnostics
echo "$(date -Is) Goal diagnostics complete"

#!/usr/bin/env bash
# Run one stage under Clifford's shared teacher lock, on one freshly idle GPU.
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONUNBUFFERED=1 PYTHONPATH=.local/vargoal/state_rl:experiments/maniskill_15s
exec 9>.local/teacher-training.lock
flock 9
source experiments/reserve_idle_gpu.sh
until reserve_idle_gpu; do
    sleep 60
done
export CUDA_VISIBLE_DEVICES="$ICL_GPU_UUID"
echo "$(date -Is) starting on $ICL_GPU_UUID" >&2
exec nice -n 15 .venv/bin/python "$@"

#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
lib=.venv/lib/python3.11/site-packages
oclib=.local/mujoco-oc/venv/lib/python3.11/site-packages
export PYTHONPATH="experiments/maniskill_15s/context_curve:experiments/maniskill_15s:experiments:experiments/mujoco_push_t:.local/vargoal/state_rl:.local/vargoal/state_bc:$lib:$oclib"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1 CUDA_DEVICE_ORDER=PCI_BUS_ID TOKENIZERS_PARALLELISM=false
entry=$1
shift
exec nice -n 15 .venv/bin/python "experiments/maniskill_15s/context_curve/$entry.py" "$@"

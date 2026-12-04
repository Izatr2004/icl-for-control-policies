#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
out=runs/mujoco-pusht/script-icl-15s
s=experiments/mujoco_push_t/shared_xy/script_icl.py
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=1 PYTHONUNBUFFERED=1 MUJOCO_GL=glfw
export PYTHONPATH=experiments:experiments/mujoco_push_t
exec 8>"$out/icl.lock"
flock -n 8 || exit 0
until [[ -s "$out/data/train/q3-001.npz" && -s "$out/data/validation/q3-001.npz" ]]; do sleep 10; done
CUDA_VISIBLE_DEVICES='' nice -n 15 .venv/bin/python "$s" pilot
until [[ -e "$out/data/complete" ]]; do sleep 30; done
exec 9>.local/teacher-training.lock
flock 9
source experiments/reserve_idle_gpu.sh
until reserve_idle_gpu; do sleep 60; done
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$ICL_GPU_UUID"
nice -n 15 .venv/bin/python "$s" full
exec nice -n 15 .venv/bin/python "$s" rollout

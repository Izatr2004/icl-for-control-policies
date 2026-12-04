#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
out=runs/mujoco-pusht/shared-xy-15s
s=experiments/mujoco_push_t/shared_xy
py=.local/mujoco-oc/venv/bin/python
export PYTHONPATH=experiments/mujoco_push_t PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=1
exec 8>"$out/ppo.lock"
flock -n 8 || exit 0
bash "$s/run_camera.sh" >> "$out/camera.log" 2>&1 &
camera_pid=$!
until [[ -s "$out/interface.json" ]]; do sleep 10; done
CUDA_VISIBLE_DEVICES='' MUJOCO_GL=glfw nice -n 15 "$py" "$s/ppo.py" state
wait "$camera_pid"

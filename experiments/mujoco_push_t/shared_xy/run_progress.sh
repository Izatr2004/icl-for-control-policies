#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
src=experiments/mujoco_push_t/shared_xy
out=runs/mujoco-pusht/shared-xy-15s/progress-reward
py=.local/mujoco-oc/venv/bin/python
mkdir -p "$out"
exec 7>"$out/run.lock"
flock -n 7 || exit 0
export PYTHONPATH=experiments/mujoco_push_t PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=1
if ! "$py" -c 'import json, sys; sys.exit(not json.load(open(sys.argv[1]))["passed"])' "$out/reward-check.json"; then
    CUDA_VISIBLE_DEVICES='' MUJOCO_GL=glfw nice -n 15 "$py" "$src/check_reward.py"
fi
CUDA_VISIBLE_DEVICES='' MUJOCO_GL=glfw nice -n 15 "$py" "$src/ppo.py" state --reward progress
if [[ -s "$out/state/camera-ready.json" ]]; then
    bash "$src/run_camera.sh" progress >> "$out/camera.log" 2>&1
fi

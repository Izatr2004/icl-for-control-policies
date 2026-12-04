#!/usr/bin/env bash
# Optional software-rendering worker for disjoint seeds in the frozen metric camera test.
set -euo pipefail
cd "$(dirname "$0")/../../.."
out=runs/mujoco-pusht/shared-xy-15s/repair26/camera-metric
py=.local/mujoco-oc/venv/bin/python
mkdir -p "$out"
exec 8>"$out/helper.lock"
flock -n 8 || exit 0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES='' MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBGL_ALWAYS_SOFTWARE=1
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
export PYTHONPATH=experiments/mujoco_push_t:experiments/mujoco_push_t/shared_xy:experiments/mujoco_push_t/repair26
export ICL_CAMERA_METRIC=1
MUJOCO_EGL_DEVICE_ID=$("$py" experiments/mujoco_push_t/paired15/egl_device.py software)
export MUJOCO_EGL_DEVICE_ID
while [[ ! -s "$out/complete.json" ]]; do
    if [[ -s "$out/selected.pt" ]] && awk -v cpus="$(nproc)" '$1 < cpus/2 {ok=1} END {exit !ok}' /proc/loadavg; then
        nice -n 15 "$py" experiments/mujoco_push_t/repair26/camera_scratch.py --heldout-only
    else
        sleep 20
    fi
done

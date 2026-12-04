#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
source experiments/reserve_idle_gpu.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=1
export PYTHONUNBUFFERED=1 PYTHONPATH=experiments/mujoco_push_t:experiments/mujoco_push_t/shared_xy:experiments/mujoco_push_t/repair26
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl CUDA_DEVICE_ORDER=PCI_BUS_ID
py=.local/mujoco-oc/venv/bin/python
root=runs/mujoco-pusht/shared-xy-15s/repair26/camera
entry=experiments/mujoco_push_t/repair26/camera_train.py
if [[ "${1:-}" == --final ]]; then
    shift
    root="$root-final"
    entry=experiments/mujoco_push_t/repair26/camera_final.py
elif [[ "${1:-}" == --scratch || "${1:-}" == --scratch-metric ]]; then
    flavor=scratch
    if [[ "$1" == --scratch-metric ]]; then export ICL_CAMERA_METRIC=1; flavor=metric; fi
    shift
    root="$root-$flavor"
    entry=experiments/mujoco_push_t/repair26/camera_scratch.py
fi
if [[ "${1:-}" == --recovery-transfer ]]; then
    shift
    root="runs/mujoco-pusht/shared-xy-15s/repair26/camera-recovery-transfer"
    entry=experiments/mujoco_push_t/repair26/camera_transfer.py
fi
if [[ "${1:-}" == --observer-ppo ]]; then
    shift
    root="runs/mujoco-pusht/shared-xy-15s/repair26/camera-observer-ppo"
    entry=experiments/mujoco_push_t/repair26/camera_observer_ppo.py
fi
mkdir -p "$root"
exec 8>"$root/scheduler.lock"
flock -n 8 || exit 0
while [[ ! -f "$root/complete.json" ]]; do
(
exec 9>.local/teacher-vision.lock
if flock -n 9 && reserve_idle_gpu; then
    export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
    unset LIBGL_ALWAYS_SOFTWARE CUDA_VISIBLE_DEVICES
    device="$ICL_GPU_BUS"
else
    exec 9>&-
    export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
    export LIBGL_ALWAYS_SOFTWARE=1 CUDA_VISIBLE_DEVICES=""
    device=software
fi
MUJOCO_EGL_DEVICE_ID=$("$py" experiments/mujoco_push_t/paired15/egl_device.py "$device")
export MUJOCO_EGL_DEVICE_ID
echo "Camera trainer renderer=$device"
exec nice -n 15 "$py" "$entry" "$@"
)
sleep 1
done

#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
out=runs/mujoco-pusht/shared-xy-15s
reward=${1:-auto}
progress="$out/progress-reward"
case "$reward" in
    baseline|auto) ;;
    progress) [[ -s "$progress/state/camera-ready.json" ]] || exit 1 ;;
    *) exit 2 ;;
esac
py=.local/mujoco-oc/venv/bin/python
selector=experiments/mujoco_push_t/paired15/egl_device.py
source experiments/reserve_idle_gpu.sh
export PYTHONPATH=experiments/mujoco_push_t PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl CUDA_DEVICE_ORDER=PCI_BUS_ID
mkdir -p "$out/camera"
exec 8>"$out/camera/scheduler.lock"
if [[ "$reward" == progress ]]; then
    until flock -w 30 8; do
        [[ ! -s "$progress/camera/test.json" ]] || exit 0
    done
else
    flock -n 8 || exit 0
fi
until [[ -s "$out/interface.json" ]]; do sleep 10; done
while true; do
    variant=$reward
    if [[ "$reward" == auto ]]; then
        variant=baseline
        if [[ -s "$progress/state/camera-ready.json" && ! -s "$progress/camera/test.json" ]]; then
            variant=progress
        fi
    fi
    folder="$out/camera"
    if [[ "$variant" == progress ]]; then folder="$progress/camera"; fi
    [[ ! -s "$folder/test.json" ]] || break
    (
        exec 9>.local/teacher-vision.lock
        if flock -n 9 && reserve_idle_gpu; then
            export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
            unset LIBGL_ALWAYS_SOFTWARE CUDA_VISIBLE_DEVICES
            device="$ICL_GPU_BUS"
            updates=10
        else
            exec 9>&-
            export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
            export LIBGL_ALWAYS_SOFTWARE=1 CUDA_VISIBLE_DEVICES=""
            device=software
            updates=1
        fi
        MUJOCO_EGL_DEVICE_ID=$("$py" "$selector" "$device")
        export MUJOCO_EGL_DEVICE_ID
        echo "$(date -Is) camera PPO renderer=$device block_updates=$updates"
        exec nice -n 15 "$py" experiments/mujoco_push_t/shared_xy/ppo.py camera --block-updates "$updates" --reward "$variant"
    )
    sleep 2
done

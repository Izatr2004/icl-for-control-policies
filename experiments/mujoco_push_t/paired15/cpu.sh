#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 LP_NUM_THREADS=1
export PYTHONUNBUFFERED=1 PYTHONPATH=experiments/mujoco_push_t:experiments/mujoco_push_t/paired15
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
out=runs/mujoco-pusht/four-teachers-15s
# Serialize each camera writer across CPU fallback and the hardware scheduler.
job=""
case "$1 $2 ${3:-}" in
  "policies ppo camera") job=camera-ppo ;;
  "demos render "*) job=${ICL_RENDER_LOCK:-render} ;;
  "policies bc camera") job=camera-bc ;;
  "policies eval camera") job=eval-camera-${5:-ppo} ;;
esac
if [[ -n "$job" ]]; then
    exec 7>"$out/$job.lock"
    # A CPU evaluation can run for hours. A duplicate evaluation must yield
    # immediately when it would otherwise hold the shared GPU reservation.
    if [[ -n ${ICL_FALLBACK:-} || ( -n ${ICL_EGL_GPU:-} && "$job" == eval-camera-* ) ]]; then
        flock -n 7 || exit 0
    else
        flock 7
    fi
    if [[ ( $job == camera-ppo || $job == eval-camera-ppo ) && -f "$out/ppo-camera/stopped" ]]; then
        exit 0
    fi
fi
if [[ ${ICL_SECOND_GPU:-0} == 1 && -n ${ICL_EGL_GPU:-} && "$job" == camera-ppo ]]; then
    # The CPU fallback may have held the checkpoint lock for several minutes.
    source experiments/reserve_idle_gpu.sh
    gpu_is_idle "$ICL_EGL_GPU" || exit 0
fi
if [[ -z ${ICL_EGL_GPU:-} ]]; then
    export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json LIBGL_ALWAYS_SOFTWARE=1 CUDA_VISIBLE_DEVICES=""
    if [[ "$1 $2" == "demos collect" || "$1 $2" == "policies bc" || "$1" == "chunk" || " $* " == *" state "* ]]; then
        export MUJOCO_GL=glfw
        unset PYOPENGL_PLATFORM
    else
        MUJOCO_EGL_DEVICE_ID=$(.local/mujoco-oc/venv/bin/python experiments/mujoco_push_t/paired15/egl_device.py software)
        export MUJOCO_EGL_DEVICE_ID
    fi
fi
exec nice -n 15 .local/mujoco-oc/venv/bin/python "experiments/mujoco_push_t/paired15/$1.py" "${@:2}"

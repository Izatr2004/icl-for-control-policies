#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
source experiments/reserve_idle_gpu.sh
source_dir=experiments/mujoco_push_t
py=.local/mujoco-oc/venv/bin/python
export PYTHONPATH="$source_dir:$source_dir/shared_xy:$source_dir/repair26:$source_dir/teacher_icl"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=1
case "$1" in
    pixel_intent.py|filtered_pixel_intent.py|pixel_parking.py|learned_moment_camera.py|visual_motor_memory.py|visual_intent.py)
        # The supplementary BC policies get one place in the shared hardware
        # queue between them, leaving normal turns for raw BC and camera PPO.
        exec 6>.local/direct-bc-supplementary-render.lock
        flock -w 60 6 || exit 0 ;;
esac
exec 9>.local/teacher-vision.lock
wait_for_gpu=10
if [[ $1 == camera_bc_queue.py || $1 == pixel_intent.py ]]; then wait_for_gpu=55; fi
if [[ $1 == bc_data.py && ${ICL_BC_RENDER_ONLY:-any} == hardware ]]; then wait_for_gpu=55; fi
if [[ $1 == bc_camera_optics.py || $1 == filtered_pixel_intent.py || $1 == pixel_parking.py || $1 == learned_moment_camera.py ]]; then wait_for_gpu=35; fi
if [[ $1 == bc_scene_trace.py ]]; then wait_for_gpu=55; fi
primary=runs/mujoco-pusht/direct15/direct-teachers-v2/bc-camera
allow_hardware=1
if [[ -f "$primary/active-development.json" && ! -e "$primary/first-stock-score-complete" ]]; then
    # Give the first interpretable full primary result priority over our own
    # supplementary camera jobs. PPO has its usual independent hardware turns.
    if [[ $1 == bc_data.py && ${ICL_BC_RENDER_ONLY:-any} == hardware ]]; then exit 75; fi
    if [[ $1 == visual_motor_memory.py || $1 == visual_intent.py ]]; then allow_hardware=0; fi
fi
if [[ $allow_hardware == 1 && ${2:-} != test && ${ICL_BC_RENDER_ONLY:-any} != software ]] && flock -w "$wait_for_gpu" 9 && reserve_idle_gpu; then
    if [[ -n ${ICL_BC_REQUIRED_BUS:-} && $ICL_GPU_BUS != "$ICL_BC_REQUIRED_BUS" ]]; then exit 75; fi
    export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
    unset LIBGL_ALWAYS_SOFTWARE CUDA_VISIBLE_DEVICES
    device="$ICL_GPU_BUS"
    export ICL_BC_RENDERER="NVIDIA EGL $device"
else
    exec 9>&-
    if [[ ${ICL_BC_RENDER_ONLY:-any} == hardware ]]; then exit 75; fi
    export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
    export LIBGL_ALWAYS_SOFTWARE=1 CUDA_VISIBLE_DEVICES=''
    if [[ ${ICL_BC_RENDER_ONLY:-any} == any && ${2:-} != test ]]; then
        export ICL_BC_CAMERA_QUEUE_SECONDS=12
    fi
    device=software
    export ICL_BC_RENDERER="Mesa software EGL"
fi
MUJOCO_EGL_DEVICE_ID=$("$py" "$source_dir/paired15/egl_device.py" "$device")
export MUJOCO_EGL_DEVICE_ID
module=$1
shift
exec nice -n 19 "$py" -u "$source_dir/direct15/$module" "$@"

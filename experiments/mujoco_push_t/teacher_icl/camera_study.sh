#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
source experiments/reserve_idle_gpu.sh
src=experiments/mujoco_push_t
export PYTHONPATH="experiments:$src:$src/shared_xy:$src/repair26:$src/teacher_icl"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=1
export PYTHONUNBUFFERED=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
teacher=${1:?camera-ppo or camera-bc}
size=${2:?pilot or full}
case "$size" in
    pilot) train=2; val=2; steps=500; selector=action-error ;;
    full) train=24; val=4; steps=2000; selector=rollout ;;
    *) exit 2 ;;
esac
root=runs/mujoco-pusht/teacher-icl
directory="$root/students/$teacher/$size"
data="$root/data/$teacher"
mkdir -p "$directory"
exec 8>"$directory/scheduler.lock"
flock -n 8 || exit 0
wait_data() {
    local split=$1 count=$2 q idx
    shift 2
    for q in "$@"; do
        for ((idx=0;idx<count;idx++)); do
            printf -v group '%s/%s/q%d-%03d.npz' "$data" "$split" "$q" "$idx"
            until [[ -s "$group" ]]; do sleep 10; done
        done
    done
}
reserve_backend() {
    local pin=$1
    if [[ "$pin" == any ]]; then reserve_idle_gpu; return; fi
    ICL_GPU_UUID=$(nvidia-smi -i "$pin" --query-gpu=uuid --format=csv,noheader) || return 1
    ICL_GPU_BUS=$pin
    exec 5>".local/teacher-${ICL_GPU_UUID}.lock"
    flock -n 5 && gpu_is_idle "$ICL_GPU_UUID"
}
compute_block() (
    local flag=$1 stage=$2 pin=any backend=software
    shift 2
    if [[ "$size" == full ]]; then
        pin=$(python3 "$src/teacher_icl/camera_resource.py" "$flag" "$stage")
        if [[ "$stage" != train ]]; then export ICL_CAMERA_OBSERVER_RUNTIME=1; fi
    fi
    if [[ "$pin" != software ]]; then
        exec 9>.local/teacher-vision.lock
        if flock -w 18 9 && reserve_backend "$pin"; then backend="$ICL_GPU_BUS"; fi
    fi
    if [[ "$backend" == software ]]; then
        exec 9>&- 5>&-
        if [[ "$size" != full || ("$pin" != any && "$pin" != software) ]]; then exit 75; fi
        export CUDA_VISIBLE_DEVICES=''
        if [[ "$stage" == train ]]; then
            python3 "$src/teacher_icl/camera_resource.py" train-headroom || exit 75
            exec 7>/tmp/icl-mujoco-secondary-render.lock
            flock -w 8 7 || exit 75
            python3 "$src/teacher_icl/camera_resource.py" train-headroom || exit 75
            set -- "$@" --device cpu --chunk 125
        else
            export LIBGL_ALWAYS_SOFTWARE=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
            export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
            MUJOCO_EGL_DEVICE_ID=$(.local/mujoco-oc/venv/bin/python "$src/paired15/egl_device.py" software)
            export MUJOCO_EGL_DEVICE_ID
        fi
    elif [[ "$stage" == train ]]; then
        export CUDA_VISIBLE_DEVICES="$ICL_GPU_UUID"
        set -- "$@" --device cuda --chunk 500
    else
        unset LIBGL_ALWAYS_SOFTWARE CUDA_VISIBLE_DEVICES
        export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
        export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
        MUJOCO_EGL_DEVICE_ID=$(.local/mujoco-oc/venv/bin/python "$src/paired15/egl_device.py" "$backend")
        export MUJOCO_EGL_DEVICE_ID
    fi
    echo "$stage $teacher $size on $backend"
    exec nice -n 15 .venv/bin/python "$@"
)
until_done() {
    local flag=$1 status
    shift
    while [[ ! -f "$flag" ]]; do
        status=0
        compute_block "$flag" "$@" || status=$?
        if ((status!=0 && status!=75)); then return "$status"; fi
        sleep 2
    done
}
wait_data train "$train" 1 2 3
wait_data validation "$val" 1 2 3
until_done "$directory/trained.json" train "$src/teacher_icl/camera_student.py" "$teacher" \
    --output "$directory" --train-per-quadrant "$train" --val-per-quadrant "$val" \
    --steps "$steps" --batch 16 --selection "$selector"
if [[ "$size" == full ]]; then
    until_done "$directory/complete.json" select "$src/teacher_icl/camera_select.py" "$directory" --block 4
    for split in test-in test-q4; do
        if [[ "$split" == test-in ]]; then count=4; wait_data "$split" "$count" 1 2 3
        else count=12; wait_data "$split" "$count" 4; fi
        until_done "$directory/$split-${count}perq-rollouts.done" evaluate \
            "$src/teacher_icl/camera_rollout.py" "$directory" "$split" --per-quadrant "$count" --block 5
    done
else
    until_done "$directory/validation-2perq-rollouts.done" evaluate \
        "$src/teacher_icl/camera_rollout.py" "$directory" validation --per-quadrant 2 --block 4
fi

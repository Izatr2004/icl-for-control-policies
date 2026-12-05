#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
source experiments/reserve_idle_gpu.sh
src=experiments/mujoco_push_t
py=.local/mujoco-oc/venv/bin/python
out=runs/mujoco-pusht/direct15/ppo-camera-reward
study=${1:-legacy}
[[ "$study" == legacy || "$study" == motor || "$study" == motor-relative || "$study" == motor-contact || "$study" == motor-curriculum ]] || exit 2
mkdir -p "$out"
exec 8>"$out/scheduler.lock"
if [[ "$study" == motor-* ]]; then flock 8; else flock -n 8 || exit 0; fi
export PYTHONPATH="$src:$src/direct15:$src/shared_xy"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 LP_NUM_THREADS=1
export PYTHONUNBUFFERED=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl CUDA_DEVICE_ORDER=PCI_BUS_ID

acquire_gpu_turn() {
    exec 9>.local/teacher-vision.lock
    if flock -w 16 9 && reserve_idle_gpu; then return 0; fi
    exec 9>&- 5>&-
    exec 9>.local/teacher-training.lock
    if flock -n 9 && reserve_idle_gpu; then return 0; fi
    exec 9>&- 5>&-
    return 1
}

block() (
    local arm=$1 arm_dir=$2 backend=software updates=1 episodes=1 phase=training renderer=any
    if [[ "$arm" == motor* && -f "$arm_dir/progress.json" ]]; then
        read -r phase renderer < <(python3 -c 'import json,sys; p=json.load(open(sys.argv[1])); print(p["phase"],p.get("renderer","any"))' "$arm_dir/progress.json")
        if [[ "$phase" == qualification || ( "$arm" == motor && "$phase" == development ) ]]; then renderer=software; fi
    fi
    if [[ "$renderer" != software && ! -f "$arm_dir/selection.json" ]] && acquire_gpu_turn; then
        backend=$ICL_GPU_BUS
        unset LIBGL_ALWAYS_SOFTWARE CUDA_VISIBLE_DEVICES
        export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
        updates=4
        episodes=2
    else
        exec 9>&- 5>&-
        [[ "$renderer" != hardware ]] || exit 75
        export LIBGL_ALWAYS_SOFTWARE=1 CUDA_VISIBLE_DEVICES=''
        export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
        if [[ "$arm" == motor-* && "$phase" == training ]]; then
            # A 2,400-step batch can take minutes under Mesa. Share the
            # primary slot per image instead of holding it for the rollout.
            export ICL_PPO_SOFTWARE_FRAME_LOCK=1
        else
            exec 7>/tmp/icl-mujoco-primary-render.lock
            if ! flock -w 3 7; then
                exec 7>&-
                python3 "$src/teacher_icl/camera_resource.py" train-headroom || exit 75
                exec 7>/tmp/icl-mujoco-secondary-render.lock
                flock -w 3 7 || exit 75
                python3 "$src/teacher_icl/camera_resource.py" train-headroom || exit 75
            fi
        fi
    fi
    export ICL_RENDERER_BUS="$backend"
    MUJOCO_EGL_DEVICE_ID=$("$py" "$src/paired15/egl_device.py" "$backend") || exit 1
    export MUJOCO_EGL_DEVICE_ID
    echo "$(date -Is) training or evaluating $arm direct camera PPO on $backend"
    if [[ "$arm" == motor-curriculum ]]; then
        episodes=2
        if [[ "$backend" != software && ( "$phase" == lesson || "$phase" == development ) ]]; then
            episodes=12
        fi
        exec nice -n 19 "$py" -u "$src/direct15/train_curriculum_ppo.py" camera --updates 1 --eval-episodes "$episodes" --slot-phase "$phase"
    fi
    if [[ "$arm" == motor* ]]; then
        local options=()
        if [[ "$arm" == motor-* ]]; then options=("--${arm#motor-}"); fi
        exec nice -n 19 "$py" -u "$src/direct15/train_motor_ppo.py" camera --updates 1 --eval-episodes 2 "${options[@]}"
    fi
    exec nice -n 15 "$py" -u "$src/direct15/camera_ppo.py" --arm "$arm" --updates "$updates" --eval-episodes "$episodes"
)

if [[ "$study" == motor* ]]; then
    arm_dir="runs/mujoco-pusht/direct15/ppo-repair/camera${study#motor}"
    while [[ ! -f "$arm_dir/done.json" ]]; do
        rc=0
        block "$study" "$arm_dir" || rc=$?
        if ((rc != 0 && rc != 75)); then exit "$rc"; fi
        sleep 2
    done
    exit 0
fi

while true; do
    if [[ ! -f "$out/perception-probe-on-policy.json" ]]; then
        samples=("$out"/probe-frames/episode-*.npz)
        if (( ${#samples[@]} >= 64 )); then
            env CUDA_VISIBLE_DEVICES='' MUJOCO_GL=glfw nice -n 19 "$py" "$src/direct15/camera_pixel_probe.py" on-policy
        fi
    fi
    arm=$(python3 "$src/direct15/camera_branch.py")
    case "$arm" in
        original) arm_dir=$out ;;
        spatial) arm_dir=runs/mujoco-pusht/direct15/ppo-camera-pixel-moments ;;
        done) exit 0 ;;
        *) exit 1 ;;
    esac
    rc=0
    block "$arm" "$arm_dir" || rc=$?
    if ((rc != 0 && rc != 75)); then exit "$rc"; fi
    sleep 2
done

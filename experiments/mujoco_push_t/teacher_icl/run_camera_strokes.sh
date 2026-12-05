#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
source experiments/reserve_idle_gpu.sh
source_name=${1:?Choose camera-ppo or camera-bc}
case "$source_name" in camera-ppo|camera-bc) ;; *) exit 2 ;; esac
root=runs/mujoco-pusht/teacher-icl
out="$root/stroke-student/$source_name"
available_cores=$(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc)
mkdir -p "$out"
exec 8>"$out/runner.lock"
flock -w 30 8 || exit 0
export PYTHONPATH=experiments:experiments/mujoco_push_t:experiments/mujoco_push_t/shared_xy:experiments/mujoco_push_t/repair26
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBGL_ALWAYS_SOFTWARE=1 CUDA_VISIBLE_DEVICES=''
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
MUJOCO_EGL_DEVICE_ID=$(.local/mujoco-oc/venv/bin/python experiments/mujoco_push_t/paired15/egl_device.py software)
export MUJOCO_EGL_DEVICE_ID
entry=experiments/mujoco_push_t/teacher_icl/stroke_student.py
# Camera groups can finish out of order because different workers render each seed.
until [[ $(find "$root/stroke-events/$source_name/train" -name '*.npz' 2>/dev/null | wc -l) -eq 72 ]]; do sleep 10; done
nice -n 15 .venv/bin/python -u "$entry" "$source_name" --train-only
for part in validation test-in test-q4; do
    until [[ $(find "$root/stroke-data/$source_name/$part" -name '*.npz' 2>/dev/null | wc -l) -eq 12 ]]; do sleep 10; done
done
while [[ ! -f "$out/test-q4-summary.json" ]]; do
(
    exec 9>.local/teacher-vision.lock
    if flock -n 9 && reserve_idle_gpu; then
        unset LIBGL_ALWAYS_SOFTWARE CUDA_VISIBLE_DEVICES
        export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
        MUJOCO_EGL_DEVICE_ID=$(.local/mujoco-oc/venv/bin/python experiments/mujoco_push_t/paired15/egl_device.py "$ICL_GPU_BUS")
        export MUJOCO_EGL_DEVICE_ID ICL_RENDER_BACKEND="stock hardware EGL, $ICL_GPU_BUS"
        nice -n 15 .venv/bin/python -u "$entry" "$source_name" --block 4
    else
        exec 9>&-
        if awk -v cores="$available_cores" '$1 > .75*cores { exit 0 } { exit 1 }' /proc/loadavg; then
            # One primary render slot for the raw visual teacher/student suffices under contention.
            sleep 15
        else
            export ICL_RENDER_BACKEND="stock software EGL"
            nice -n 15 .venv/bin/python -u "$entry" "$source_name" --block 4
        fi
    fi
)
sleep 1
done

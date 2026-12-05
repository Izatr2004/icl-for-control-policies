#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
source experiments/reserve_idle_gpu.sh
py=.local/mujoco-oc/venv/bin/python
src=experiments/mujoco_push_t
export PYTHONPATH="$src:$src/shared_xy:$src/repair26:$src/teacher_icl"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=1
teacher=${1:-camera-ppo}
limit=${2:-24}
dir="runs/mujoco-pusht/teacher-icl/data/$teacher"
mkdir -p "$dir"
exec 8>"$dir/scheduler.lock"
flock -w 600 8 || exit 0
if [[ "$teacher" == camera-bc ]]; then
  bc=runs/mujoco-pusht/shared-xy-15s/repair26/matched-bc/camera
  until [[ -s "$bc/selected.pt" && -s "$bc/selection.json" ]]; do sleep 10; done
fi
while [[ ! -f "$dir/complete-$limit" ]]; do
(
  exec 9>.local/teacher-vision.lock
  # Queue briefly behind a finishing block before using the software renderer.
  if flock -w 18 9 && reserve_idle_gpu; then
    export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
    unset LIBGL_ALWAYS_SOFTWARE CUDA_VISIBLE_DEVICES
    render="$ICL_GPU_BUS"
  else
    exec 9>&-
    # A separate capacity-guarded helper can render software episodes while this
    # scheduler keeps waiting for the GPU, avoiding an idle device between blocks.
    exec 6>runs/mujoco-pusht/teacher-icl/data/spare-cpu.lock
    if ! flock -n 6; then sleep 8; exit 0; fi
    exec 6>&-
    export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
    export LIBGL_ALWAYS_SOFTWARE=1 CUDA_VISIBLE_DEVICES=''
    render=software
  fi
  MUJOCO_EGL_DEVICE_ID=$("$py" "$src/paired15/egl_device.py" "$render")
  export MUJOCO_EGL_DEVICE_ID
  echo "Frozen $teacher collection renderer=$render"
  exec nice -n 15 "$py" -u "$src/teacher_icl/camera_collect.py" "$teacher" --per-quadrant "$limit" --block 0
)
sleep 1
done

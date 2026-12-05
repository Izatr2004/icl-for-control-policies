#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
src=experiments/mujoco_push_t
export PYTHONPATH="$src:$src/shared_xy:$src/repair26:$src/teacher_icl"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBGL_ALWAYS_SOFTWARE=1 CUDA_VISIBLE_DEVICES=''
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
py=.local/mujoco-oc/venv/bin/python
MUJOCO_EGL_DEVICE_ID=$("$py" "$src/paired15/egl_device.py" software)
export MUJOCO_EGL_DEVICE_ID
root=runs/mujoco-pusht/teacher-icl/data
mkdir -p "$root"
exec 8>"$root/spare-cpu.lock"
flock -w 120 8 || exit 0
while true; do
  if [[ -f "$root/camera-ppo/complete-24" && -f "$root/camera-bc/complete-24" ]]; then exit 0; fi
  chosen=$("$py" - <<'PY'
import os
from pathlib import Path
root=Path('runs/mujoco-pusht/teacher-icl/data')
candidates=['camera-ppo']
if Path('runs/mujoco-pusht/shared-xy-15s/repair26/matched-bc/camera/selection.json').exists():
    candidates.append('camera-bc')
candidates=[c for c in candidates if not (root/c/'complete-24').exists()]
if candidates: print(min(candidates,key=lambda c:len(list((root/c).glob('*/q*.npz')))))
PY
  )
  if [[ -z "$chosen" ]]; then sleep 30; continue; fi
  nice -n 15 "$py" -u "$src/teacher_icl/camera_collect.py" "$chosen" --per-quadrant 24 --block 0
  sleep 1
done

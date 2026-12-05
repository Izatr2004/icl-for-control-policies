#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../../.."
source experiments/reserve_idle_gpu.sh
root=runs/mujoco-pusht/shared-xy-15s/repair26/matched-bc
mkdir -p "$root"
exec 8>"$root/runner.lock"
flock -n 8 || exit 0
export PYTHONPATH=experiments/mujoco_push_t:experiments/mujoco_push_t/shared_xy:experiments/mujoco_push_t/repair26
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBGL_ALWAYS_SOFTWARE=1 CUDA_VISIBLE_DEVICES=''
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
py=.local/mujoco-oc/venv/bin/python
MUJOCO_EGL_DEVICE_ID=$("$py" experiments/mujoco_push_t/paired15/egl_device.py software)
export MUJOCO_EGL_DEVICE_ID
experiment=(nice -n 15 "$py" -u experiments/mujoco_push_t/repair26/matched_bc/experiment.py)
"${experiment[@]}" register
"${experiment[@]}" collect
"${experiment[@]}" fit
for policy in state-ppo state-bc; do
    "${experiment[@]}" score --policy "$policy"
done
camera_worker() {
  local mode="$1"
  while true; do
    backend=$("${experiment[@]}" renderer)
    if [[ "$backend" == done ]]; then break; fi
    (
        export ICL_EVAL_RENDERER=software
        exec 9>.local/teacher-vision.lock
        # A busy-host ICL GPU block usually takes about 20 s. Give the queued
        # reservation one block, then fall back to the shared software slot.
        wants_gpu=0
        if [[ "$backend" != software && "$mode" != software ]]; then wants_gpu=1; fi
        if [[ "$backend" != auto && "$backend" != software ]]; then
            if [[ "${ICL_GUARDED_RENDER:-0}" != 1 ]]; then
                echo "Resume this partially scored seed with ICL_GUARDED_RENDER=1 to use its original GPU." >&2
                exit 1
            fi
            wants_gpu=1
        fi
        if [[ "$wants_gpu" == 1 ]] && flock -w 30 9; then
            if [[ "$backend" == auto ]]; then
                if reserve_idle_gpu; then ICL_EVAL_RENDERER="$ICL_GPU_BUS"; fi
            else
                # Resume a partial group on its original device.
                uuid=$(nvidia-smi -i "$backend" --query-gpu=uuid --format=csv,noheader)
                exec 5>".local/teacher-${uuid}.lock"
                if flock -n 5 && gpu_is_idle "$uuid"; then ICL_EVAL_RENDERER="$backend"; fi
            fi
        fi
        if [[ "$ICL_EVAL_RENDERER" == software ]]; then
            exec 9>&-
            if [[ ( "$mode" == hardware && ! -f "$root/software-slice-complete" ) ||
                  ( "$backend" != auto && "$backend" != software ) ]]; then
                sleep 2; exit 0
            fi
        else
            export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
            unset LIBGL_ALWAYS_SOFTWARE CUDA_VISIBLE_DEVICES
            export CUDA_DEVICE_ORDER=PCI_BUS_ID
            MUJOCO_EGL_DEVICE_ID=$("$py" experiments/mujoco_push_t/paired15/egl_device.py "$ICL_EVAL_RENDERER")
            export MUJOCO_EGL_DEVICE_ID
        fi
        echo "Paired teacher test renderer=$ICL_EVAL_RENDERER slice=${ICL_BC_CAMERA_START:-0}-${ICL_BC_CAMERA_STOP:-40}"
        exec "${experiment[@]}" camera-group
    )
  done
}
if [[ "${ICL_GUARDED_RENDER:-0}" == 1 ]]; then
    # Disjoint roots preserve previous results and allow atomic consolidation.
    # Keep at most one software worker and one short, guarded hardware turn.
    ( export ICL_BC_CAMERA_START=20 ICL_BC_CAMERA_STOP=40; camera_worker hardware ) &
    hw_pid=$!
    trap 'kill "$hw_pid" 2>/dev/null || true' EXIT
    ( export ICL_BC_CAMERA_START=0 ICL_BC_CAMERA_STOP=20; camera_worker software )
    touch "$root/software-slice-complete"
    wait "$hw_pid"
    trap - EXIT
    "${experiment[@]}" merge
else
    camera_worker software
fi
"${experiment[@]}" summary

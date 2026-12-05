#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
source experiments/reserve_idle_gpu.sh
src=experiments/mujoco_push_t
entry="$src/teacher_icl/camera_action_study.py"
py=.venv/bin/python
root=runs/mujoco-pusht/teacher-icl
out="$root/confirmation-camera-actions-v1"
mkdir -p "$out" .local
exec 8>"$out/scheduler.lock"
flock -n 8 || exit 0
export PYTHONPATH="experiments:$src:$src/shared_xy:$src/repair26:$src/teacher_icl"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export CUDA_VISIBLE_DEVICES='' __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
headroom() { python3 "$src/teacher_icl/camera_resource.py" train-headroom; }
group_count() { local paths=("$1"/q*.npz); echo "${#paths[@]}"; }
shopt -s nullglob
cpu_work() (
    headroom || exit 0
    exec 7>/tmp/icl-mujoco-secondary-render.lock
    flock -n 7 || exit 0
    exec nice -n 15 "$py" -u "$entry" "$@"
)
original_complete() {
    local source
    for source in camera-ppo camera-bc; do
        [[ -f "$root/students/$source/full/test-in-4perq-rollouts.done" &&
           -f "$root/students/$source/full/test-q4-12perq-rollouts.done" &&
           -f "$root/stroke-student/$source/test-in-summary.json" &&
           -f "$root/stroke-student/$source/test-q4-summary.json" ]] || return 1
    done
}
# Prefer an idle card that already owns a partial matched query. The normal
# shared resource guard handles new cases and any unclaimed idle card.
preferred_bus() {
    python3 - "$root" <<'PY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1]); study=root/'confirmation-camera-actions-v1'
pending=[]
for source in ('camera-ppo','camera-bc'):
    for p in sorted((root/'action-token-student'/source/'validation-cases').glob('*.partial.json')):
        if not p.with_name(p.name.replace('.partial.json','.json')).exists():pending.append(p)
for p in sorted((study/'teacher-trajectories').glob('*/*/*/renderer.json')):
    slot=p.parent.name
    if slot in ('slot-0','slot-1'):
        if not (p.parent/'camera-bc.json').exists():pending.append(p)
    else:
        split,case=p.parts[-4:-2]
        if not (study/'outcomes'/'camera-bc'/split/(case+'.json')).exists():pending.append(p)
for bus in dict.fromkeys(json.loads(p.read_text())['renderer'] for p in pending):
    if bus.startswith('stock hardware EGL, '):print(bus.split(', ',1)[1])
    elif bus=='stock software EGL':print('software')
PY
}
reserve_preferred() {
    local preferred uuid bus
    while read -r preferred; do
        [[ "$preferred" != software ]] || continue
        while read -r uuid bus; do
            [[ "$bus" == "$preferred" ]] || continue
            exec 5>".local/teacher-${uuid}.lock"
            if flock -n 5 && gpu_is_idle "$uuid"; then
                ICL_GPU_UUID=$uuid; ICL_GPU_BUS=$bus; return 0
            fi
            exec 5>&-
        done < <(nvidia-smi --query-gpu=uuid,pci.bus_id --format=csv,noheader | awk -F', *' '{print $1, $2}')
    done < <(preferred_bus)
    return 1
}
render_work() (
    exec 9>.local/teacher-vision.lock
    need_software=false
    if preferred_bus | rg -qx software && headroom; then need_software=true; fi
    if ! "$need_software" && command -v nvidia-smi >/dev/null && flock -n 9 && { reserve_preferred || reserve_idle_gpu; }; then
        unset LIBGL_ALWAYS_SOFTWARE CUDA_VISIBLE_DEVICES
        export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
        export ICL_RENDER_BACKEND="stock hardware EGL, $ICL_GPU_BUS"
        backend=$ICL_GPU_BUS
    else
        exec 9>&-
        headroom || exit 0
        export LIBGL_ALWAYS_SOFTWARE=1 CUDA_VISIBLE_DEVICES=''
        export ICL_RENDER_BACKEND='stock software EGL'
        backend=software
    fi
    MUJOCO_EGL_DEVICE_ID=$(.local/mujoco-oc/venv/bin/python "$src/paired15/egl_device.py" "$backend")
    export MUJOCO_EGL_DEVICE_ID
    exec nice -n 15 "$py" -u "$entry" "$@" --block 1
)
nice -n 15 "$py" -u "$entry" plan
while [[ ! -f "$out/summary.json" ]]; do
    for source in camera-ppo camera-bc; do
        model="$root/action-token-student/$source"
        records=$(group_count "$root/stroke-data/$source/train")
        events=$(group_count "$root/stroke-events/$source/train")
        labels=$(group_count "$model/train-pseudolabels")
        if (( records > labels )); then
            cpu_work prepare --source "$source"
        elif (( records == 72 && events == 72 && labels == 72 )) && [[ ! -s "$model/protocol.json" ]]; then
            cpu_work train --source "$source"
        fi
    done
    if original_complete; then
        for source in camera-ppo camera-bc; do
            model="$root/action-token-student/$source"
            if [[ -s "$model/frozen.pt" && ! -s "$model/validation.json" ]]; then
                render_work validate --source "$source"
            fi
        done
        if [[ -s "$root/action-token-student/camera-ppo/validation.json" && -s "$root/action-token-student/camera-bc/validation.json" ]]; then
            render_work confirm
            sleep 1
            continue
        fi
    fi
    sleep 30
done

#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
src=experiments/mujoco_push_t
export PYTHONPATH="$src:$src/shared_xy:$src/repair26:$src/teacher_icl"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl CUDA_VISIBLE_DEVICES=''
py=.local/mujoco-oc/venv/bin/python
root=runs/mujoco-pusht/direct15/direct-teachers-v2
out="$root/bc-camera"
exec 8>"$out/evaluate.lock"
flock -n 8 || exit 0
while [[ ! -f "$out/selection.json" ]]; do
    job=$("$py" "$src/direct15/camera_bc_queue.py" next)
    if [[ -n $job ]]; then
        read -r family n step <<<"$job"
        bash "$src/direct15/render_direct_bc.sh" camera_bc_queue.py score "$family" "$n" "$step" --block 2
        nice -n 19 "$py" "$src/direct15/motor_bc.py" select camera
    elif [[ -e "$out/q256/trained.json" && -e "$root/bc-camera-rest/q256/trained.json" && -e "$root/bc-camera-diffusion/q256/trained.json" ]]; then
        exit 0
    else
        sleep 20
    fi
done
until [[ -e "$out/qualification.json" ]] && "$py" -c 'import json,sys;raise SystemExit(json.load(open(sys.argv[1]))["n"]!=40)' "$out/qualification.json"; do
    bash "$src/direct15/render_direct_bc.sh" motor_bc.py test camera --block 2
done

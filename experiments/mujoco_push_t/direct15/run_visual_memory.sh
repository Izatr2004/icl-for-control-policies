#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
src=experiments/mujoco_push_t
export PYTHONPATH="$src:$src/shared_xy:$src/repair26:$src/teacher_icl"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl CUDA_VISIBLE_DEVICES=''
py=.local/mujoco-oc/venv/bin/python
out=runs/mujoco-pusht/direct15/camera-motor-retrieval
mkdir -p "$out"
exec 8>"$out/study.lock"
flock -n 8 || exit 0
complete() {
    [[ -f "$1" ]] && "$py" -c 'import json,sys;raise SystemExit(int(json.load(open(sys.argv[1]))["n"]!=int(sys.argv[2])))' "$1" "$2"
}
for n in 16 64 128 256; do
    if [[ ! -f "$out/camera-$((4*n))-manifest.json" ]]; then
        while true; do
            rc=0
            flock "$out/features.writer.lock" nice -n 19 "$py" -u "$src/direct15/visual_motor_memory.py" prepare "$n" || rc=$?
            [[ $rc != 75 ]] || { sleep 30; continue; }
            [[ $rc == 0 ]] || exit "$rc"
            break
        done
    fi
    until complete "$out/development-$((4*n)).json" 12; do
        bash "$src/direct15/render_direct_bc.sh" visual_motor_memory.py dev "$n" --block 2
        sleep 1
    done
    "$py" "$src/direct15/visual_motor_memory.py" select "$n"
    if [[ -f "$out/selection.json" ]]; then
        until complete "$out/qualification.json" 40; do
            bash "$src/direct15/render_direct_bc.sh" visual_motor_memory.py test "$n" --block 2
        done
        exit 0
    fi
done

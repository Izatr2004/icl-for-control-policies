#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
src=experiments/mujoco_push_t
export PYTHONPATH="$src:$src/shared_xy:$src/repair26:$src/teacher_icl"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl CUDA_VISIBLE_DEVICES=''
py=.local/mujoco-oc/venv/bin/python
out=runs/mujoco-pusht/direct15/filtered-pixel-intent-bc
mkdir -p "$out"
exec 8>"$out/study.lock"
flock -n 8 || exit 0
reached() {
    [[ -f "$1" ]] && "$py" -c 'import json,sys;d=json.load(open(sys.argv[1]));raise SystemExit(d["n"]!=int(sys.argv[2]) or d["finished"]<int(sys.argv[3]))' "$1" "$2" "$3"
}
for n in 64 256; do
    until [[ -f "$out/q$n/frozen.json" ]]; do
        rc=0
        nice -n 19 "$py" -u "$src/direct15/filtered_pixel_intent.py" prepare "$n" || rc=$?
        [[ $rc == 0 || $rc == 75 ]] || exit "$rc"
        [[ $rc == 0 ]] || sleep 30
    done
    for entry in 'dev 12' 'replication 20' 'test 40'; do
        read -r stage total <<<"$entry"
        if [[ $stage == replication ]]; then
            [[ $n == 256 ]] || break
            reached "$out/q$n/dev.json" 12 9 || break
        elif [[ $stage == test ]]; then
            reached "$out/q$n/replication.json" 20 14 || break
        fi
        until reached "$out/q$n/$stage.json" "$total" 0; do
            bash "$src/direct15/render_direct_bc.sh" filtered_pixel_intent.py "$stage" "$n" --block 2
            sleep 1
        done
    done
done

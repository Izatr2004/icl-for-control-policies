#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
src=experiments/mujoco_push_t
export PYTHONPATH="$src:$src/shared_xy:$src/direct15"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=glfw
base=runs/mujoco-pusht/direct15/sequence-bc
out="$base-scale"
mkdir -p "$out"
exec 8>"$out/writer.lock"
flock -n 8 || exit 0
strong() {
    [[ -s $1 ]] && python3 -c 'import json,sys; r=json.load(open(sys.argv[1]))["rows"]; sys.exit(len(r)!=40 or sum(row["finished"] for row in r)<32)' "$1"
}
while [[ ! -f "$base/development-complete.json" && ! -f "$base/qualification.json" ]]; do sleep 30; done
if [[ -f "$base/qualification.json" ]]; then
    until python3 -c 'import json,sys; sys.exit(len(json.load(open(sys.argv[1]))["rows"])!=40)' "$base/qualification.json"; do sleep 15; done
    if strong "$base/qualification.json"; then exit 0; fi
fi
run() {
    local module=$1
    shift
    nice -n 19 .local/mujoco-oc/venv/bin/python -u "$src/direct15/$module" "$@"
}
run qualify_sequence.py --scale &
selector=$!
for size in 512 1024; do
    for cohort in development replication; do
        expected=12
        flags=()
        if [[ $cohort == replication ]]; then flags+=(--replicate); expected=20; fi
        report="$out/$cohort-$((4*size))-k3-continuity1.0-detail1.json"
        if [[ -s $report ]] && python3 -c 'import json,sys; sys.exit(len(json.load(open(sys.argv[1]))["rows"])!=int(sys.argv[2]))' "$report" "$expected"; then
            continue
        fi
        run sequence_memory.py --per-quadrant "$size" --commit 3 --continuity 1.0 --detail --scale "${flags[@]}"
    done
    if strong "$out/qualification.json"; then break; fi
done
wait "$selector"

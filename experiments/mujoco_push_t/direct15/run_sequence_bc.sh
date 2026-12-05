#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
src=experiments/mujoco_push_t
export PYTHONPATH="$src:$src/shared_xy:$src/direct15"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=glfw
out=runs/mujoco-pusht/direct15/sequence-bc
mkdir -p "$out"
exec 8>"$out/writer.lock"
flock -n 8 || exit 0
# Compare the fixed candidates on both development cohorts. The second set
# is additional development data and is never reported as held-out success.
for cohort in initial replication; do
    split=()
    [[ $cohort == initial ]] || split=(--replicate)
    for spec in "128 3 0.0 0" "256 3 0.5 0" "256 3 1.0 1" "256 6 1.0 1" "256 2 0.4 1"; do
        read -r count commitment continuity detail <<<"$spec"
        splitname=development
        expected=12
        if [[ $cohort == replication ]]; then splitname=replication; expected=20; fi
        report="$out/$splitname-$((4*count))-k$commitment-continuity$continuity-detail$detail.json"
        if [[ -s $report ]] && python3 -c 'import json,sys; sys.exit(len(json.load(open(sys.argv[1]))["rows"]) != int(sys.argv[2]))' "$report" "$expected"; then
            continue
        fi
        args=(--per-quadrant "$count" --commit "$commitment" --continuity "$continuity")
        [[ $detail == 0 ]] || args+=(--detail)
        nice -n 19 .local/mujoco-oc/venv/bin/python -u "$src/direct15/sequence_memory.py" "${args[@]}" "${split[@]}"
    done
done
nice -n 19 .local/mujoco-oc/venv/bin/python -u "$src/direct15/qualify_sequence.py"

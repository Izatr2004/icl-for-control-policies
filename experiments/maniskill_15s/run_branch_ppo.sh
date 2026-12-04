#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
src=experiments/maniskill_15s
out=runs/maniskill-branch-ppo
mkdir -p "$out"
exec 8>"$out/pipeline.lock"
flock -n 8 || exit 0
stage() {
    echo "$(date -Is) Queued $*"
    bash "$src/idle_gpu.sh" "$src/branch_ppo.py" "$@"
}
if [[ ! -s "$out/preflight.json" ]]; then stage preflight; fi
if [[ ! -s "$out/jimmy-reference/evaluation.json" ]]; then stage reference; fi
for mode in state camera; do
    if [[ -s "$out/$mode/evaluation.json" ]]; then continue; fi
    stages=(0)
    if [[ "$mode" == camera ]]; then stages=(0 1 2 3); fi
    for s in "${stages[@]}"; do
        stage train "$mode" "$s"
    done
    stage score "$mode"
done
echo "$(date -Is) Both branch comparisons finished"

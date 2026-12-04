#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
out=runs/mujoco-pusht/four-teachers-15s
s=experiments/mujoco_push_t/paired15
exec 6>"$out/chunk.lock"
flock -n 6 || exit 0
# The single-step and chunked candidates use identical training episodes and anchors.
candidate() {
    bash "$s/cpu.sh" chunk "$1" || return 1
    bash "$s/cpu.sh" policies eval "$1" --algo bc-chunk
}
candidate state >>"$out/bc-chunk-state.log" 2>&1 & a=$!
candidate camera >>"$out/bc-chunk-camera.log" 2>&1 & b=$!
status=0
wait "$a" || status=1
wait "$b" || status=1
exit "$status"

#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
s=experiments/mujoco_push_t/paired15
out=runs/mujoco-pusht/four-teachers-15s
mkdir -p "$out"
exec 8>"$out/supervisor.lock"
flock -n 8 || exit 1
run() { bash "$s/cpu.sh" "$@"; }
train_state() {
    while [[ ! -f "$out/ppo-state/complete" ]]; do
        run policies ppo state --limit 32768 || return 1
    done
    run policies eval state --algo ppo
}
train_bc() {
    run policies bc "$1" || return 1
    if [[ "$1" == state ]]; then run policies eval state --algo bc; fi
}
pids=()
flock -n "$out/data.lock" bash "$s/cpu.sh" demos collect >>"$out/collect.log" 2>&1 & pids+=($!)
train_state >>"$out/ppo-state.log" 2>&1 & pids+=($!)
train_bc state >>"$out/bc-state.log" 2>&1 & pids+=($!)
train_bc camera >>"$out/bc-camera.log" 2>&1 & pids+=($!)
bash "$s/chunk_run.sh" >>"$out/chunk.log" 2>&1 & pids+=($!)
bash "$s/finish.sh" >>"$out/finish.log" 2>&1 & pids+=($!)
bash "$s/spare_render.sh" >>"$out/render-spare.log" 2>&1 & pids+=($!)
bash "$s/fallback.sh" >>"$out/fallback.log" 2>&1 & pids+=($!)
bash "$s/vision.sh" >>"$out/camera-schedule.log" 2>&1 & pids+=($!)
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"

#!/usr/bin/env bash
# Use software rendering while the hardware slot is unavailable.
set -euo pipefail
cd "$(dirname "$0")/../../.."
out=runs/mujoco-pusht/four-teachers-15s
s=experiments/mujoco_push_t/paired15
exec 6>"$out/fallback.lock"
flock -n 6 || exit 0
export ICL_FALLBACK=1
ppo_cpu() {
    while [[ ! -f "$out/ppo-camera/complete" && ! -f "$out/ppo-camera/stopped" ]]; do
        limit=1024
        if ! compgen -G "$out/ppo-camera/step-*.zip" >/dev/null; then limit=256; fi
        bash "$s/cpu.sh" policies ppo camera --limit "$limit" || return 1
        sleep 10
    done
    while [[ ! -s "$out/ppo-camera/evaluation.json" && ! -f "$out/ppo-camera/stopped" ]]; do
        bash "$s/cpu.sh" policies eval camera --algo ppo || return 1
        sleep 10
    done
}
rgb_cpu() {
    while [[ ! -f "$out/bc-camera/full.done" ]]; do
        if [[ -d "$out/rgb" ]] && (( $(find "$out/rgb" -name '*.npz' | wc -l) == 448 )); then break; fi
        bash "$s/cpu.sh" demos render --limit 1 || return 1
        sleep 5
    done
    while [[ ! -f "$out/bc-camera/complete" ]]; do sleep 30; done
    while [[ ! -s "$out/bc-camera/evaluation.json" ]]; do
        bash "$s/cpu.sh" policies eval camera --algo bc || return 1
        sleep 10
    done
}
ppo_cpu >>"$out/ppo-camera-cpu.log" 2>&1 & first=$!
rgb_cpu >>"$out/render-cpu.log" 2>&1 & second=$!
status=0
wait "$first" || status=1
wait "$second" || status=1
exit "$status"

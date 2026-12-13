#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
src=experiments/maniskill_15s
out=runs/maniskill-neil-camera-15s
mkdir -p "$out"
exec 8>"$out/pipeline.lock"
flock -n 8 || { echo "The 15-second camera PPO pipeline is already active"; exit 0; }
exec >>"$out/pipeline.log" 2>&1
stage() {
    echo "$(date -Is) Queued $*"
    bash "$src/idle_gpu.sh" "$src/neil_camera_15s.py" "$@"
}
if [[ -s "$out/evaluation.json" ]]; then exit 0; fi
if [[ ! -s "$out/preflight.json" ]]; then stage preflight; fi
for index in 0 1 2 3 4 5 6; do
    if [[ -f "$out/camera/stage-$index/complete" ]]; then continue; fi
    if [[ -s "$out/parallel-gpus" ]]; then
        read -r devices <"$out/parallel-gpus"
        echo "$(date -Is) Queued training stage $index, up to $devices idle GPUs"
        if bash "$src/neil_parallel_slot.sh" "$index" "$devices" train; then
            :
        else
            failure=$?
            case "$failure" in 75|130|143) exit "$failure";; esac
            echo "$(date -Is) Parallel worker exited $failure. Resuming the last complete checkpoint on one idle GPU."
            stage train "$index"
        fi
    else
        stage train "$index"
    fi
    touch "$out/camera/stage-$index/complete"
done
stage score
echo "$(date -Is) Held-out 15-second camera PPO evaluation complete"

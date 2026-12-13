#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

export PYTHONPATH=teachers OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTHONUNBUFFERED=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
checkpoint=runs/camera-geometry/best.pt
fit_pid="$1"
ppo_pid="$2"
while kill -0 "$fit_pid" 2>/dev/null; do sleep 30; done
test -s "$checkpoint"

# Yield the GPU back to PPO even if the short evaluation fails.
paused=
resume() {
    if [[ -n "$paused" ]]; then kill -CONT "$paused" 2>/dev/null || true; fi
}
trap resume EXIT
trap 'exit 130' INT TERM HUP

if [[ "$(ps -p "$ppo_pid" -o args=)" == ".venv/bin/python teachers/state_ppo.py --exp-name mixed-ppo-seed2 --seed 2 --num-envs 256" ]]; then
    gpu=$(tr '\0' '\n' < "/proc/$ppo_pid/environ" | sed -n 's/^CUDA_VISIBLE_DEVICES=\([0-9]\+\)$/\1/p')
    test -n "$gpu"
    gpu_uuid=$(nvidia-smi --id="$gpu" --query-gpu=uuid --format=csv,noheader)
    if nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader,nounits |
        awk -F', *' -v uuid="$gpu_uuid" -v ppo="$ppo_pid" '$1==uuid && $2!=ppo {other=1} END{exit !other}'; then
        echo "The assigned GPU is shared. Waiting for the experiment lock."
        gpu=
    else
        echo "Pausing the verified local PPO process for camera rollout evaluation on GPU $gpu"
        kill -STOP "$ppo_pid"
        paused="$ppo_pid"
        sleep 2
    fi
fi
if [[ -z "${gpu:-}" ]]; then
    exec 9>.local/teacher-training.lock
    flock 9
    while :; do
        gpu=$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits |
            awk -F', *' '$2 < 128 && $3 == 0 {gpu=$1} END{print gpu}')
        if [[ -n "$gpu" ]]; then break; fi
        sleep 60
    done
fi
export CUDA_VISIBLE_DEVICES="$gpu"
expert=runs/icl-full-state-seed1/ckpt_776.pt
timeout --kill-after=10s 2m .venv/bin/python experiments/collect.py "$expert" \
  data/camera-geometry/check-ppo --batches 6 --seed 54001
timeout --kill-after=10s 2m .venv/bin/python experiments/collect.py "$expert" \
  data/camera-geometry/check-bc --batches 6 --seed 54001 --student "$checkpoint" --geometry-student

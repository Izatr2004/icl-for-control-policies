#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONUNBUFFERED=1
export PYTHONPATH=teachers CUDA_DEVICE_ORDER=PCI_BUS_ID
exec 9>.local/teacher-training.lock
flock -n 9
echo "Waiting for an idle GPU"
while :; do
    gpu=$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits |
      awk -F', *' '$2 < 128 && $3 == 0 {gpu=$1} END {print gpu}')
    if [[ -n "$gpu" ]]; then break; fi
    sleep 60
done
export CUDA_VISIBLE_DEVICES="$gpu"
echo "GPU $gpu"
python=.venv/bin/python
run=runs/camera-repair
expert=runs/icl-full-state-seed1/ckpt_776.pt
mkdir -p "$run"
timeout 30m "$python" experiments/collect.py "$expert" data/camera-repair/expert --rgb --batches 16 --envs 16
timeout 30m "$python" experiments/fit_bc.py "$run/fresh.pt" data/camera-repair/expert --epochs 20
timeout 10m "$python" teachers/camera_bc.py evaluate "$run/fresh.pt" --episodes 30
previous="$run/fresh.pt"
for round in 1 2 3; do
    mix=(unused 0.5 0.2 0.0)
    data="data/camera-repair/round-$round"
    timeout 30m "$python" experiments/collect.py "$expert" "$data" --rgb --batches 6 --envs 16 \
         --student "$previous" --mix "${mix[$round]}" --seed "$((31415 + round))"
    mapfile -t datasets < <(find data/camera-repair -mindepth 1 -maxdepth 1 -type d | sort)
    next="$run/round-$round.pt"
    timeout 30m "$python" experiments/fit_bc.py "$next" "${datasets[@]}" --epochs 12 --initialize "$previous"
    timeout 10m "$python" teachers/camera_bc.py evaluate "$next" --episodes 30
    previous="$next"
done

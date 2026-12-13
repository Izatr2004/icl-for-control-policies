#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTHONUNBUFFERED=1 PYTHONPATH=.local/vargoal/state_rl:teachers
exec 9>.local/teacher-training.lock
echo "$(date -Is) Waiting for PPO-only ICL to release the GPU slot"
flock 9
while :; do
    gpu=$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits |
        awk -F', *' '$2 < 128 && $3 == 0 {gpu=$1} END {print gpu}')
    if [[ -n "$gpu" ]]; then break; fi
    sleep 60
done
export CUDA_VISIBLE_DEVICES="$gpu"
echo "$(date -Is) Scripted Push-T pilot on GPU $gpu"
python=.venv/bin/python
timeout 3m "$python" experiments/scripted_push_t.py --out runs/scripted-push-t/rgb-smoke \
    --backend physx_cuda --envs 2 --batches 1 --quadrants 1 --rgb
for split in train validation; do
    if [[ "$split" == train ]]; then seed=51001; else seed=71001; fi
    source="data/scripted-push-t/pilot-$split"
    timeout 20m "$python" experiments/scripted_push_t.py --out "$source" --seed "$seed" \
        --backend physx_cuda --envs 32 --batches 2
    "$python" experiments/pack_scripted_bc.py "$source" "data/scripted-push-t/$split.npz"
done
echo "$(date -Is) Scripted demonstration pilot complete"

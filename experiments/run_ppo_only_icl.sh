#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONUNBUFFERED=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONPATH=.local/vargoal/state_rl:.local/vargoal/state_bc:teachers
run=runs/ppo-only-icl-15s
data=data/ppo-only-icl-15s
python=.venv/bin/python
trainer=.local/ppo-only/pusht_icl.py
teacher=$("$python" -c 'import json; print(json.load(open("runs/variable-goal-15s/ppo-selection/selection.json"))["selected"])')
mkdir -p "$run"
exec 9>.local/teacher-training.lock
flock 9
while :; do
    gpu=$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits |
        awk -F', *' '$2 < 128 && $3 == 0 {gpu=$1} END {print gpu}')
    if [[ -n "$gpu" ]]; then break; fi
    sleep 60
done
export CUDA_VISIBLE_DEVICES="$gpu"
echo "$(date -Is) GPU $gpu, PPO teacher $teacher"
timeout 10m "$python" "$trainer" collect --ppo-teacher "$teacher" --goals 8 4 4 4 --num-envs 32 \
    --out "$data/smoke" > "$run/smoke-collect.log" 2>&1
timeout 10m "$python" "$trainer" train --data-dir "$data/smoke" --out "$run/smoke" --iters 8 \
    --eval-every 4 --log-every 1 --batch-size 8 --warmup 1 > "$run/smoke-train.log" 2>&1
timeout 10m "$python" "$trainer" eval --data-dir "$data/smoke" --checkpoint "$run/smoke/best.pt" \
    --ppo-teacher "$teacher" --context-teachers ppo --goals 4 --starts 2 --ks 0 1 \
    --out "$run/smoke/closed-loop.json" > "$run/smoke-eval.log" 2>&1
echo "$(date -Is) Collecting full PPO-only dataset"
timeout 90m "$python" "$trainer" collect --ppo-teacher "$teacher" --goals 2048 128 128 128 \
    --num-envs 128 --out "$data" > "$run/collect.log" 2>&1
echo "$(date -Is) Training numerical PPO-only transformer"
timeout 12h "$python" "$trainer" train --data-dir "$data" --out "$run/seed-0" --seed 0 \
    --iters 100000 --batch-size 64 --stride 4 --lr 0.0001 --warmup 1000 --log-every 500 \
    > "$run/train.log" 2>&1
echo "$(date -Is) Evaluating frozen transformer"
timeout 90m "$python" "$trainer" offline --data-dir "$data" --checkpoint "$run/seed-0/best.pt" \
    --out "$run/seed-0/action-error.json" > "$run/offline.log" 2>&1
timeout 90m "$python" "$trainer" eval --data-dir "$data" --checkpoint "$run/seed-0/best.pt" \
    --ppo-teacher "$teacher" --context-teachers ppo --goals 128 --starts 4 \
    --out "$run/seed-0/closed-loop.json" > "$run/closed-loop.log" 2>&1
echo "$(date -Is) PPO-only ICL complete"

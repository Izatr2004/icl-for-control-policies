#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONUNBUFFERED=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
src=.local/vargoal
export PYTHONPATH="$src/state_rl:$src/state_bc:teachers"
python=.venv/bin/python
run=runs/variable-goal-15s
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
echo "$(date -Is) Variable-goal run on GPU $gpu"
ppo="$src/state_rl/pusht_state_ppo.py"
bc="$src/state_bc/pusht_state_bc.py"
env=PushTVarGoal-v1
timeout 5m "$python" "$ppo" preflight --out "$run/preflight" > "$run/preflight.log" 2>&1
name=variable-goal-15s-ppo-seed21
echo "$(date -Is) Training goal-conditioned PPO"
timeout 8h "$python" "$src/state_rl/run_ppo.py" .local/ManiSkill/examples/baselines/ppo/ppo.py \
    --env-id "$env" --exp-name "$name" --seed 21 --num-envs 256 --num-steps 100 \
    --num-eval-envs 32 --num-eval-steps 300 --no-partial-reset --num-minibatches 32 --update-epochs 8 \
    --gamma 0.99 --total-timesteps 50000000 --no-capture-video > "$run/ppo-train.log" 2>&1
timeout 20m "$python" "$ppo" eval --run-dir "runs/$name" --last 10 --episodes 100 \
    --val-seed 1001 --test-seed 5001 --out "$run/ppo-selection" > "$run/ppo-eval.log" 2>&1
expert=$("$python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected"])' "$run/ppo-selection/selection.json")
echo "$(date -Is) Distilling goal-conditioned BC from $expert"
mkdir -p data/variable-goal-15s
timeout 60m "$python" "$bc" collect --env-id "$env" --expert "$expert" --driver expert \
    --episodes 16384 --num-envs 128 --noise-std 0 0.1 0.2 0.3 --seed-base 17000 \
    --out data/variable-goal-15s/bc-train.npz > "$run/bc-collect.log" 2>&1
timeout 20m "$python" "$bc" collect --env-id "$env" --expert "$expert" --driver expert \
    --episodes 1024 --num-envs 128 --noise-std 0 --seed-base 36000 \
    --out data/variable-goal-15s/bc-validation.npz >> "$run/bc-collect.log" 2>&1
timeout 3h "$python" "$bc" train --env-id "$env" --train-data data/variable-goal-15s/bc-train.npz \
    --val-data data/variable-goal-15s/bc-validation.npz --out "$run/bc" --seed 21 --iters 200000 \
    --eval-every 10000 --eval-episodes 128 --val-seed 1001 > "$run/bc-train.log" 2>&1
timeout 15m "$python" "$bc" eval-quadrants --env-id "$env" --checkpoint "$run/bc/best.pt" \
    --episodes 100 --seed 5001 --out "$run/bc-test.json" > "$run/bc-eval.log" 2>&1
echo "$(date -Is) Teacher training and evaluation complete"

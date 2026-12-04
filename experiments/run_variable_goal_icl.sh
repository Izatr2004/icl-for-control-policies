#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONUNBUFFERED=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONPATH=.local/vargoal/state_rl:.local/vargoal/state_bc:teachers
run=runs/variable-goal-15s
python=.venv/bin/python
exec 9>.local/teacher-training.lock
flock 9
test -s "$run/ppo-selection/selection.json" && test -s "$run/bc-test.json"
expert=$("$python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected"])' "$run/ppo-selection/selection.json")
pick_gpu() {
    local gpu
    while :; do
        gpu=$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits |
            awk -F', *' '$2 < 128 && $3 == 0 {gpu=$1} END {print gpu}')
        if [[ -n "$gpu" ]]; then break; fi
        sleep 60
    done
    export CUDA_VISIBLE_DEVICES="$gpu"
    echo "$(date -Is) Selected GPU $gpu"
}
pick_gpu
timeout 90m "$python" experiments/collect_variable_goals.py "$expert" "$run/bc/best.pt" data/variable-goal-15s/icl \
    > "$run/icl-collect.log" 2>&1
for seed in 1 2 3; do
    pick_gpu
    timeout 3h "$python" experiments/run_icl.py data/variable-goal-15s/icl/manifest.json "$run/seed-$seed" \
        --seed "$seed" --rollout-envs 16 > "$run/transformer-$seed.log" 2>&1
done
"$python" experiments/summarize.py "$run"
echo "$(date -Is) Variable-goal ICL experiment complete"

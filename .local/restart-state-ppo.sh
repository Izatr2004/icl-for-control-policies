#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2 PYTHONUNBUFFERED=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
python=.venv/bin/python
run_dir=runs/teacher-pilot
mkdir -p "$run_dir"

# Keep local invocations mutually exclusive and pick a fresh idle GPU by stage.
exec 9>.local/teacher-training.lock
flock -n 9
select_gpu() {
    local gpu
    gpu=$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits |
        awk -F', *' '$2 < 128 && $3 == 0 {gpu=$1} END {print gpu}')
    if [[ -z "$gpu" ]]; then
        echo "No idle GPU; stopping at the current stage." >&2
        return 1
    fi
    export CUDA_VISIBLE_DEVICES="$gpu"
    echo "Selected host GPU $gpu"
}


echo "$(date -Is) Full-state PPO training"
select_gpu
timeout 4h "$python" teachers/state_ppo.py --exp-name icl-full-state-seed1 \
    --num-envs 256 --num-eval-envs 16 --eval-freq 25 >> "$run_dir/ppo-train.log" 2>&1
echo "$(date -Is) Completed full-state PPO training"

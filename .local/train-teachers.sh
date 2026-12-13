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

select_gpu
"$python" -c 'import torch; assert torch.cuda.device_count() == 1; print(torch.cuda.get_device_name(0))'
count=200
data_dir="data/pusht-joint-physx_cuda-$count"
mkdir -p "$data_dir"
for file in data/pusht-joint-physx_cpu-3/trajectory.none.*; do
    target="$data_dir/${file##*/}"
    if [[ ! -e "$target" ]]; then ln "$file" "$target"; fi
done
demo="$data_dir/trajectory.rgb.pd_joint_delta_pos.physx_cuda.h5"
echo "$(date -Is) Camera replay"
timeout 30m bash teachers/replay_rgb.sh "$count" 8 > "$run_dir/replay.log" 2>&1
echo "$(date -Is) Camera BC training"
select_gpu
timeout 45m "$python" teachers/camera_bc.py train "$demo" "$run_dir/camera-bc.pt" \
    --epochs 25 --batch-size 128 > "$run_dir/bc-train.log" 2>&1
echo "$(date -Is) Camera BC evaluation"
select_gpu
timeout 30m "$python" teachers/camera_bc.py evaluate "$run_dir/camera-bc.pt" \
    --episodes 30 > "$run_dir/bc-eval.log" 2>&1
echo "$(date -Is) Full-state PPO smoke"
select_gpu
timeout 10m "$python" teachers/state_ppo.py --exp-name icl-full-state-smoke \
    --num-envs 8 --num-eval-envs 2 --num-minibatches 2 --update-epochs 1 \
    --total-timesteps 1600 > "$run_dir/ppo-smoke.log" 2>&1
echo "$(date -Is) Full-state PPO training"
select_gpu
timeout 4h "$python" teachers/state_ppo.py --exp-name icl-full-state-seed1 \
    --num-envs 256 --num-eval-envs 16 --eval-freq 25 > "$run_dir/ppo-train.log" 2>&1
echo "$(date -Is) Completed both teacher runs"

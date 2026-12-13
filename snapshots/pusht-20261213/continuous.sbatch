#!/usr/bin/env bash
#SBATCH --job-name=pusht-prefix
#SBATCH --array=0-5%3
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --output=pusht-prefix-%A-%a.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
# Each allocation exposes one BF16 GPU. Keep zero-based contiguous array indices.
bash experiments/maniskill_15s/context_curve/worker.sh cluster_run continuous \
    --shards "$SLURM_ARRAY_TASK_COUNT" --shard-index "$SLURM_ARRAY_TASK_ID"

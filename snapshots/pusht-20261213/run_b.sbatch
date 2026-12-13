#!/usr/bin/env bash
#SBATCH --job-name=pusht-run-b
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=3
#SBATCH --mem=24G
#SBATCH --output=pusht-run-b-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
exec bash run_jimmy.sh --gpus "${SLURM_GPUS_ON_NODE:-1}"

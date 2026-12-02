#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

count="${1:-20}"
num_envs="${2:-1}"
backend=physx_cuda

# Use separate directories for different replay sizes and backends.
directory="data/pusht-joint-$backend-$count"
mkdir -p "$directory"
source_name=trajectory.none.pd_joint_delta_pos.physx_cuda
remote=https://huggingface.co/datasets/haosulab/ManiSkill_Demonstrations/resolve/main/demos/PushT-v1/rl
for extension in json h5; do
  path="$directory/$source_name.$extension"
  if [[ ! -s "$path" ]]; then
    curl --fail --location --retry 2 "$remote/$source_name.$extension" -o "$path.part"
    mv "$path.part" "$path"
  fi
done

.venv/bin/python -m mani_skill.trajectory.replay_trajectory \
  --traj-path "$directory/$source_name.h5" --count "$count" --num-envs "$num_envs" \
  --obs-mode rgb --sim-backend "$backend" --use-env-states --save-traj
printf 'Replayed dataset: %s\n' "$directory/trajectory.rgb.pd_joint_delta_pos.$backend.h5"

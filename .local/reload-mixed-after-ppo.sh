#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
controller="$1"
training_timeout="$2"

if [[ "$(ps -p "$controller" -o args=)" != "bash experiments/run_mixed_pilot.sh" ||
      "$(ps -p "$training_timeout" -o ppid= | xargs)" != "$controller" ||
      "$(ps -p "$training_timeout" -o args=)" != "timeout 4h .venv/bin/python teachers/state_ppo.py --exp-name mixed-ppo-seed2 --seed 2 --num-envs 256" ]]; then
    echo "Could not verify the active pipeline and its PPO child" >&2
    exit 1
fi

# Stop only the pipeline shell. Its PPO child continues to its final checkpoint.
trap 'kill -CONT "$controller" 2>/dev/null || true' EXIT
trap 'exit 130' INT TERM HUP
kill -STOP "$controller"
echo "$(date -Is) Waiting for active PPO seed 2 to finish before refreshing camera teacher"
while status=$(ps -p "$training_timeout" -o stat=) && [[ "$status" != Z* ]]; do
    sleep 30
done
test -s runs/mixed-ppo-seed2/final_ckpt.pt
kill -TERM "$controller"
kill -CONT "$controller"
trap - EXIT
echo "$(date -Is) PPO seed 2 complete. Reloading with geometry BC and existing PPO checkpoints"
exec bash experiments/run_mixed_pilot.sh

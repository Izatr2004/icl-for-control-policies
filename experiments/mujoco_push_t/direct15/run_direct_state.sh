#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MUJOCO_GL=glfw CUDA_VISIBLE_DEVICES=""
export PYTHONPATH=experiments/mujoco_push_t:experiments/mujoco_push_t/shared_xy:experiments/mujoco_push_t/direct15
entry=experiments/mujoco_push_t/direct15
py=.local/mujoco-oc/venv/bin/python
root=runs/mujoco-pusht/direct15/direct-teachers-v2
full="$root/ppo-state-full-sustained"
mkdir -p "$full"
exec 8>"$root/state-supervisor.lock"
flock -n 8 || exit 0
"$py" "$entry/state_reward_decision.py"
for step in 192000 384000; do
    if [[ ! -f "$full/development-$step.json" ]]; then
        nice -n 15 "$py" -u "$entry/train_direct_state.py" --reward sustained --all-measurements --stop-after "$step" >> "$full/train.log" 2>&1
    fi
    if [[ -f "$full/frozen.json" ]]; then
        exec nice -n 15 "$py" -u "$entry/train_direct_state.py" --reward sustained --all-measurements >> "$full/train.log" 2>&1
    fi
    if [[ ! -f "$full/decision-$step.json" ]]; then
        nice -n 15 "$py" -u "$entry/state_rollout_audit.py" "$full/candidate-$step.zip" >> "$full/train.log" 2>&1
    fi
    decision=$("$py" "$entry/state_reward_decision.py" "$step")
    if [[ "$decision" == switch ]]; then
        next="$root/ppo-state-full-directional-$step"
        mkdir -p "$next"
        check=384000
        if [[ "$step" == 384000 ]]; then check=600000; fi
        "$py" "$entry/state_exploration.py" "$next" "$check"
        if [[ ! -f "$next/development-$check.json" ]]; then
            nice -n 15 "$py" -u "$entry/train_direct_state.py" --reward directional --all-measurements --direction-step "$step" --stop-after "$check" >> "$next/train.log" 2>&1
        fi
        if [[ -f "$next/frozen.json" ]]; then
            exec nice -n 15 "$py" -u "$entry/train_direct_state.py" --reward directional --all-measurements --direction-step "$step" >> "$next/train.log" 2>&1
        fi
        if [[ ! -f "$next/candidate-$check-behavior.json" ]]; then
            nice -n 15 "$py" -u "$entry/state_rollout_audit.py" "$next/candidate-$check.zip" >> "$next/train.log" 2>&1
        fi
        decision=$("$py" "$entry/state_exploration.py" "$next" "$check" --apply)
        if [[ "$decision" == switch ]]; then
            scaled="$root/ppo-state-full-directional-$step-halfxy-$check"
            mkdir -p "$scaled"
            exec nice -n 15 "$py" -u "$entry/train_direct_state.py" --reward directional --all-measurements --direction-step "$step" --exploration-step "$check" >> "$scaled/train.log" 2>&1
        fi
        exec nice -n 15 "$py" -u "$entry/train_direct_state.py" --reward directional --all-measurements --direction-step "$step" >> "$next/train.log" 2>&1
    fi
done
exec nice -n 15 "$py" -u "$entry/train_direct_state.py" --reward sustained --all-measurements >> "$full/train.log" 2>&1

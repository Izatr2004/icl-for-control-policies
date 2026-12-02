#!/usr/bin/env bash
# Train both goal-conditioned ManiSkill PPO teachers, alternating on one idle GPU.
set -euo pipefail
cd "$(dirname "$0")/../.."
src=experiments/maniskill_15s
out=runs/maniskill-15s
mkdir -p "$out"
exec 8>"$out/pipeline.lock"
flock -n 8 || { echo "The paired PPO pipeline is already running"; exit 1; }
if [[ ! -s "$out/preflight.json" ]]; then
    bash "$src/idle_gpu.sh" "$src/check.py" "$out/preflight.json" >"$out/preflight.log" 2>&1
fi
# Each update uses 256 environments x 100 steps. Episodes span three rollout buffers.
# A short first block checks both trainers; later blocks continue with their own Adam state.
updates=(10 195 195 195 195 195 195 195 195 195 188)
for block in "${!updates[@]}"; do
    for mode in state camera; do
        name="maniskill-15s/$mode/block-$block"
        stage="runs/$name"
        mkdir -p "$stage"
        if [[ -e "$stage/complete" ]]; then continue; fi
        continuation=()
        if (( block > 0 )); then
            prior="$out/$mode/block-$((block-1))/final_ckpt.pt"
            test -s "$prior" && test -s "$prior.optim"
            continuation=(--checkpoint "$prior")
        fi
        echo "$(date -Is) $mode block $block: ${updates[block]} PPO updates"
        bash "$src/idle_gpu.sh" "$src/train.py" "$mode" --exp-name "$name" \
            --seed "$((21+block))" --total-timesteps "$((updates[block]*25600))" \
            --num-envs 256 --num-steps 100 --num-eval-envs 32 --num-eval-steps 300 \
            --gamma .99 --num-minibatches 32 --update-epochs 8 --no-capture-video \
            --no-partial-reset --eval-freq 25 "${continuation[@]}" > "$stage/train.log" 2>&1
        test -s "$stage/final_ckpt.pt" && test -s "$stage/final_ckpt.pt.optim"
        touch "$stage/complete"
    done
done
for mode in state camera; do
    if [[ ! -s "$out/$mode/evaluation.json" ]]; then
        bash "$src/idle_gpu.sh" "$src/evaluate.py" "$mode" "$out/$mode" > "$out/$mode/evaluate.log" 2>&1
    fi
done
echo "$(date -Is) Both PPO teachers trained and evaluated"

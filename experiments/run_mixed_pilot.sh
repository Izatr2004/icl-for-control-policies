#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

export PYTHONPATH=teachers OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTHONUNBUFFERED=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
exec 9>.local/teacher-training.lock
flock 9
run=runs/mixed-icl
data=data/mixed-icl
mkdir -p "$run" "$data"
python=.venv/bin/python

idle_gpu() {
    local gpu
    while :; do
        gpu=$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits |
            awk -F', *' '$2 < 128 && $3 == 0 {gpu=$1} END {print gpu}')
        if [[ -n "$gpu" ]]; then
            export CUDA_VISIBLE_DEVICES="$gpu"
            echo "$(date -Is) Starting $* on GPU $gpu"
            return
        fi
        sleep 60
    done
}

collect() {
    local log="$1"
    shift
    idle_gpu collector
    timeout 45m "$python" experiments/collect.py "$@" >> "$log" 2>&1
}

fit_camera() {
    local seed="$1" expert="$2"
    local work="$data/camera-$seed" output="$run/camera-$seed"
    mkdir -p "$output"
    collect "$output/fit.log" "$expert" "$work/expert" --rgb --batches 16 --seed "$((31000 + seed))"
    local prior="$output/fresh.pt"
    CUDA_VISIBLE_DEVICES= timeout 25m "$python" experiments/geometry_bc.py train "$prior" "$work/expert" \
        --seed "$seed" >> "$output/fit.log" 2>&1
    local round mix next
    local datasets=("$work/expert")
    for round in 1 2; do
        if ((round == 1)); then mix=0.5; else mix=0.1; fi
        collect "$output/fit.log" "$expert" "$work/round-$round" --rgb --batches 6 \
            --student "$prior" --geometry-student --mix "$mix" --seed "$((32000 + 10 * seed + round))"
        datasets+=("$work/round-$round")
        next="$output/round-$round.pt"
        CUDA_VISIBLE_DEVICES= timeout 25m "$python" experiments/geometry_bc.py train "$next" "${datasets[@]}" \
            --seed "$seed" >> "$output/fit.log" 2>&1
        prior="$next"
    done
    local checkpoint
    for checkpoint in fresh round-1 round-2; do
        idle_gpu "camera validation seed $seed"
        timeout 5m "$python" experiments/geometry_bc.py evaluate "$output/$checkpoint.pt" \
            --seed "$((33000 + seed * 100))" > "$output/eval-$checkpoint.log" 2>&1
    done
    "$python" - "$output" <<'SELECT'
import re
import sys
from pathlib import Path
root = Path(sys.argv[1])
models = ("fresh", "round-1", "round-2")
scores = []
for model in models:
    record = (root / f"eval-{model}.log").read_text()
    once, end = re.search(r"success-once: ([0-9.]+)%; success-at-end: ([0-9.]+)%", record).groups()
    scores.append((float(end), float(once)))
(root / "selected.txt").write_text(str(root / (models[max(range(len(scores)), key=scores.__getitem__)] + ".pt")))
SELECT
}

pick_ppo_checkpoint() {
    awk -F= '
        /^Epoch:/{split($0, a, /[ ,]+/); iteration=a[2]}
        /eval_success_once_mean/{once=$2}
        /eval_success_at_end_mean/{print $2, once, iteration}
    ' "$1" | sort -k1,1nr -k2,2nr -k3,3n | awk 'NR==1{print $3}'
}

for seed in 1 2 3 4 5; do
    echo "$(date -Is) Teacher lineage $seed"
    if ((seed == 1)); then
        expert=runs/icl-full-state-seed1/ckpt_776.pt
        camera=runs/camera-geometry/best.pt
        if [[ ! -s "$camera" ]]; then
            echo "Camera repair did not produce its final checkpoint." >&2
            exit 1
        fi
    else
        run_name="mixed-ppo-seed$seed"
        if [[ ! -s "runs/$run_name/final_ckpt.pt" ]]; then
            idle_gpu "full-state PPO seed $seed"
            timeout 4h "$python" teachers/state_ppo.py --exp-name "$run_name" --seed "$seed" \
                --num-envs 256 > "$run/ppo-$seed.log" 2>&1
        fi
        iteration=$(pick_ppo_checkpoint "$run/ppo-$seed.log")
        expert="runs/$run_name/ckpt_$iteration.pt"
        fit_camera "$seed" "$expert"
        camera=$(cat "$run/camera-$seed/selected.txt")
    fi
    if ((seed <= 2)); then rollout_seed=56001
    elif ((seed == 3)); then rollout_seed=56002
    else rollout_seed=56003
    fi
    printf '%s\n' "$expert" > "$run/ppo-$seed.checkpoint"
    printf '%s\n' "$camera" > "$run/bc-$seed.checkpoint"
    echo "$(date -Is) Matched teacher rollouts for lineage $seed" >> "$run/teachers.log"
    collect "$run/teachers.log" "$expert" "$data/ppo-$seed" --batches 4 --seed "$rollout_seed"
    collect "$run/teachers.log" "$expert" "$data/bc-$seed" --batches 4 --seed "$rollout_seed" --student "$camera" --geometry-student
done

"$python" - "$data" "$run/manifest.json" <<'PY'
import json
import sys
from pathlib import Path

data, manifest = map(Path, sys.argv[1:])
rows = [
    dict(name=f"{kind}-{seed}", type=kind, split=split, data=str(data / f"{kind}-{seed}"),
         checkpoint=(manifest.parent / f"{kind}-{seed}.checkpoint").read_text().strip())
    for seed, split in enumerate(("train", "train", "validation", "test", "test"), 1)
    for kind in ("bc", "ppo")
]
manifest.write_text(json.dumps(rows, indent=2))
PY

for seed in 1 2 3; do
    idle_gpu "mixed transformer seed $seed"
    timeout 3h "$python" experiments/run_icl.py "$run/manifest.json" "$run/seed-$seed" \
        --seed "$seed" > "$run/transformer-$seed.log" 2>&1
done

"$python" experiments/summarize.py "$run"
echo "$(date -Is) Mixed teacher pilot complete"

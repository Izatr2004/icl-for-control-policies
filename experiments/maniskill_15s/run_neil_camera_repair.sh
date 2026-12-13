#!/usr/bin/env bash
# One checkpointed camera PPO on its reserved device, with regular host pressure checks.
set -euo pipefail
cd "$(dirname "$0")/../.."
root=runs/maniskill-neil-camera-repair
if [[ ${1:-} == both ]]; then
    mkdir -p "$root/short-first/precision"
    touch "$root/short-first/enabled" "$root/short-first/precision/enabled"
    bash experiments/maniskill_15s/run_neil_camera_repair.sh short-first &
    short_pid=$!
    status=0
    bash experiments/maniskill_15s/run_neil_camera_repair.sh || status=$?
    wait "$short_pid" || status=$?
    exit "$status"
fi
out=$root
profile=()
lock=.local/teacher-training.lock
if [[ ${1:-} == short-first ]]; then
    out="$root/short-first"
    profile=(--short-first)
    lock=.local/teacher-vision.lock
fi
mkdir -p "$out/precision"
touch "$out/precision/enabled"
exec >>"$out/pipeline.log" 2>&1
if (( ${#profile[@]} )); then touch "$out/enabled"; fi
exec 8>"$out/pipeline.lock"
flock -n 8 || exit 0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONPATH=.local/vargoal/state_rl:experiments/maniskill_15s
source experiments/reserve_idle_gpu.sh
run_phase() (
    exec 9>"$lock"
    flock -n 9 || return 75
    exec 7>.local/teacher-gpu-admission.lock
    flock 7
    local idle=0 candidate
    while read -r candidate; do
        if flock -n ".local/teacher-${candidate}.lock" true; then idle=$((idle+1)); fi
    done < <(nvidia-smi --query-gpu=uuid,memory.used,utilization.gpu --format=csv,noheader,nounits |
        awk -F', *' '$1 ~ /^GPU-/ && $2 ~ /^[0-9]+$/ && $3 ~ /^[0-9]+$/ && $2 < 128 && $3 == 0 {print $1}')
    (( idle >= 3 )) || return 75
    reserve_idle_gpu || return 75
    exec 7>&-
    export CUDA_VISIBLE_DEVICES="$ICL_GPU_UUID"
    echo "$(date -Is) $1 reserved $CUDA_VISIBLE_DEVICES with $idle idle GPUs at admission"
    exec nice -n 15 .venv/bin/python -c '
import os, sys
from neil_camera_resources import cpu_pool, host_sample, pressure_level
level, why = pressure_level(host_sample())
if level != "normal":
    print("Waiting for host headroom", why, flush=True)
    sys.exit(75)
cpus = cpu_pool(os.environ["CUDA_VISIBLE_DEVICES"])
os.sched_setaffinity(0, cpus[2:4] if "--short-first" in sys.argv else cpus[:2])
os.execv(sys.executable, [sys.executable, "-u", "experiments/maniskill_15s/neil_camera_repair.py", *sys.argv[1:]])
' "$1" "${profile[@]}"
)
for phase in screen train score; do
    if [[ "$phase" == screen && -s "$root/selection.json" ]]; then continue; fi
    if [[ "$phase" == screen && ${#profile[@]} -gt 0 ]]; then
        while [[ ! -s "$root/selection.json" ]]; do sleep 10; done
        continue
    fi
    if [[ "$phase" == train && -s "$out/precision/selected.pt" ]] || [[ "$phase" == score && -s "$root/evaluation.json" ]]; then
        continue
    fi
    failures=0
    while true; do
        result=0
        run_phase "$phase" || result=$?
        if (( result == 0 )); then break; fi
        if (( result != 75 )); then
            failures=$((failures + 1))
            echo "$(date -Is) $phase exited $result, attempt $failures"
            if (( failures >= 3 )); then exit "$result"; fi
        fi
        sleep 30
    done
done
if [[ -s "$root/evaluation.json" ]]; then
    echo "$(date -Is) Independent camera PPO scoring complete"
else
    echo "$(date -Is) Final validation will run when both profiles have finished"
fi

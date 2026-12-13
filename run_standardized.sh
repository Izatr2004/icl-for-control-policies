#!/usr/bin/env bash
# Reproduce the full-episode benchmark from a fresh, dedicated checkout.
set -euo pipefail
umask 077
if [[ -n "${RUN_B_TEACHER:-}" && "$RUN_B_TEACHER" != /* ]]; then
    export RUN_B_TEACHER="$PWD/$RUN_B_TEACHER"
fi
cd "$(dirname "$0")"
src=experiments/maniskill_15s
study="$src/standardized"
snapshot=snapshots/pusht-20261213
export PYTHONPATH="$src/context_curve:$src:experiments:experiments/mujoco_push_t:.local/vargoal/state_rl:.local/vargoal/state_bc"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONUNBUFFERED=1
export MPLCONFIGDIR="$PWD/runs/standardized/mpl"
mkdir -p .local "$MPLCONFIGDIR"
exec 9>.local/jimmy-run-b.lock
flock -n 9 || { echo 'A Run B worker is active in this checkout.' >&2; exit 1; }
py=.venv/bin/python
report() {
    "$py" "$study/export.py"
    "$py" "$study/analysis.py" --data runs/standardized/release --out runs/standardized/report --plots
}
case "${1:-help}" in
    setup) PUSHT_CUDA="${PUSHT_CUDA:-cu128}" bash "$snapshot/setup.sh" ;;
    prepare)
        "$py" "$snapshot/restore.py" --mode run-b
        "$py" "$study/restore_training.py"
        "$py" "$src/context_curve/run_jimmy.py" --prepare-only
        ;;
    run)
        : "${CUDA_VISIBLE_DEVICES:?Set CUDA_VISIBLE_DEVICES to one allocated GPU ID}"
        [[ "$CUDA_VISIBLE_DEVICES" != *,* ]] || { echo 'This launcher uses one GPU.' >&2; exit 2; }
        "$py" -c 'import torch; assert torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported()'
        for mode in training clips approach approach_extra; do
            "$py" "$src/context_curve/fair_data.py" jimmy-15s-b "$mode" 0 1
        done
        for seed in 11 29 47; do
            for source in jimmy-15s-b camera script; do
                "$py" "$study/experiment.py" train "$source" "$seed"
                for split in id q4; do
                    "$py" "$study/experiment.py" validate "$source" "$seed" "$split"
                    "$py" "$study/experiment.py" evaluate "$source" "$seed" "$split"
                done
            done
        done
        report
        ;;
    report) report ;;
    help|-h|--help) echo 'Usage: bash run_standardized.sh setup|prepare|run|report' ;;
    *) echo 'Unknown stage. See bash run_standardized.sh --help' >&2; exit 2 ;;
esac

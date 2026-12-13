#!/usr/bin/env bash
# On a login node use --prepare-only. Inside an allocation, the default resumes to completion.
set -euo pipefail
umask 077
if [[ -n "${RUN_B_TEACHER:-}" && "$RUN_B_TEACHER" != /* ]]; then
    export RUN_B_TEACHER="$PWD/$RUN_B_TEACHER"
fi
cd "$(dirname "$0")"
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
    echo 'Usage: bash run_jimmy.sh [--prepare-only | --report-only] [--gpus 1|2|3]'
    echo 'Set RUN_B_TEACHER to the original teacher_15s_B_anneal_ckpt631.pt file if outside ~/Downloads/.'
    exit 0
fi
snapshot=snapshots/pusht-20261213
mkdir -p .local
exec 9>.local/jimmy-run-b.lock
flock -n 9 || { echo 'Another Run B launcher is active in this checkout.' >&2; exit 1; }
name=teacher_15s_B_anneal_ckpt631.pt
if [[ ! -f runs/maniskill-fair-curve20/jimmy-15s-b/teacher.json ]]; then
    if [[ -z "${RUN_B_TEACHER:-}" ]]; then
        for candidate in ".local/teacher-inputs/$name" "$HOME/Downloads/$name" "$name"; do
            if [[ -f "$candidate" ]]; then export RUN_B_TEACHER="$candidate"; break; fi
        done
    fi
    if [[ ! -f "${RUN_B_TEACHER:-}" ]]; then
        echo "Provide Jimmy's shared $name in ~/Downloads/ or set RUN_B_TEACHER to its path." >&2
        exit 2
    fi
fi
if ! .venv/bin/python -c 'import importlib.metadata as m, sys; sys.exit(sys.version_info[:2] != (3, 11) or any(m.version(k)!=v for k,v in {"torch":"2.6.0+cu124","mani_skill":"3.0.1","sapien":"3.0.3","transformers":"4.49.0"}.items()))' 2>/dev/null; then
    if ! command -v "${ICL_UV:-uv}" >/dev/null; then
        if [[ ! -x .local/uv/bin/uv ]]; then
            python3 -m venv .local/uv
            .local/uv/bin/python -m pip install --disable-pip-version-check uv==0.9.11
        fi
        export ICL_UV="$PWD/.local/uv/bin/uv"
    fi
    bash "$snapshot/setup.sh"
fi
.venv/bin/python "$snapshot/restore.py" --mode run-b
exec bash experiments/maniskill_15s/context_curve/worker.sh run_jimmy "$@"

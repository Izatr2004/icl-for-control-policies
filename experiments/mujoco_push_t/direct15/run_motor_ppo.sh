#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
src=experiments/mujoco_push_t
mode=${1:?choose state or camera}
[[ "$mode" == state || "$mode" == camera ]] || exit 2
variant=${2:-world}
if [[ "$mode" == state && ( "$variant" == precision || "$variant" == rotation || "$variant" == rotation-restarts || "$variant" == achieved-motion ) ]]; then
    out="runs/mujoco-pusht/direct15/ppo-repair/state-$variant"
    mkdir -p "$out" runs/mujoco-pusht/direct15/direct-teachers-v2
    export PYTHONPATH="$src:$src/shared_xy:$src/direct15"
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
    export CUDA_VISIBLE_DEVICES='' MUJOCO_GL=glfw PYTHONUNBUFFERED=1
    options=()
    if [[ "$variant" == rotation ]]; then options+=(--rotation); fi
    if [[ "$variant" == rotation-restarts ]]; then options+=(--restarts-from "${3:?supply the evaluated rotation checkpoint}"); fi
    if [[ "$variant" == achieved-motion ]]; then
        options+=(--motion-from "${3:?supply the PPO checkpoint that produced the motion catalog}")
        if [[ "${4:-}" == after-current ]]; then options+=(--skip-if-parent-qualified); fi
    fi
    exec nice -n 19 .local/mujoco-oc/venv/bin/python -u "$src/direct15/train_precision_ppo.py" "${options[@]}" >>"$out/train.log" 2>&1
fi
[[ "$variant" == world || "$variant" == relative || "$variant" == contact || "$variant" == curriculum ]] || exit 2
suffix=""
options=()
if [[ "$variant" != world ]]; then
    suffix="-$variant"
    options=("--$variant")
fi
out="runs/mujoco-pusht/direct15/ppo-repair/$mode$suffix"
mkdir -p "$out"
exec >>"$out/train.log" 2>&1
if [[ "$variant" == curriculum ]]; then
    export PYTHONPATH="$src:$src/shared_xy:$src/direct15"
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
    export PYTHONUNBUFFERED=1
    export CUDA_VISIBLE_DEVICES="" MUJOCO_GL=glfw
    py=.local/mujoco-oc/venv/bin/python
    nice -n 19 "$py" "$src/direct15/train_curriculum_ppo.py" "$mode" --handoff
    if [[ "$mode" == camera ]]; then
        exec bash "$src/direct15/run_camera_ppo.sh" motor-curriculum
    fi
    exec 8>runs/mujoco-pusht/direct15/direct-teachers-v2/state-supervisor.lock
    flock 8
    exec nice -n 19 "$py" -u "$src/direct15/train_curriculum_ppo.py" state
fi
if [[ "$mode" == camera ]]; then
    if [[ "$variant" != world ]]; then
        previous=world
        original=runs/mujoco-pusht/direct15/ppo-repair/camera
        if [[ "$variant" == contact ]]; then previous=relative; original+=-relative; fi
        mkdir -p "$original"
        touch "$original/request-$variant"
        while [[ ! -f "$original/done.json" ]]; do
            if [[ "$previous" == world ]]; then
                bash "$src/direct15/run_camera_ppo.sh" motor
            else
                bash "$src/direct15/run_motor_ppo.sh" camera relative
            fi
            if [[ ! -f "$original/done.json" ]]; then sleep 5; fi
        done
        if [[ -f "$original/selection.json" ]]; then exit 0; fi
    fi
    exec bash "$src/direct15/run_camera_ppo.sh" "motor$suffix"
fi
mkdir -p runs/mujoco-pusht/direct15/direct-teachers-v2
exec 8>runs/mujoco-pusht/direct15/direct-teachers-v2/state-supervisor.lock
flock -n 8 || exit 75
export PYTHONPATH="$src:$src/shared_xy:$src/direct15"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="" MUJOCO_GL=glfw PYTHONUNBUFFERED=1
if [[ "$variant" != world && ! -f runs/mujoco-pusht/direct15/ppo-repair/state/candidate-9600.zip ]]; then
    original=runs/mujoco-pusht/direct15/ppo-repair/state
    mkdir -p "$original"
    touch "$original/request-relative"
    nice -n 19 .local/mujoco-oc/venv/bin/python -u "$src/direct15/train_motor_ppo.py" state
    if [[ -f "$original/selection.json" ]]; then exit 0; fi
fi
if [[ "$variant" == contact && ! -f runs/mujoco-pusht/direct15/ppo-repair/state-relative/candidate-24000.zip ]]; then
    original=runs/mujoco-pusht/direct15/ppo-repair/state-relative
    mkdir -p "$original"
    touch "$original/request-contact"
    nice -n 19 .local/mujoco-oc/venv/bin/python -u "$src/direct15/train_motor_ppo.py" state --relative
    if [[ -f "$original/selection.json" ]]; then exit 0; fi
fi
exec nice -n 19 .local/mujoco-oc/venv/bin/python -u "$src/direct15/train_motor_ppo.py" state "${options[@]}"

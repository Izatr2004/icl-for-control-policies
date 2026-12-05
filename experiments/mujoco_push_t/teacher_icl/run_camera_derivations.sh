#!/usr/bin/env bash
# One recoverable worker per role. Existing groups and stage markers are authoritative.
set -euo pipefail
cd "$(dirname "$0")/../../.."
role=${1:?Choose replay, events, events-spare or matched}
case "$role" in replay|events|events-spare|matched) ;; *) exit 2 ;; esac
root=runs/mujoco-pusht/teacher-icl
src=experiments/mujoco_push_t
entry="$src/teacher_icl"
mkdir -p "$root/workers"
exec 8>"$root/workers/$role.lock"
flock -n 8 || exit 0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES='' MUJOCO_GL=glfw PYTHONUNBUFFERED=1
export PYTHONPATH="experiments:$src:$src/shared_xy:$src/repair26:$entry"
case "$role" in
    replay)
        exec nice -n 15 .local/mujoco-oc/venv/bin/python -u "$entry/paired_state_view.py" ;;
    events)
        exec nice -n 15 .local/mujoco-oc/venv/bin/python -u "$entry/camera_stroke_data.py" camera-ppo camera-bc --watch ;;
    events-spare)
        exec nice -n 19 .local/mujoco-oc/venv/bin/python -u "$entry/camera_stroke_data.py" camera-bc camera-ppo --watch --opportunistic ;;
esac
while :; do
    complete=0
    for source in camera-ppo camera-bc; do
        output="$root/student/$source/matched"
        if [[ -f "$output/test-in-summary.json" && -f "$output/test-q4-summary.json" ]]; then
            complete=$((complete+1))
            continue
        fi
        [[ -f "$root/paired-state/$source/complete" ]] || continue
        if [[ ! -s "$output/trained.json" ]]; then
            nice -n 15 .venv/bin/python -u "$entry/state_student.py" train "$source" matched
        fi
        if [[ ! -s "$output/selection.json" ]]; then
            nice -n 15 .venv/bin/python -u "$entry/state_student.py" select "$source" matched
        fi
        nice -n 15 .venv/bin/python -u "$entry/state_student.py" test "$source" matched
    done
    ((complete == 2)) && exit 0
    sleep 8
done

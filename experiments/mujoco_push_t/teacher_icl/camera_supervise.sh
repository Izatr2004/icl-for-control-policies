#!/usr/bin/env bash
# One tmux window per role; wait out any previous collection or study process.
set -euo pipefail
cd "$(dirname "$0")/../../.."
base=runs/mujoco-pusht/teacher-icl
src=experiments/mujoco_push_t/teacher_icl
role=${1:?camera-ppo-data, camera-bc-data, spare, camera-ppo-full, or camera-bc-full}
case "$role" in
  camera-ppo-data|camera-bc-data)
    teacher=${role%-data}; folder="$base/data/$teacher"; lock="$folder/scheduler.lock"
    flags=("$folder/complete-24"); command=(bash "$src/camera_collect.sh" "$teacher" 24) ;;
  spare)
    folder="$base/data"; lock="$folder/spare-cpu.lock"
    flags=("$folder/camera-ppo/complete-24" "$folder/camera-bc/complete-24")
    command=(bash "$src/camera_spare_cpu.sh") ;;
  camera-ppo-full|camera-bc-full)
    teacher=${role%-full}; folder="$base/students/$teacher/full"; lock="$folder/scheduler.lock"
    flags=("$folder/test-q4-12perq-rollouts.done"); command=(bash "$src/camera_study.sh" "$teacher" full) ;;
  *) exit 2 ;;
esac
mkdir -p "$folder"
log="$folder/$role-supervisor.log"
while true; do
    flock "$lock" true
    complete=true
    for flag in "${flags[@]}"; do [[ -f "$flag" ]] || complete=false; done
    if [[ "$complete" == true ]]; then exit 0; fi
    date -u "+%FT%TZ starting $role" >>"$log"
    status=0
    "${command[@]}" >>"$log" 2>&1 || status=$?
    date -u "+%FT%TZ $role exited $status" >>"$log"
    sleep 15
done

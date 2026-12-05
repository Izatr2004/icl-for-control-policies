#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
mode=${1:?software or hardware}
case "$mode" in
    hardware) block=120 ;;
    software) block=4 ;;
    *) exit 2 ;;
esac
out=runs/mujoco-pusht/direct15/demos-rgb-direct-bc
mkdir -p "$out"
exec 8>"$out/collector-$mode.lock"
flock -n 8 || exit 0
while [[ ! -f "$out/complete-256-4" ]]; do
    rc=0
    ICL_BC_RENDER_ONLY="$mode" bash experiments/mujoco_push_t/direct15/render_direct_bc.sh bc_data.py --block "$block" || rc=$?
    [[ $rc == 0 || $rc == 75 ]] || exit "$rc"
    sleep 2
done

#!/usr/bin/env bash
# Keep the guarded scheduler attached to a persistent session. Work already
# committed to disk is skipped on restart. A user can stop this with tmux.
set -eu
cd "$(dirname "$0")/../../.."
root=runs/maniskill-continuous-approach
mkdir -p "$root"
exec >>"$root/watchdog.log" 2>&1
retries=0
while [[ ! -f "$root/done/report" ]]; do
    flock -x "$root/scheduler.lock" true
    [[ ! -f "$root/done/report" ]] || break
    date -u
    if ! bash experiments/maniskill_15s/context_curve/worker.sh approach_run; then
        retries=$((retries+1))
        if ((retries >= 3)); then
            echo "Scheduler failed repeatedly. See individual job logs."
            exit 1
        fi
    fi
    if [[ ! -f "$root/done/report" ]]; then
        sleep 30
    fi
done
echo "Continuous demonstration report complete."

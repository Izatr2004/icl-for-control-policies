#!/usr/bin/env bash
# Both teachers use one queue. An accepted original supersedes the reproduction.
set -eu
cd "$(dirname "$0")/../../.."
root=runs/maniskill-fair-curve20
mkdir -p "$root/logs"
exec >>"$root/logs/run-b-watchdog.log" 2>&1
for attempt in 1 2 3; do
    flock -x "$root/scheduler.lock" true
    date -u
    if bash experiments/maniskill_15s/context_curve/worker.sh fair_run --with-jimmy-15s --reproduce; then
        [[ -f "$root/done/report-jimmy-15s-b" ]] && exit 0
    fi
    sleep 30
done
echo "Watchdog retries exhausted. Inspect the stage logs."
exit 1

#!/usr/bin/env bash
# Evaluate only the frozen Run B students. Use the same environment as run_jimmy.sh.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
dest=runs/run-b-clock
base=runs/maniskill-fair-curve20
case "${1:-run}" in
    run) entry=clock_eval; args=(run) ;;
    checks) entry=clock_checks; args=(); export CUDA_VISIBLE_DEVICES="" ;;
    report) entry=clock_report; args=(); export CUDA_VISIBLE_DEVICES="" ;;
    *) echo "Usage: bash run_clock.sh [run|checks|report]" >&2; exit 2 ;;
esac
test -f "$base/jimmy-15s-b/standardized_and_continuous.zip" || {
    echo "Complete Run B in this checkout first. See snapshots/pusht-20261213/RUN_B.md" >&2
    exit 1
}
mkdir -p .local "$dest"
exec 9>.local/jimmy-run-b.lock
flock -n 9 || { echo "Run B is active" >&2; exit 1; }
exec 8>"$dest/job.lock"
flock -n 8 || { echo "Clock evaluation is active" >&2; exit 1; }
if [[ ! -f "$dest/frozen.sha256" ]]; then
    sha256sum "$base"/models/{jimmy-15s-b,camera,script}/seed-{11,29,47}/final.pt > "$dest/frozen.sha256.tmp"
    mv "$dest/frozen.sha256.tmp" "$dest/frozen.sha256"
fi
sha256sum -c --quiet "$dest/frozen.sha256"
bash experiments/maniskill_15s/context_curve/worker.sh "$entry" "${args[@]}"
sha256sum -c --quiet "$dest/frozen.sha256"

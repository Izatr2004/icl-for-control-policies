#!/usr/bin/env bash
# Reuse the numeric collector's CPU slot after the 448 seed-matched episodes are ready.
set -euo pipefail
cd "$(dirname "$0")/../../.."
out=runs/mujoco-pusht/four-teachers-15s
exec 6>"$out/spare-render.lock"
flock -n 6 || exit 0
while [[ ! -f "$out/data/complete" ]]; do sleep 10; done
export ICL_RENDER_LOCK=render-spare
exec bash experiments/mujoco_push_t/paired15/cpu.sh demos render --limit 448 --quadrants 4 3 2 1

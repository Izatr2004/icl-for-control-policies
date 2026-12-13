#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
mani=.venv/bin/python
oc=.local/mujoco-oc/venv/bin/python
entry=experiments/maniskill_15s/ocbench_script.py
case ${1:-} in
    compare-state-ppo)
        shift
        entry=experiments/maniskill_15s/compare_script_state_ppo.py ;;
    find-state-checkpoints)
        shift
        entry=experiments/maniskill_15s/find_state_checkpoints.py ;;
esac
mani_lib=$("$mani" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
oc_lib=$("$oc" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
# Prefer ManiSkill's native dependencies. The second installation supplies the
# pinned OCBench primitive and Shapely for geometric planning.
export PYTHONPATH=".local/vargoal/state_rl:experiments/mujoco_push_t:$mani_lib:$oc_lib"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""
for arg in "$@"; do
    if [[ "$entry" == */ocbench_script.py && "$arg" == --rgb ]]; then
        exec 9>.local/teacher-training.lock
        flock 9
        source experiments/reserve_idle_gpu.sh
        until reserve_idle_gpu; do sleep 30; done
        export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$ICL_GPU_UUID"
    fi
done
exec 8>.local/teacher-numerical-cpu.lock
while :; do
    flock 8
    if "$mani" -c 'import os,sys; sys.exit(os.getloadavg()[0] >= .625*len(os.sched_getaffinity(0)))'; then break; fi
    flock -u 8
    sleep 30
done
cpu=$("$mani" -c 'import os; print(min(os.sched_getaffinity(0)))')
exec nice -n 19 taskset -c "$cpu" "$mani" "$entry" "$@"

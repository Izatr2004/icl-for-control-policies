#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
src=experiments/mujoco_push_t
export PYTHONPATH="$src:$src/shared_xy:$src/repair26:$src/teacher_icl"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl CUDA_VISIBLE_DEVICES=''
py=.local/mujoco-oc/venv/bin/python
root=runs/mujoco-pusht/direct15/direct-teachers-v2
out="$root/camera-optics-development"
mkdir -p "$out"
exec 8>"$out/study.lock"
flock -n 8 || exit 0
until [[ -e "$out/comparison.json" ]]; do
    kind=$(nice -n 19 "$py" "$src/direct15/bc_camera_optics.py" next)
    case "$kind" in
        wait) [[ ! -e "$root/bc-camera/selection.json" ]] || exit 0; sleep 30 ;;
        done) nice -n 19 "$py" "$src/direct15/bc_camera_optics.py" summarize ;;
        *) rc=0; backend=hardware; bus="$kind"
           if [[ $kind == software ]]; then backend=software; bus=""; fi
           ICL_BC_REQUIRED_BUS="$bus" ICL_BC_RENDER_ONLY="$backend" bash "$src/direct15/render_direct_bc.sh" bc_camera_optics.py score --block 2 || rc=$?
           [[ $rc == 0 || $rc == 75 ]] || exit "$rc"; sleep 8 ;;
    esac
done

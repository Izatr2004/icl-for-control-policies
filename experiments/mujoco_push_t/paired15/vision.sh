#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
s=experiments/mujoco_push_t/paired15
out=runs/mujoco-pusht/four-teachers-15s
source experiments/reserve_idle_gpu.sh
slot=.local/teacher-training.lock
if [[ ${ICL_SECOND_GPU:-0} == 1 ]]; then slot=.local/teacher-vision.lock; fi
run() { bash "$s/cpu.sh" "$@"; }
# Start camera PPO and prepare the paired BC pilot on the CPU while the GPU is busy.
render_pilot() {
    while (( $(find "$out/rgb/train" -type f -name '*.npz' 2>/dev/null | wc -l) < 8 )); do
        run demos render --limit 4 || return 1
        sleep 1
    done
}
if [[ ! -s "$out/ppo-camera/step-256.zip" ]]; then
    run policies ppo camera --limit 256 >>"$out/ppo-camera.log" 2>&1 & ppo_pid=$!
    render_pilot >>"$out/render.log" 2>&1 & render_pid=$!
    result=0
    wait "$ppo_pid" || result=1
    wait "$render_pid" || result=1
    # A host without software EGL can still train with the reserved hardware renderer.
    if ((result)); then echo "Software pilot unavailable; continuing with a reserved GPU."; fi
fi
# Queue fairly alongside the existing ManiSkill launcher, releasing after every block.
while [[ ( ! -f "$out/ppo-camera/evaluation.json" && ! -f "$out/ppo-camera/stopped" ) || ! -f "$out/bc-camera/evaluation.json" ]]; do
    (
        exec 9>"$slot"
        flock 9
        for attempt in 1 2 3 4 5; do
            if reserve_idle_gpu; then break; fi
            sleep 3
        done
        [[ -n ${ICL_GPU_BUS:-} ]] || exit 0
        gpu_bus=$ICL_GPU_BUS
        export CUDA_DEVICE_ORDER=PCI_BUS_ID __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
        unset LIBGL_ALWAYS_SOFTWARE CUDA_VISIBLE_DEVICES
        export ICL_EGL_GPU="$gpu_bus"
        MUJOCO_EGL_DEVICE_ID=$(.local/mujoco-oc/venv/bin/python "$s/egl_device.py" "$gpu_bus")
        export MUJOCO_EGL_DEVICE_ID
        echo "$(date -Is) reserved PCI $gpu_bus EGL $MUJOCO_EGL_DEVICE_ID"
        pids=()
        if [[ ! -f "$out/ppo-camera/complete" ]]; then
            run policies ppo camera --limit 32768 >>"$out/ppo-camera.log" 2>&1 & pids+=($!)
        elif [[ ! -f "$out/ppo-camera/evaluation.json" ]]; then
            run policies eval camera --algo ppo >>"$out/ppo-camera-eval.log" 2>&1 & pids+=($!)
        fi
        if [[ ! -f "$out/bc-camera/complete" ]]; then
            run demos render --limit 100 >>"$out/render.log" 2>&1 & pids+=($!)
        elif [[ ! -f "$out/bc-camera/evaluation.json" ]]; then
            run policies eval camera --algo bc >>"$out/bc-camera-eval.log" 2>&1 & pids+=($!)
        fi
        result=0
        for pid in "${pids[@]}"; do wait "$pid" || result=1; done
        exit "$result"
    )
    sleep 5
done

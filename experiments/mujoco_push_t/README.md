# OCBench MuJoCo Push-T

This experiment subclasses OCBench's MuJoCo manipulation environment.
It uses OCBench's UR5e and Robotiq controller with a fixed stick added
to the gripper. The action remains six normalized arm deltas plus one
gripper delta. It runs at 50 Hz for 250 control steps. The arm and T
start are randomized, targets vary over four quadrants, and target
orientation stays fixed. The environment scores 90% footprint overlap.

State policies receive MuJoCo qpos, qvel, actuator state, and two goal
coordinates. Camera policies receive overhead RGB, robot proprioception,
and those same goal coordinates. The target marker is hidden in stored
RGB. Use `PushT(goal_visible=False)` to omit explicit goal coordinates
for hidden-goal experiments. The goal remains available to the scripted
oracle and to evaluation.

The scripted collector uses OCBench's native Hermite motion primitive,
waypoint gates, and inverse kinematics. It scores candidate pushes by
predicted planar translation and rotation, then uses predicted footprint
overlap near the goal. A final waypoint gate gives the stick time to reach
the requested push endpoint before the next stroke. It varies speed,
approach, and wrist angle across
episodes. The scripted data is independent of PPO.

## Local commands

Run from the ICL repository root. The setup uses `uv`. On this host the
bootstrap binary is `.local/bootstrap/bin/uv`.

```bash
ICL_UV=.local/bootstrap/bin/uv bash experiments/mujoco_push_t/setup.sh
export MUJOCO_GL=egl OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
py=.local/mujoco-oc/venv/bin/python
src=experiments/mujoco_push_t

# Same actions and starts for both observation modalities.
"$py" "$src/collect.py" data/mujoco-pusht/scripted-train --episodes 25 --seed 11001 --rgb
"$py" "$src/collect.py" data/mujoco-pusht/scripted-val --episodes 10 --seed 21001 --rgb

# Successful finishes are used by default. Run on each observation mode.
for mode in state camera; do
    "$py" "$src/train.py" bc "runs/mujoco-pusht/bc-$mode" --modality "$mode" \
        --train-data data/mujoco-pusht/scripted-train --validation-data data/mujoco-pusht/scripted-val
    "$py" "$src/train.py" ppo "runs/mujoco-pusht/ppo-$mode" --modality "$mode" --checkpoint-every 50000
    "$py" "$src/train.py" eval "runs/mujoco-pusht/eval-bc-$mode" \
        "runs/mujoco-pusht/bc-$mode/best.pt" --modality "$mode" --seed 31001
    "$py" "$src/train.py" eval "runs/mujoco-pusht/eval-ppo-$mode" \
        "runs/mujoco-pusht/ppo-$mode/ppo.zip" --modality "$mode" --seed 31001
done
```

Pass `--checkpoint PATH/ppo.zip` to the collector to generate paired
demonstrations from a PPO teacher. Use one state PPO teacher and the very
same paired episode files for the state versus RGB comparison. Choose
training and evaluation goals before collecting a full hidden-goal dataset.

The trainers use CPU PyTorch. RGB collection and camera-policy execution
require a MuJoCo renderer. This port uses OCBench's CPU MuJoCo backend.

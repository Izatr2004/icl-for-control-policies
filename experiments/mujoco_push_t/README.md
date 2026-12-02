# OCBench MuJoCo Push-T

This experiment subclasses OCBench's MuJoCo manipulation environment.
It uses OCBench's UR5e and Robotiq controller with a fixed stick added
to the gripper. The action remains six normalized arm deltas plus one
gripper delta. The standard environment and scripted collector run at
50 Hz for up to 750 control steps (15 simulated seconds). The arm and T
start are randomized, targets vary over four quadrants, and target
orientation stays fixed. The environment scores 90% footprint overlap.

State policies receive MuJoCo qpos, qvel, actuator state, and two goal
coordinates. Camera policies receive overhead RGB, robot proprioception,
and those same goal coordinates. The target marker is hidden in stored
RGB. Use `PushT(goal_visible=False)` to omit explicit goal coordinates
for hidden-goal experiments. The goal remains available to the scripted
oracle and to evaluation.

The default scripted teacher in `scripted.py` uses a planar pushing model
to choose a contact on the T. It compares a single stroke with a pair of
strokes, including the time needed to move the stick to another face.
OCBench's Hermite motion primitive and inverse kinematics execute the
approach. During contact, the controller reads the current T pose at
50 Hz. It adjusts where it pushes along the face when the observed rotation
per meter differs from the model, replans if progress stalls, and withdraws
when the block reaches or is coasting into the goal. All predictions use
geometry and recent motion. Only the executed action advances MuJoCo.

Seeds control approach curvature, speed, contact height, and wrist yaw.
Human-likeness has not been measured. The demonstrations use the script
independently of PPO. Use `--controller waypoint` to reproduce the earlier
controller. Both variants share the same task, action space, rollout
length, and scoring. The manifest records the controller used.
Pass `--trace` to record stick and block poses, contacts, planning phases,
waypoints, and predicted block motion alongside each trajectory.

On two matched batches of 100 fresh starts, the feedback controller reached
90% overlap in 153/200 episodes and finished above threshold in 139/200.
The waypoint controller reached it in 28/200 and finished in 26/200.
Feedback finishes by goal quadrant were 38/50, 27/50, 36/50, and 38/50.
Each batch used `--episodes 25` per quadrant and the original five-second
horizon (reproducible with `--horizon 250`). At 15 seconds, the same
feedback script reached and finished at the target in 191/200 episodes.
Finishes by quadrant were 49/50, 47/50, 48/50, and 47/50. The first 250
steps reproduced the five-second rollouts exactly. The base seeds were
116401 and 198701. Reserve these batches for evaluation when collecting
scripted demonstrations for BC.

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

## PPO contact-exploration repair

The original state PPO checkpoint rarely contacted the T. The repair
warm-starts the PPO actor on successful scripted actions, then gradually
reduces the share of resets drawn from demonstration states to zero.
The repair uses progress in block pose and 3D reach distance as training
signals. The original repair experiment used seven joint commands,
randomized resets, a 250-step horizon, and a 90% overlap threshold.
Camera training renders the same demonstration states and uses only RGB,
proprioception, and the goal vector as policy inputs.

```bash
"$py" "$src/repair_ppo.py" runs/mujoco-pusht/ppo-repair/state --modality state
"$py" "$src/train.py" eval runs/mujoco-pusht/ppo-repair/state/eval \
    runs/mujoco-pusht/ppo-repair/state/ppo.zip --modality state --seed 31001

"$py" "$src/repair_ppo.py" runs/mujoco-pusht/ppo-repair/camera --modality camera
"$py" "$src/train.py" eval runs/mujoco-pusht/ppo-repair/camera/eval \
    runs/mujoco-pusht/ppo-repair/camera/ppo.zip --modality camera --seed 31001
```

## Cartesian PPO pilot

`cartesian_ppo.py` trains PPO from scratch with one stick target for every
five 50 Hz joint commands. The action selects horizontal displacement and
stick height. The OCBench IK controller executes it. The state pilot
uses eight features derived from the current stick, T, and goal. Training
rewards progress toward contact and target alignment. The original pilot
evaluated 50 decisions (250 control steps). The 15-second default allows
150 decisions and uses the same overlap test.

```bash
"$py" "$src/cartesian_ppo.py" train runs/mujoco-pusht/cartesian/state
"$py" "$src/cartesian_ppo.py" eval runs/mujoco-pusht/cartesian/state/eval \
    --checkpoint runs/mujoco-pusht/cartesian/state/ppo.zip --seed 31001
```

## ManiSkill-matched state PPO

`maniskill_port.py` ports the seed-21 variable-goal state baseline.
The observation concatenates six joint positions, six velocities, TCP
position and quaternion, goal XYZ, and T position and quaternion (29
floats). Six normalized actions command relative joint targets over
±0.1 rad. The gripper holds a fixed setpoint. Control runs at 20 Hz and
MuJoCo physics at 100 Hz. The 100-step episode lasts five seconds.

The workspace translates the ManiSkill x coordinates by 0.596 m. A
600-pose UR5e IK library supplies table-height starts. As in the reference,
joint noise is applied after selecting a tip at least 15 cm from the T.
Goal offsets, initial yaw, T dimensions, nominal mass (0.8 kg), the
8–30 cm start distance, pose-based normalized reward, and 90% footprint
threshold follow the reference. This port measures polygon intersection
directly. MuJoCo contact parameters and UR5e actuator gains are
simulator- and robot-specific.

The SB3 trainer batches 256 independent simulation states in one CPU
process. It collects 100 steps per state, uses 32 minibatches and eight
epochs, and trains separate three-layer, 256-unit tanh actor and critic
networks. The 1,953 updates yield 49,996,800 transitions, matching the
reference runner's integer update budget. Success resets individual
training slots with value bootstrapping. Evaluation runs all 100 steps.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl
out=runs/mujoco-pusht/maniskill-port-seed21
nice -n 15 "$py" "$src/maniskill_port.py" train "$out"
nice -n 15 "$py" "$src/maniskill_port.py" select "$out"
```

Training resumes model and optimizer state from `latest.zip` with new
rollout starts. Selection ranks the last ten checkpoints by worst-quadrant
validation success-once, then mean success-once and checkpoint recency.
The selected policy is tested on 100 fresh starts in each quadrant.
`selection.json` records both reach and finish counts.

## Parallel GPU continuation

`warp_ppo.py` loads the CPU state PPO checkpoint and its optimizer, runs
256 MuJoCo Warp worlds on one CUDA device, and updates the policy on
the same GPU. The CPU constructs reset states from the UR5e arm library
and computes polygon overlaps. The GPU runner uses 100-step rollouts,
100 Hz physics, the same normalized pose reward, and per-world resets
with terminal observations for bootstrapping.

On Clifford the isolated setup uses mujoco-warp 4.0.1, NVIDIA Warp
1.19.0+cu12 and CUDA-enabled PyTorch 2.6.0. With those dependencies loaded
and a single idle GPU selected, run:

```bash
out=runs/mujoco-pusht/warp-port
"$py" "$src/warp_ppo.py" probe "$out"
"$py" "$src/warp_ppo.py" train "$out" --checkpoint runs/mujoco-pusht/maniskill-port-seed21/latest.zip
"$py" "$src/warp_ppo.py" select "$out"
```

The probe compares a seeded GPU reset and a zero-action step with CPU
MuJoCo. The final validation and test rollouts use the CPU evaluator
for comparability with the baseline. The training log reports throughput
including PPO updates after each checkpoint.

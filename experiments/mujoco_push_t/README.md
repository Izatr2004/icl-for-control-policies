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
MuJoCo physics at 100 Hz. An episode lasts 300 control steps (15 seconds).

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
reference runner's integer update budget. Training and evaluation both run to the 300-step deadline after a successful push.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl
out=runs/mujoco-pusht/maniskill-port-15s-seed21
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
out=runs/mujoco-pusht/warp-port-15s
"$py" "$src/warp_ppo.py" probe "$out"
"$py" "$src/warp_ppo.py" train "$out" --checkpoint runs/mujoco-pusht/maniskill-port-15s-seed21/latest.zip
"$py" "$src/warp_ppo.py" select "$out"
```

The probe compares a seeded GPU reset and a zero-action step with CPU
MuJoCo. The final validation and test rollouts use the CPU evaluator
for comparability with the baseline. The training log reports throughput
including PPO updates after each checkpoint.

## Shared Cartesian control and script-only ICL

The matched script and PPO comparison lives in `shared_xy/`. One decision
sets an absolute planar tip target for five 50 Hz control ticks. The gripper
and wrist yaw are fixed. Calibration compares a fixed 18 mm push height with
an additional 80 mm lift selectable by either policy. Each test runs 150
decisions (15 s). Selection uses 20 paired calibration starts. The independent
100-start test has 25 starts per quadrant and uses identical seeds for script,
state PPO and camera PPO. Reports count stick contact, movement over 2 cm,
90% overlap reached, and 90% overlap at the deadline.

Run from the ICL checkout:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MUJOCO_GL=glfw PYTHONPATH=experiments/mujoco_push_t:experiments/mujoco_push_t/paired15
py=.local/mujoco-oc/venv/bin/python
src=experiments/mujoco_push_t/shared_xy
nice -n 15 "$py" "$src/benchmark.py" select
nice -n 15 "$py" "$src/benchmark.py" test
bash "$src/run_ppo.sh"
```

PPO uses only rewards and resets on training success. Its starting settings
are learning rate 0.0003, 32 minibatches and eight epochs. Discount is
0.9801 per 10 Hz decision, equivalent to 0.99 at 20 Hz. State training uses
16 serially batched worlds on one low-priority CPU worker. Every evaluation
runs to the deadline. Camera PPO runs independently with four worlds, rendering one RGB frame
per 10 Hz decision. It uses an idle reserved GPU for rendering when available
and one low-priority CPU worker with software rendering otherwise. Each teacher
qualifies for early held-out evaluation at 28/40 validation finishes and
at least 32/40 starts each with contact and movement. Each modality has a ceiling of 50M decisions and saves resumable
checkpoints under `runs/mujoco-pusht/shared-xy-15s/`.

The progress-reward PPO comparison starts with
`bash experiments/mujoco_push_t/shared_xy/run_progress.sh`. It trains a fresh
state policy with the same seed, actions and PPO settings as the baseline. Each
decision earns the change in `-6 * distance_m + 0.5 * cos(yaw_error) + 2 * overlap`.
A decision ending at 90% overlap earns another 0.25, with an extra 5 at the
15-second deadline. The deadline ends the episode even if success occurred earlier.
The reward check scores parking, a frozen baseline PPO and the script on eight
paired starts. Only PPO rollouts enter training. Matched-step validation comparisons
and checkpoints live under `shared-xy-15s/progress-reward/`. Camera training with
this reward starts after state meets the existing finish, contact and movement
thresholds on two disjoint sets of 40 validation starts. Both camera variants
share the same renderer reservation and scheduler lock.

The state-only approach pilot adds 0.08 reward for each new centimeter of
clearance the stick closes before first contact with the T. Re-approaching
the same distance earns no extra credit. At contact, the remaining clearance
counts as closed, and approach credit ends for that episode. The placement
and deadline rewards continue throughout all 150 decisions. Run from the
same checkout and Python environment with
`nice -n 15 "$py" "$src/ppo.py" state --reward approach` using the CPU
thread limits above. The pilot stops after 80,000 decisions and writes the
matched comparison with both prior rewards under
`runs/mujoco-pusht/shared-xy-15s/approach-reward/state/`.

The state PPO one-push curriculum starts with the T aligned at the target yaw,
4–5 cm from its randomized goal, and the pusher behind it. Run
`nice -n 15 "$py" "$src/one_push.py"` with the same one-thread CPU environment.
The straight-push controller is evaluated separately and supplies no training
data. PPO uses the progress and deadline reward throughout. Each 80,000 decisions
the same checkpoint plays 40 stage starts and 40 standard randomized starts.
Advancement requires 32 finishes on the stage set and another 32 on a fresh
40-start set. Subsequent stages vary the pusher start, T yaw, displacement
direction, and finally the ordinary full-distance reset. Each stage gets up
to five training blocks by default. Results and resumable policies live under
`shared-xy-15s/one-push-ppo/`.

The independent transformer uses the original seven-command, 50 Hz feedback
script. One CPU collector takes saved successful demonstrations from
`four-teachers-15s/data` and generates two new successful episodes from
different starts at the same goal. It writes three-episode groups to
`runs/mujoco-pusht/script-icl-15s/data/`. Launch the collector and learner
in separate shells:

```bash
# With py, src and environment variables from above
nice -n 15 "$py" "$src/icl_data.py"
# From the repo root in the other shell
bash experiments/mujoco_push_t/shared_xy/run_icl.sh
```

The learner samples distinct support and query trajectories. Its 41-number
input excludes the goal coordinates. Two support demonstrations sampled every
fourth tick plus the current query use 753 tokens. Full training uses 240
Q1–Q3 goals, with 24 separate validation goals. Checkpoint selection uses
correct-context validation action error. Closed-loop tests run four fresh
starts per goal on 12 unseen Q1–Q3 goals and then 12 Q4 goals. Each uses
correct, same-quadrant wrong, and empty context on the same starts.

## Repaired state and camera teachers

The [contact-selection PPO experiments](repair26/README.md) include frozen weights, paired evaluation procedures, original direct-action baselines and the camera observation contract. All closed-loop comparisons run to the 15-second deadline.

## Distillation from separate frozen teachers

The model-assisted MuJoCo ICL experiment measures how much correct
demonstrations help the frozen student when its teacher uses contact planning
and a fixed stroke executor. State PPO, camera PPO, and their scripted-data BC
counterparts supply independent student training runs. Every teacher sees the
goal. Each student sees only the demonstrations and its own observable query
history. [Hidden-goal protocol and controls](teacher_icl/README.md)

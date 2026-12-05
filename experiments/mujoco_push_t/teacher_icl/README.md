# Frozen-teacher Push-T distillation

Within this model-assisted experiment, the primary outcome is the change in a **frozen student's** closed-loop
success when its demonstrations specify the query goal. A teacher finish
rate describes the source of the data. Every student trains on one source.
The PPO sources are the published, model-assisted state and camera teachers.
The BC sources imitate independently scripted pushing decisions with the
same deployment interface as the PPO teacher in each modality. The script
generates simulated demonstrations. A human-data experiment requires recordings
from human operators.

The teachers all delegate stroke planning and execution. The confirmed
stroke students also use the shared planner and executor. A direct-control
comparison requires separately qualified PPO and BC teachers that issue the
same per-step motor commands themselves, followed by direct-action students.

## Data and controls

All sources use the same 72 training goals in Q1–Q3, 12 validation goals
in Q1–Q3, 12 fresh in-distribution test goals, and 12 held-out Q4 goals.
Each goal has three randomized arm/block starts. Collection retains successes
and failures. The student receives observable motion and executed actions.
Only the teacher and the evaluation harness receive the target coordinates.
During training the two support episodes and supervised query episode are
distinct. Natural starts can carry some goal information due to the
environment's 8–30 cm block-to-target reset range.

Each test uses two demonstrations of the correct goal, two of a different
goal from the same quadrant and teacher, and an empty prompt. A supplementary
condition uses only the first correct demonstration to measure the 0→1→2
context-length curve on identical starts. Wrong goals
are assigned cyclically in index order within each quadrant. All four
conditions start the query from the same fresh seed, slot 3. Support uses
slots 0–1. A rollout lasts 15 seconds and executes 150 XY/lift commands.
A reach requires at least 90% overlap at any time. A finish requires at
least 90% at the deadline. Report correct-minus-empty and correct-minus-wrong
percentage points, the number of discordant paired outcomes, and the teacher
ceiling on identical starts. Keep in-distribution and Q4 results separate.

## Motor-action student

One demonstration contributes 25 observed state/action pairs, including
its first and last observed actions. The query includes four past observations
and previously executed actions plus the current observation. The maximum
prompt length with two demonstrations is 109 tokens. At rollout the student
executes its own predicted XY target and lift decision. The trained head
predicts XY relative to the observed tip and a lift logit. Training uses
XY squared error and binary cross-entropy for lift. There is no script or
teacher forward pass in the student's control loop.

The numerical student receives nine physical features derived from tip
position and movable-T pose. The camera student receives target-hidden RGB
and robot proprioception. Goal-relative features, rewards, the target marker,
and the teacher's internal observer state are excluded from student inputs.
The main numerical architecture uses twelve 256-wide GPT-2 layers. A compact
two-layer, 64-wide version is used for feasibility and matched-size comparisons.
The visual encoder and architecture must be specified when comparing modalities.
Choose checkpoints from four training quartiles by finishes, reaches and mean
peak overlap on six development starts. Evaluate the frozen selection on each
test split once.

For the paired modality comparison, replay the camera teacher's original issued
commands under the identical reset and save the movable-T and robot state in
a separate numerical dataset. Replay checks every proprioceptive observation,
the overlap trace, the finish and the command hash when available. The paired
numerical and visual motor students use the same teacher actions, goals,
demonstrations, update budget, two-layer backbone size and rollout seeds.
This isolates the observation representation with a modality-specific encoder.

## Diagnostics

The analytic goal baseline estimates the goal from the two final observed T
centers and drives the existing frozen teacher with that estimate. Its
true-goal condition measures the teacher's ceiling. Report it separately
from transformer policies. A separate hierarchical student can use the
same planner and stroke executor as the teachers. Its transformer must infer
the goal from the prompt, learn the teacher's contact choices, and run
without teacher weights or the true goal at evaluation. This changes the
student action representation and the resulting experiment must be labeled.

The stroke student reads up to two supports with a two-layer transformer.
It learns how to weight their final observed T centers and a small position
correction. It also predicts coefficients to score the candidate stroke
features. The position training target comes from a separate successful
query demonstration's final observation. Face labels and candidate scores
come from replayed decisions of the frozen teacher on training trajectories.
The deployed planner receives only the student's inferred goal. For the
camera version, a calibrated observer driven by RGB, proprioception and
previously applied commands supplies the student pose features. This is
the model-assisted visual variant. The visual motor student uses the
target-hidden pixels and proprioception directly.

Trajectory groups, checkpoints, per-start logs and paired reports are
written under `runs/mujoco-pusht/teacher-icl/`. A single training run uses
one CPU thread or one GPU acquired through the existing project slot and
idle-device checks. Numerical full training returns its slot every 250 updates.

The following commands reproduce the numerical PPO-source runs from the
checkout. Set `source_name=state-bc` to use the scripted-data BC teacher.
The state collector resumes by seed group and verifies the frozen teacher
checkpoint. The development and test stages reuse the saved selection.

```bash
source_name=state-ppo
entry=experiments/mujoco_push_t/teacher_icl
export PYTHONPATH=experiments:experiments/mujoco_push_t:experiments/mujoco_push_t/shared_xy:experiments/mujoco_push_t/repair26
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
.local/mujoco-oc/venv/bin/python "$entry/data.py" "$source_name"
bash "$entry/run_state.sh" "$source_name"
for stage in train select test; do
  .venv/bin/python "$entry/state_student.py" "$stage" "$source_name" matched
done
.venv/bin/python "$entry/stroke_student.py" "$source_name"
.local/mujoco-oc/venv/bin/python "$entry/goal_baseline.py" "$source_name"
.local/mujoco-oc/venv/bin/python "$entry/report.py"
```

The results table includes a student and split only after all four controls
have been scored on the same twelve query seeds. The separate 40-start
teacher table retains the original camera tracker's exceptions as failures
and reports the corrected camera tracker on those same seeds.

## Visual students

Each visual student reads the overhead RGB frame and 16 robot proprioceptive
measurements. Its trainable image encoder receives the 96×96 image after
uniform 4×4 area pooling. Normalization is fitted on training observations.
The goal marker is hidden in every frame. At deployment the student rejects
observation fields beyond RGB and proprioception. The teacher's tracker,
object pose, target coordinates and planner features are unavailable to it.
Moving the goal marker in a fixed scene produced identical sensor arrays.

The full visual backbone has two 64-wide layers and four attention heads.
It trains for 2,000 updates with batch size 16, then selects from four
checkpoints by 15-second finish count, reach count and mean peak overlap on
six paired validation starts. All four student controls use the same fresh
query reset per evaluation goal. They supply two correct demonstrations, two
wrong-goal demonstrations from within the quadrant, one correct demonstration
or zero demonstrations. A separate true-goal teacher rollout on each query
reset provides the source ceiling. The 500-update pilot selects by action
error and reports validation controls.

From the checkout with the existing MuJoCo and transformer environments:

```bash
bash experiments/mujoco_push_t/teacher_icl/camera_collect.sh camera-ppo 24
bash experiments/mujoco_push_t/teacher_icl/camera_study.sh camera-ppo pilot
bash experiments/mujoco_push_t/teacher_icl/camera_study.sh camera-ppo full
```

Use `camera-bc` for the independently fitted BC source. The collector checks
the frozen checkpoint and reset seeds when it resumes. When an existing PPO
episode exists, the BC collector can verify its own independent actor against
the same RGB and proprioception for all 150 commands. For an older episode
without a recorded digest, it replays the original frozen PPO observer on the
saved frames, checks the complete sequence against the recorded float32 labels,
and compares the full-precision commands. It reuses the trajectory only upon
an exact digest match. Its per-episode certificate records both teacher hashes
and the verification method. Divergent cases get independent BC-controlled rollouts.
Recorded `action` is the student's float32 label. For simulation audits,
newer groups also preserve the full-precision executed commands and their
SHA-256 digests. The encoder reads neither audit data nor episode metadata.
Stock hardware and software EGL can differ slightly in their rasterization;
newer groups record the actual backend for each episode. Comparisons of
student input modalities on a single recorded source should use those exact
same trajectories.

The optional `camera_spare_cpu.sh` helper uses software EGL under the same
shared render locks. The hardware collector uses one idle GPU. Under light
host load it batches up to 12 episodes on three low-priority CPU workers.
At higher load it uses one worker for up to four episodes. Both hardware
settings stop claiming episodes when another would exceed a projected
41-second block budget. An episode already in progress finishes atomically.
Each worker reuses its
stock environment across resets and constructs a new frozen teacher observer
per episode.

The full visual and paired-state minibatches use seed 1421, with a separate
validation sampler seeded at 1901. The completed camera pilots used 8241.
The historical raw-pixel pilot used the project evaluation environment
(NumPy 1.26.4). Its frozen camera observer can differ numerically from
the originating collector and its pilot ceiling is specific to that run.
Full selection and evaluation pin NumPy 2.4.6, SciPy, MuJoCo, and CPU
Torch to the original collector versions while loading Transformers from
the project environment. Reports include the numerical version manifest.
Full visual training writes the optimizer, model, and sampling state at each
compute boundary. A guarded idle GPU gets up to 500 updates per turn. If no
GPU is available, one nice CPU thread may take 125 updates on the shared
secondary software-render slot while both host load and sampled CPU idle time
show headroom. The training manifest records its optimizer devices.

Full checkpoint selection keeps all four candidate trials for a validation
seed on one renderer. Held-out evaluation keeps each fresh query's four
student contexts and true-goal teacher on one renderer. The PCI bus (or
software EGL) is recorded in every row; interrupted seed groups resume on
the same backend. Software episodes use the same capacity locks as collection.
The active host session `icl-camera-raw` has one tmux window per collector,
one for the shared software fallback, and one per full student. Each runs
`camera_supervise.sh`, waits for the existing scheduler lock, and resumes
from the on-disk per-episode, optimizer, and rollout checkpoints. Each role
appends its log under its data or full-student directory.

### Contact and motion tokens for the camera students

Run the following scheduler from this checkout. It resumes from source-specific
training groups, optimizer snapshots, and completed rollout conditions.

```bash
bash experiments/mujoco_push_t/teacher_icl/run_camera_action_study.sh
```

Each camera student uses the same 72 training goals, inverse pseudo-label
procedure, 1,600 optimizer updates, and 65-token maximum prompt as its
numerical counterpart. Its T pose comes from a calibrated observer that sees
RGB, proprioception and the actions actually issued. The query uses the
student's inferred goal and the shared stroke executor. The raw-pixel motor
students have a separate results directory.

After the original full camera experiments finish, the scheduler evaluates the
fixed students on the six development queries, then freezes all checkpoint
hashes for the independent confirmation. The confirmation reuses the
numerical study's 24 in-distribution goals and 24 Q4 goals. It runs the two
frozen students and the true-goal teacher from the same query start and on
the same renderer for every condition. Camera BC can reuse a PPO trajectory
when its independently replayed actions match all 150 full-precision commands.
The protocol, per-query rows, and paired results live under
`runs/mujoco-pusht/teacher-icl/confirmation-camera-actions-v1`.

The detached host tmux session `icl-camera-derived` runs the paired numerical
replay, camera event extraction, matched numerical students and camera
contact-token scheduler. Each role holds a lock and resumes from saved
groups or stage markers. The derivation and matched-training logs live in
`runs/mujoco-pusht/teacher-icl/workers`, and the contact-token log is
`confirmation-camera-actions-v1/scheduler.log` under the same study root.

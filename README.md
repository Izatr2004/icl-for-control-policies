# In-context control policies for Push-T

## Standardized ManiSkill Push-T results · Run B

**How much does one complete demonstration help a frozen student?** Our primary evaluation reveals a single 15-second teacher trajectory in 20 time increments. At 20/20, the student receives the original 12 observation–action pairs, including any holding behavior after alignment. All nine transformers trained on independent one-second nudges.

[**Results and protocol**](results/maniskill-run-b/README.md) · [Full-episode figure (PDF)](results/maniskill-run-b/full_episode.pdf) · [All figures (PDF)](results/maniskill-run-b/push_t_continuous_and_nudges.pdf) · [All 21 points (CSV)](results/maniskill-run-b/metrics.csv)

![Full 15-second demonstration sweep showing reach, finish and final XY distance for all three students in Q1–Q3 and held-out Q4](results/maniskill-run-b/full_episode.png)

At 20/20, the students reached 90% overlap at least once in **24 of 4,320 attempts**. None finished at 90% overlap at the 15-second deadline. The Run B state student reduced its mean final XY distance relative to zero context by **4.67 cm on Q1–Q3** and **7.35 cm on Q4**. Center distance alone does not measure orientation or successful alignment.

| Student at 20/20 | Q1–Q3 reach | Q1–Q3 final gap | Q4 reach | Q4 final gap |
|---|---:|---:|---:|---:|
| State PPO · Run B 631 | 13/720 | 10.75 cm | 4/720 | 12.02 cm |
| Single-camera PPO | 5/720 | 15.39 cm | 1/720 | 20.89 cm |
| Direct script | 1/720 | 19.64 cm | 0/720 | 20.49 cm |

[Paired comparisons](results/maniskill-run-b/SUMMARY.md) cover the full episode, two first-alignment prompts and separate one-second nudges. The primary sweep includes all 24 targets. Direct comparisons use the same 23 eligible targets across students. The earlier full-demonstration-trained model used a different training protocol and test set.

### Reproduce Run B

Follow the [Run B instructions](snapshots/pusht-20261213/RUN_B.md) with the private 15-second checkpoint 631. The first command prepares the standardized students and the original controls. The second evaluates the full-episode sweep with those frozen checkpoints.

```bash
bash run_jimmy.sh
bash run_clock.sh run
```

[Evaluation code](experiments/maniskill_15s/context_curve/clock_eval.py) · [Gains over zero context](results/maniskill-run-b/gains_vs_zero.csv) · [Paired differences](results/maniskill-run-b/clock_vs_approach.csv)

## Archived comparison · Original five-second state teacher

[Original snapshot and restart instructions](snapshots/pusht-20261213/README.md) · [Archived weights and experiment data](https://github.com/Izatr2004/icl-for-control-policies/releases/tag/izat-pusht-20261213)

| Experiment | What changes as context grows | Saved at the snapshot |
|---|---|---|
| [Standardized comparison](results/maniskill-fair-curve20/report/README.md) | 0 through 20 separate one-second nudges from progressively closer waypoints | All 9 students trained. All 432 result files complete. [Figures](results/maniskill-fair-curve20/report/maniskill_icl_figures.pdf) · [All scores](results/maniskill-fair-curve20/report/student_metrics.csv) |
| [Continuous demonstration](results/maniskill-continuous-approach/README.md) | 0% through 100% of **one** approach to first alignment, in 5% steps | **Interim.** 254/900 matched files plus 305/366 for the earlier full-demo student. [Interim figures](results/maniskill-continuous-approach/interim/interim_continuous_demo.pdf) · [Common matched points](results/maniskill-continuous-approach/interim/matched_preview.csv) |

The standardized state student reduced mean final center distance on new Q1–Q3 goals from 14.5 to 6.2 cm with 20 nudges. Only 0.6% of those trials finished aligned. Distance and native 90% overlap measure different outcomes. The continuous experiment tests whether seeing a later pose of a single successful approach explains the large one-demo effect in the earlier study. Its matched results are incomplete.

All student rollouts last 15 seconds. The archived state teacher is Jimmy’s **earlier five-second PPO**. Keep historical full-episode results, matched nudges and continuous prefixes separate when making comparisons.

[Research context for Codex](CODEX_CONTEXT.md) · [ManiSkill experiment history](experiments/maniskill_15s/README.md) · [Evaluation walkthrough video](results/maniskill-fair-curve20/maniskill-demo-eval-walkthrough.mp4)

## Earlier studies

The matched ManiSkill evaluation compares the Jimmy PPO–trained ICL student and the
direct-script ICL student on identical starts at 0, 1, 2, 4 and 8 demonstrations.
[Matched success rates](results/maniskill-context20/matched-context-0-8/reports/results.md) · [Scores and distance by demonstration count](results/maniskill-context20/matched-context-0-8/reports/by-demo-count.csv)

The ManiSkill Push-T transformer trained directly on 2,880 scripted demonstrations.
With 20 correct demonstrations at test time, it finished 187/576 trials on new
Q1–Q3 goals and 188/576 on held-out Q4 goals. The archive includes the results at
0, 1, 5, 10 and 20 demonstrations, individual rollout records and frozen checkpoints.
[ManiSkill ICL results and reproduction instructions](results/maniskill-context20/README.md)

The Clifford ICL students trained on Jimmy’s numerical PPO demonstrations finished
455/576 trials on new Q1–Q3 goals and 79/576 on held-out Q4 with 20 correct
demonstrations. The evaluation covers every demonstration count from 0 through 20.
[Jimmy PPO ICL results, checkpoints and original study](results/maniskill-context20/reports/jimmy/README.md)

The direct-control MuJoCo Push-T study uses 150 XY/lift decisions in 15 seconds.
Two independently trained transformers learned from the motion script and from a
behavioral clone of that script. Each finished 8 of 48 fresh starts with two
correct demonstrations and zero with empty or wrong-goal prompts. The snapshot
includes both datasets, the selected transformers, and sim-state and camera PPO
checkpoints. [Direct-control results and replay instructions](results/mujoco-pusht/direct15/README.md)

The [15-second ManiSkill experiment](experiments/maniskill_15s/README.md) trains
separate sim-state and RGB-camera PPO teachers on matched variable-goal Push-T
resets. On a fresh GPU checkout, install the pinned environment with
`bash teachers/setup.sh cu124` before running the paired launcher.

The [MuJoCo experiment](experiments/mujoco_push_t/README.md) includes the
OCBench-inspired scripted controller and its [paired 5-second and 15-second
evaluation](results/mujoco-pusht/scripted-15s/comparison.json).
The [experiment results](results/) also include the earlier camera BC
evaluations, variable-goal reports, and PPO-only transformer scores.

On 40 matched, randomized MuJoCo starts, the state and camera model-assisted
PPO teachers finished 36 and 32 episodes, respectively. The fixed script
finished 35 and the direct-action state PPO finished zero. The model-assisted
teachers learn which face to push. They share the script's stroke planner
and execution controller. Treat them as a separate baseline in the
PPO-versus-BC experiment. [Paired results](results/mujoco-pusht/shared-xy-15s/repair26/camera-final/paired.json)
and [checkpoint replay instructions](experiments/mujoco_push_t/repair26/README.md).

## Local teacher pilots

Both tracks use ManiSkill `PushT-v1`, the Panda stick, the original task
reward and success rule, the 300-step horizon, and Neil's
`pd_joint_delta_pos` controller. The setup pins Neil's ManiSkill revision
and uses Python 3.11. Run these commands from the repository root.

### Camera behavioral cloning

The policy sees one 128×128 RGB frame, joint positions and velocities,
and the stick-tip pose. It predicts the seven normalized joint commands
with an MSE loss. The initial data comes from the released joint-controller
PPO demonstrations. Replay pairs rendered observations with recorded
actions, and training holds out whole episodes for validation. This setup
uses PPO demonstrations as action labels for a supervised policy.

```bash
bash teachers/setup.sh cu124            # requires uv on PATH
bash teachers/replay_rgb.sh 20
.venv/bin/python teachers/camera_bc.py train \
  data/pusht-joint-physx_cuda-20/trajectory.rgb.pd_joint_delta_pos.physx_cuda.h5 \
  runs/camera-bc-seed1/best.pt
.venv/bin/python teachers/camera_bc.py evaluate runs/camera-bc-seed1/best.pt
```

RGB replay and closed-loop evaluation use CUDA PhysX and require working
NVIDIA Vulkan rendering. The 20-episode replay is an initial pipeline check.
Use `bash teachers/setup.sh cpu` to train locally from already rendered data.

### Full-state PPO

This track uses the upstream state PPO runner. A registered Push-T
subclass adds ManiSkill's serialized simulator state to the normal
privileged task observations, which already include the block and goal
poses. The larger input requires a fresh checkpoint. The default pilot
uses the upstream Push-T recipe of 25 million requested steps, 1,024
environments and 100 rollout steps per environment. Both tracks log
success-once and success-at-end.

```bash
bash teachers/setup.sh cu124
# GPU smoke run
.venv/bin/python teachers/state_ppo.py --exp-name state-ppo-smoke \
  --num-envs 8 --num-eval-envs 2 --num-minibatches 2 --update-epochs 1 \
  --total-timesteps 1600
# Full pilot
.venv/bin/python teachers/state_ppo.py --exp-name full-state-ppo-seed1
```

The PPO runner uses CUDA PhysX. Compare teachers on the same task,
controller and evaluation protocol. Camera BC and state PPO differ in
both training method and observations, so this comparison measures the
combined effect.

### Camera repair and numerical ICL

The initial camera policy used replayed release data. The repair collects
new demonstrations from a stable full-state PPO checkpoint, supervises
the actual bounded actions, and fine-tunes on learner-visited states with
expert labels. Only RGB and proprioception enter the camera policy. The improved teacher computes the red block's shape
moments from RGB and uses the current frame plus two recent frames.
Object pose from the simulator is an auxiliary training target. At
inference the policy receives RGB and robot proprioception.

The mixed-teacher pilot uses five independent PPO seeds, with a camera BC
policy distilled from each seed. Related policies stay in the same
teacher-level split. The numerical learner receives the same privileged
state vector for both teacher families. Each replication trains one
12-layer GPT-2 learner with single-action MSE, using balanced BC and PPO
queries. Evaluation compares 0, 1, 2, 4 and 8 eight-step support snippets
with same-type wrong context and the same query observations or rollout
starts. The pilot uses two lineages for training, one for validation and
two held-out lineages for testing. Camera-teacher competence and
between-teacher behavior differences determine how to interpret the
results.

`experiments/run_mixed_pilot.sh` trains the five teacher lineages for the 15-second local experiment. Run artifacts
and per-seed evaluation JSON go under `runs/mixed-icl-15s/`.

## Variable-goal experiment

The current experiment follows [CODEX_CONTEXT.md](CODEX_CONTEXT.md).
It uses Jimmy's shared `PushTVarGoal-v1` reset, with variable arm and
block starts and fixed target orientation. The 31-dimensional teacher
input includes the goal. The 28-dimensional transformer input omits it,
and Q4 targets appear only at OOD evaluation.

The local checkout uses `state_rl/{pusht_vargoal.py,run_ppo.py,pusht_state_ppo.py,assets/tip_start_qpos.npz}`
from Jimmy's commit `c87d8ae` under `.local/vargoal/state_rl/`, and
Nathan's `state_bc/pusht_state_bc.py` from `ccd37e4` under
`.local/vargoal/state_bc/`. Both use the pinned ManiSkill setup above.

Run `experiments/run_variable_goal.sh` to train and evaluate a new PPO
teacher and its distilled BC teacher. Afterward,
`experiments/run_variable_goal_icl.sh` collects paired teacher rollouts
and runs three learner seeds. The experiment compares correct, wrong,
and empty context, with a goal-conditioned BC baseline that estimates
the goal from the final demonstrated block pose. Logs and results go
under `runs/variable-goal-15s/`.

### PPO-only numerical ICL

`experiments/run_ppo_only_icl.sh` uses the selected local variable-goal
PPO checkpoint as the only demonstration source. It uses the numerical
`PushTVarGoal-v1` observations with the goal hidden. The learner uses
Nathan's v1 architecture and optimization recipe. The local copy of
`v1:state_bc/pusht_icl.py` in `.local/ppo-only/` configures PPO as its
sole teacher for data collection, training, and evaluation.

The full run uses 2,048 Q1–Q3 training goals, 10 PPO rollouts per goal,
and 100,000 optimizer updates. It evaluates correct, wrong, and empty
PPO context on distinct Q1–Q3 goals and on Q4. Artifacts are under
`runs/ppo-only-icl-15s/`.

### Scripted Push-T demonstrations

`experiments/scripted_push_t.py` is an independent, OCBench-inspired
demonstrator for the shared `PushTVarGoal-v1` task. It plans a contact
using the T's geometry and goal, lifts and approaches the block, pushes,
and replans. The default `--motion hermite` uses OCBench-style C1 Hermite
interpolation over randomized phase waypoints. It caps Catmull–Rom
tangents, gates descent and contact on measured tip position, and
replans on stalls. Push-T contact scoring and joint-space IK use the
Panda stick and the original control rate. The `ocbench` mode preserves
the earlier Bézier approach and Bowling speed ramp for comparison.
The `direct` mode follows straight-line waypoints.
The upstream revision and MIT notice are recorded in
`experiments/ocbench_motion.py` and `experiments/OCBENCH_LICENSE.txt`. The collector records the executed `pd_joint_delta_pos` commands,
the 31-field goal-conditioned state, and episode success. Optional RGB
capture hides the target marker and records proprioception alongside
images. Describe this data as scripted.

From the repo root, set `PYTHONPATH=.local/vargoal/state_rl:teachers`.
Run the collector with `--out DATA_DIR`, then use
`experiments/pack_scripted_bc.py DATA_DIR DATA.npz` to export successful
episodes in the numerical BC format. Use different collection seeds
for training and validation. See `runs/scripted-push-t/` for pilot metrics.

For contact-planning diagnostics, `experiments/push_t_lookahead.py`
restores the robot and block state in a separate CPU-physics simulator,
tests candidate Hermite pushes, and executes the selected plan in the
main simulator. It accepts a saved CPU pilot to reproduce the starts and
keeps the same 300-step execution budget. Add `--distinct-edges` to sample
at most one candidate per T edge. Use `--recover` to test longer settling
and resume planning if alignment is lost. The recorded rollouts and per-candidate
scores are intended for evaluating the planner before scaling collection.

See [OCBench MuJoCo Push-T](experiments/mujoco_push_t/README.md) for the separate MuJoCo teacher setup.

# Full-state BC teachers (Nathan)

Behavioral cloning (BC) teachers for ManiSkill `PushT-v1` with full simulator state (`obs_mode="state"`) and
joint control (`pd_joint_delta_pos`). This file is the running log for this part of the project: every run,
its results, what we concluded, and what we changed next. **Add to it; don't rewrite history.**

Contents: [Role](#role-in-the-project) · [Folder layout](#folder-layout-reorganized-2026-12-06) · [How to run](#how-to-run) · [Setup](#setup-shared-with-the-team) ·
[Run 1](#run-1-bc-on-released-demos) · [Run 2](#run-2-more-expert-data--dagger) · [Next steps](#next-steps-proposed-not-started) ·
[Run 3](#run-3-variable-goal-ppo-expert--distilled-bc) ·
[Decisions](#decisions-log) · [Ideas and open questions](#ideas-and-open-questions) · [Changelog](#changelog)

## Role in the project

The project asks whether a frozen GPT-2-style transformer can infer an unseen control policy from a few
demonstrations (Garg et al. 2022, with policies in place of functions). The team builds the policy population
as a 2 × 2:

| | BC | PPO |
|---|---|---|
| **Full state** | **Nathan (this folder)** | Jimmy |
| **Camera** (RGB + robot joints, no block pose) | Izat | Neil |

A BC teacher is one "function" in Garg's sense. The transformer is trained across **many** teachers, so this part
must eventually produce several **competent and behaviorally different** BC teachers, plus rollouts from each
for the transformer's context and queries. State-based BC and PPO teachers share one observation/action contract,
so they can be mixed in one state-based learner.

## Folder layout (reorganized 2026-12-06)

One folder per task; inside each, code sits at the top and outputs are grouped by policy type under `results/`.
Notebooks are in `../notebooks/<task>/`, each built by the `build_notebook_*.py` next to its code. Changelog entries
before 2026-12-06 use the old flat paths (for example `state_bc/scripted_pusher/` is now
`state_bc/pusht_maniskill/scripted_pusher/`). Drive paths are unchanged.

| folder | task | contents |
|---|---|---|
| `pusht_maniskill/` | ManiSkill Push-T (`PushT-v1`, `PushT-VariableGoal-v1`, `PushTVarGoal-v1`) | state BC and PPO teachers (`pusht_state_bc.py`), ICL transformer (`pusht_icl.py`), `teachers/` (frozen weights), `scripted_pusher/` (scripted, planner and MPPI experts), `results/icl/`, offline tests, figure script |
| `pusht_mujoco/` | Izat's MuJoCo Push-T | BC on the scripted demos (`scripted_bc.py`, `collect_noisy.py`), `results/bc/bc_run1..3` |
| `ocbench_block/` | OCBench `block-lite-single-task1` with random goals | expert demos (`collect.py`, `ee_actions.py`), BC (`bc.py`), PPO (`ppo.py`), `results/bc/run1_joint..run4_reg` |
| `report_draft/` | the write-up | LaTeX sources and figures |

## How to run

- **Teacher weights:** [`pusht_maniskill/teachers/`](pusht_maniskill/teachers/README.md). The frozen v1 BC teacher is `pusht_maniskill/teachers/bc_vargoal_run4.pt`; earlier teachers are kept
  as records. Each file's source session, results and SHA-256 are in `pusht_maniskill/teachers/README.md`.
- **Transformer (v1):** [`notebooks/pusht_maniskill/Train_PushT_ICL_Transformer.ipynb`](../notebooks/pusht_maniskill/Train_PushT_ICL_Transformer.ipynb), built by
  `pusht_maniskill/build_notebook_icl.py`; code in `pusht_maniskill/pusht_icl.py`; tests `python -m unittest state_bc/pusht_maniskill/test_icl_offline.py` (needs `transformers`).
- **Report figures and tables (no GPU or simulator; needs only `numpy` and `matplotlib`):**
  `python state_bc/pusht_maniskill/make_figures.py` regenerates every v1 figure (PDF and PNG) plus `tables.md` and `tables.tex`.
  - Inputs: the committed result files in [`pusht_maniskill/results/icl/transformer_v1_seed0/`](pusht_maniskill/results/icl/transformer_v1_seed0/), copied unchanged from the
    Colab run's Drive folder: `train_log.jsonl`, `notebook.log`, `action_error.json`, `closed_loop.json`, `config.json`, and the pilot's
    `pilot_closed_loop_val.json`.
  - Output: `pusht_maniskill/results/icl/transformer_v1_seed0/figures/`.
  - Tests: `python -m unittest state_bc/pusht_maniskill/test_figures.py`.
  - To reproduce the result files themselves, rerun the transformer notebook (data collection, training, final evaluation; about 4.5 h on an L4).
- **Teacher notebook (run 4, BC from Jimmy's PPO in the shared `PushTVarGoal-v1`):**
  [`notebooks/pusht_maniskill/Train_PushT_VarGoal_BC_from_Jimmy.ipynb`](../notebooks/pusht_maniskill/Train_PushT_VarGoal_BC_from_Jimmy.ipynb).
  Upload to Colab, choose an L4 GPU, run top to bottom. Outputs go to `MyDrive/182_final_project/state_bc/<session>/`.
- **Earlier notebooks (kept as run, not rebuilt):** run 1 [`Train_PushT_State_BC.ipynb`](../notebooks/pusht_maniskill/Train_PushT_State_BC.ipynb),
  run 2 [`Train_PushT_State_BC_DAgger.ipynb`](../notebooks/pusht_maniskill/Train_PushT_State_BC_DAgger.ipynb) (both fixed-goal `PushT-v1`), and
  runs 3/3b [`Train_PushT_VariableGoal_PPO_BC.ipynb`](../notebooks/pusht_maniskill/Train_PushT_VariableGoal_PPO_BC.ipynb) (our own `PushT-VariableGoal-v1`).
- **Code:** [`pusht_state_bc.py`](pusht_maniskill/pusht_state_bc.py), with subcommands `ppo`, `audit`, `check-env`, `prepare`, `collect`, `train`, `eval`,
  `eval-quadrants`; [`variable_goal_env.py`](pusht_maniskill/variable_goal_env.py) defines our `PushT-VariableGoal-v1`. `--env-id PushTVarGoal-v1` uses
  Jimmy's shared environment (`pusht_vargoal.py` must sit next to `pusht_state_bc.py`); `--env-id PushT-v1` the original.
- **Notebook source:** notebooks embed the modules. Edit them or the builder, then run `python state_bc/pusht_maniskill/build_notebook_run4.py`
  (run 4; needs Jimmy's commit c87d8ae in the local clone, `git fetch` first). Never edit the notebook's module cells by hand.
- **Offline tests** (no ManiSkill or GPU): `python -m unittest state_bc/pusht_maniskill/test_offline.py -v`.
  Needs `torch`, `numpy`, `h5py`, `nbformat`.

## Setup shared with the team

Measured by the `audit` step in run 1 (`observation_contract.json` in each session folder is the authority).

| Item | Value |
|---|---|
| ManiSkill | v3.0.1, commit `a4a4f92`, same pinned install as Neil's camera PPO notebook (Python 3.11, torch 2.6.0 + CUDA 12.4, SAPIEN 3.0.3) |
| Task | `PushT-v1`, robot `panda_stick`, GPU physics (`physx_cuda`) |
| Episode | 100 control steps at 20 Hz (sim at 100 Hz) |
| Success | T overlap with goal ≥ 0.90 (`evaluate()`); there is no end-zone condition in this version |
| State (31) | `agent/qpos` [0:7], `agent/qvel` [7:14], `extra/tcp_pose` [14:21], `extra/goal_pos` [21:24], `extra/obj_pose` [24:31] |
| Action (7) | joint position deltas, normalized to [-1, 1]; the simulator clips commands to this range |
| Metrics | `success_once`: the T reached the goal at some step. `success_at_end`: still at the goal at step 100. Episodes run the full 100 steps with no early reset. |

## Run 1: BC on released demos

**Date:** 2026-11-22 (Pacific). **Drive session:** `state_bc/20261123T023221Z`. **Notebook:** `Train_PushT_State_BC.ipynb`. Colab L4.

### What it did
1. Downloaded ManiSkill's released PPO demos for `pd_joint_delta_pos` (999 successful episodes) and the PPO checkpoint that produced them.
2. Replayed the demos with `--use-env-states` to get state observations.
3. Split **whole episodes** 90/10 into train/validation (split seed 0).
4. Trained an MLP teacher, 31 → 256 → 256 → 7, ReLU hidden layers, tanh output, MSE loss.
   Adam at learning rate 3e-4 with cosine decay, batch size 1024, 100k iterations, training seed 0.
   State normalization uses training-split mean and std, stored inside the checkpoint.
5. Evaluated closed-loop success on 100 validation episodes (seed 1001) every 10k iterations, keeping the best checkpoint.
6. Tested the selected checkpoint once on 100 fresh episodes (seed 5001), next to the released PPO expert.

### Data facts
- Only **761 of 999** demos survived the replay (685 train / 76 validation, 66,233 / 7,047 transitions).
  The replay tool drops episodes that are not successful at their last step when replayed; we did not investigate further.
- Recorded demo actions range up to about ±3.1, and **11.5%** are at or beyond ±1. PPO outputs unbounded means and the
  simulator clips them, so labels clipped to [-1, 1] equal what the expert actually executed.
- Features only centered (training std < 1e-3): indices 21, 22, 23 (fixed goal position) and 26 (block height).

### Results

| Policy | Seeds | Success once | Success at end | Mean steps to first success |
|---|---|---|---|---|
| Released PPO expert | validation (1001) | 98% | 65% | 31.5 |
| **BC teacher, run 1** | validation (1001), best checkpoint | 26% | 12% | |
| Released PPO expert | test (5001) | **100%** | **72%** | 30.5 |
| **BC teacher, run 1** | test (5001) | **19%** | **10%** | 43.7 |

Training curve (validation, 100 episodes):

| Iteration | 10k | 20k | 30k | 40k | 50k | 60k | 70k | 80k | 90k | 100k |
|---|---|---|---|---|---|---|---|---|---|---|
| Success once | 13% | 15% | 17% | 19% | 21% | 20% | 22% | 23% | 22% | 26% |
| Success at end | 5% | 4% | 10% | 6% | 7% | 8% | 7% | 9% | 12% | 12% |

Action MSE (normalized action scale): training fell from 0.034 to **0.0076**, while validation fell from 0.060 to
**0.043** and stayed flat from about 30k iterations. Training took **3.1 minutes** including evaluations.

### Diagnosis
- **Overfitting:** validation error is about 6× training error and stopped improving early. More iterations or a
  larger network would not fix this; more data would.
- **Compounding errors:** BC only sees states the expert visited. A small mistake leads to an unfamiliar state, which leads
  to a bigger mistake. Push-T is contact-heavy, so small errors change where the block goes.
- **Not enough data:** about 66k transitions from 685 episodes.
- **Not the cause:** the pipeline. The released expert reaches 98–100% through the same evaluation code, so the
  environment, seeds and metrics work.

### Problems found while running
- The first attempt (session `20261123T021918Z`) crashed in the smoke test: `env.spec.max_episode_steps` is `None` for
  GPU-vectorized environments. Fixed by using ManiSkill's `gym_utils.find_max_episode_steps_value`, as its PPO baseline does.
  The same bug had silently made the released PPO check fail and written `max_episode_steps: null` into that session's contract.

### Conclusion
The pipeline works end to end, but at 10% success-at-end this is not a competent teacher. Since the expert checkpoint
loads and runs, we are not limited to the 999 recorded demos.

## Run 2: more expert data + DAgger

**Date:** 2026-11-22 (Pacific). **Drive session:** `state_bc/20261123T031621Z_run2_dagger`.
**Notebook:** `Train_PushT_State_BC_DAgger.ipynb`. Colab L4. **Status:** completed; results [below](#run-2-results).

### What changes, and why

| Change | Run 1 | Run 2 | Why |
|---|---|---|---|
| Expert rollouts | none | 8,192 episodes by the released expert (about 819k transitions) | Fix overfitting with about 12× more data |
| Action noise during expert rollouts | none | std 0, 0.1, 0.2, 0.3 on the [-1, 1] scale, cycled per batch of 1,024; labels stay noise-free | Record how the expert recovers from slightly off-course states |
| DAgger | none | 4 rounds: the latest BC teacher drives 2,048 episodes, the expert labels every visited state, retrain | Fix compounding errors by training on the states BC actually reaches |
| Training per round | one run | from scratch on all data so far (released demos + expert rollouts + DAgger rounds) | Standard DAgger aggregation |
| Validation evaluation frequency | every 10k iterations | every 25k iterations | Five trainings instead of one; checkpoints are coarser but the run stays under about an hour |
| Released demo labels | raw | clipped to [-1, 1] at load time | Same values the training already used, now explicit in the data files |
| Data files | one `.npz` with both splits | separate transition files (`demos_train`, `demos_val`, `expert_rollouts`, `dagger_round{r}`), each with a `.json` sidecar | Needed to aggregate DAgger data and to record where each transition came from |
| Collection seeds | | expert 100,000+, DAgger 200,000+r·1000 | Kept away from validation (1001) and test (5001) seeds |

**Unchanged:** teacher architecture, loss, optimizer, learning rate, batch size, 100k iterations, normalization rule,
validation and test seeds, metrics, checkpoint selection by validation success.

### What to look at when it runs
- **Round 0 vs run 1:** the effect of more expert data alone.
- **Rounds 1–4:** whether DAgger keeps improving validation success and the driving policy's own success during collection.
- **Expert success under noise** (printed during collection): if the expert fails often at noise 0.3, that level adds mostly bad states.
- **Validation action MSE:** should drop well below run 1's 0.043 floor if overfitting was the problem.
- **Target:** success-once close to the expert's 98–100%.

### Run 2 results

**Headline (test seeds 5001, 100 episodes, selected checkpoint = round 2):**

| Policy | Success once | Success at end | Mean steps to first success |
|---|---|---|---|
| BC teacher, run 1 | 19% | 10% | 43.7 |
| **BC teacher, run 2** | **98%** | **78%** | 31.4 |
| Released PPO expert | 100% | 72% | 30.5 |

The BC teacher now matches the expert. Its 78% vs 72% success-at-end is within noise for 100 episodes
(standard error about 4–5 points), so read it as "same as the expert", not "better".

**Expert rollouts (8,192 episodes, 819,200 transitions).** Expert success by action-noise level, averaged over two batches each:

| Noise std | 0.0 | 0.1 | 0.2 | 0.3 |
|---|---|---|---|---|
| Success once | 98% | 97% | 93% | 65–66% |
| Success at end | 69–70% | 68–69% | 46–47% | 15–17% |

Noise up to 0.1 barely hurts the expert. At 0.3 it often fails, so those episodes are mostly off-course states.

**Per round (validation seeds 1001, best of 4 evaluations per round):**

| Round | Training data | Transitions | Val success once | Val success at end | Driving BC success once / at end (during collection) | Final val action MSE |
|---|---|---|---|---|---|---|
| 0 | demos + expert rollouts | 885,433 | 98% | 71% | | 0.026 |
| 1 | + DAgger round 1 | 1,090,233 | 97% | 73% | 96% / 70% (round 0 teacher) | 0.030 |
| 2 | + DAgger round 2 | 1,295,033 | **100%** | **77%** | 96% / 69% (round 1 teacher) | 0.030 |
| 3 | + DAgger round 3 | 1,499,833 | 99% | 69% | 97% / 73% (round 2 teacher) | 0.032 |
| 4 | + DAgger round 4 | 1,704,633 | 98% | 68% | 97% / 68% (round 3 teacher) | 0.033 |

Each training took 2.8 minutes. The demo replay took about 2 minutes, and the first audit in a fresh runtime downloads the PhysX GPU library.

### Run 2 analysis
- **More expert data did almost all the work.** Round 0, before any DAgger, already reached 98% / 71% on validation,
  up from run 1's 26% / 12%. Run 1's problem was mainly too little data.
- **DAgger added little or nothing measurable.** Rounds 1–4 sit between 97–100% success-once and 68–77% success-at-end,
  all within the noise of 100-episode evaluations. Round 2 was selected because it had the highest validation number,
  but picking the best of 20 noisy evaluations inflates that number. The fresh test seeds (98% / 78%) are the honest estimate.
- **Why DAgger had little to fix:** the round 0 teacher already succeeded 96% of the time while driving, so it rarely
  reached states the expert data did not cover. The noisy expert rollouts probably supplied most of the recovery data DAgger is meant to add.
- **Validation action MSE rose slightly with DAgger** (0.026 → 0.033). Validation states come from expert demos, while
  later rounds add more BC-visited states, so the same 2 × 256 network spreads over a wider mix. Closed-loop success did not drop, so this is not a problem.
- **The remaining gap is success-at-end,** which the expert shares: both reach the goal almost always but leave it in roughly 25–30% of episodes.

### Run 2 conclusion
The first full-state BC teacher is competent: `runs/bc_dagger_seed0/teacher.pt` (copy of `round2/best.pt`) in the session folder.
For future BC teachers distilled from an expert, **expert rollouts with action noise plus round 0 training is probably enough.**
DAgger can be dropped or cut to one round to save about 15 minutes per teacher. That is an inference from one run with one expert,
so check it again when distilling a different expert.

## Next steps (proposed, not started)
1. **ICL rollout collection:** add a `collect` mode where the teacher both drives and labels (recording its own actions),
   and agree on the rollout format with Jimmy and whoever trains the transformer.
2. **Teacher diversity:** start producing several behaviorally different BC teachers (see [Making many different teachers](#making-many-different-teachers)).
   With the run 2 recipe, each teacher costs about 10 minutes of collection and training.
3. **Diversity checks:** action differences on shared states and a teacher-identification classifier, before scaling up.

(Superseded on 2026-11-23 by the variable-goal v1 design; see the v1 plan and run 3.)

## Run 3: variable-goal PPO expert + distilled BC

**Status:** built 2026-11-23, not yet run. **Notebook:** `Train_PushT_VariableGoal_PPO_BC.ipynb`.

### Purpose
v1 needs teachers that push the T to **any** goal, with the goal in their observation (see the v1 plan). This run builds
the variable-goal environment, trains a goal-conditioned PPO expert, distills a BC teacher from it, and validates both per quadrant.

### Environment: `PushT-VariableGoal-v1` ([`variable_goal_env.py`](variable_goal_env.py))
| | PushT-v1 | PushT-VariableGoal-v1 |
|---|---|---|
| Goal T position | fixed at (−0.156, −0.100) | uniform within **±10 cm** of that point in x and y, new every episode |
| Goal quadrants | | Q1 (+x,+y), Q2 (−x,+y), Q3 (−x,−y), Q4 (+x,−y) around that point, world frame; quadrant drawn uniformly from the allowed set (`goal_quadrants`, default all four), then a uniform point inside it |
| Goal rotation | 5π/3 | unchanged |
| Success check | one fixed goal transform computed at load | **per-environment transform, recomputed at every reset** |
| Movable T start | random position in a fixed box, random rotation | unchanged (same absolute box) |
| Stick tip start | fixed near (−0.32, 0.28), ±0.02 rad joint noise | **random within ±15 cm of the centre** (quadrant from `start_quadrants`, default all four), at least 15 cm from the T's centre, placed by inverse kinematics at PushT-v1's rest tip height and stick orientation. Independent of the goal. Added 2026-11-23; see below. |
| Observation | `goal_pos` constant | `goal_pos` varies (same 31 fields) |
| Reward | pose-based dense reward | unchanged; its translation term already reads the live goal pose, and its rotation term uses the fixed goal rotation |

The goal square (x −0.256 to −0.056, y −0.200 to 0.000) lies inside the movable T's original spawn box, so goals stay in a region the
original task already covers. **This quadrant definition is the default agreed for now (2026-11-23); the group can change it** via
`GOAL_HALF_WIDTH` and the centre in `variable_goal_env.py`.

**Built-in check (`check-env`):** places a stand-in T exactly on each episode's goal and runs the environment's overlap computation;
all must count as success, and none may after a 5 cm shift. It also compares the simulator's actual stick-tip position after reset
with the inverse-kinematics target (must agree within 2 cm, which catches a wrong robot-base offset or kinematic chain) and allows
at most 5% of episodes to fall back to PushT-v1's start. Runs before PPO so a broken environment cannot waste a training run.

### Pipeline and settings
| Step | Settings |
|---|---|
| PPO expert | ManiSkill `ppo.py`, unchanged, run with the new env registered: 1,024 envs, 16 steps, 32 minibatches, 8 epochs, γ 0.99, 50M transitions, seed 1. Same as Neil's PPO settings but with state observations. |
| Expert selection | final checkpoint plus the 4 latest periodic ones, evaluated on 200 validation episodes (seed 1001); best success-once, then success-at-end. Stops if below 80% success-once. |
| Expert data | 16,384 episodes (about 1.6M transitions), action noise cycling 0 / 0.1 / 0.2 / 0.3 per batch, labels noise-free; goals in all four quadrants |
| BC validation data | 1,024 noise-free expert episodes on separate seeds (300,000+) for validation action error |
| BC teacher | MLP 2 × 256 ReLU, tanh output, MSE, Adam 3e-4 cosine, batch 1024, **200k iterations**, **no DAgger** |
| Evaluation | 200 episodes per evaluation (about 50 per quadrant); success reported overall and per goal quadrant |
| Outputs | `teachers/ppo_expert.pt`, `teachers/bc_teacher.pt`, per-quadrant test results in `teachers/summary.json` |

### Changes from run 2, and why
| Change | Why |
|---|---|
| Variable-goal environment | v1 design: goal-conditioned teachers |
| Train our own PPO expert | The released expert only knows the fixed goal. Jimmy's goal-conditioned PPO can replace it later via `PPO_CHECKPOINT`. |
| No released demos; validation data from expert rollouts | Released demos all use the fixed goal |
| No DAgger | Run 2: round 0 already matched the expert |
| Expert episodes 8,192 → 16,384 | More goal variety to cover |
| BC iterations 100k → 200k | Goal-conditioned mapping is harder; about 6 minutes on an L4 if run 2's speed holds |
| Evaluation episodes 100 → 200 | About 50 per quadrant, so per-quadrant numbers are less noisy |
| Selection of the expert by success-once | The expert's job is to reach goals; consistent with the success-once proposal for competence |

### Robot start position (discussed and built 2026-11-23)
The first version of run 3 kept PushT-v1's robot start: a fixed rest posture with about ±0.02 rad joint noise, so the stick tip always
started near (−0.32, 0.28). `CODEX_CONTEXT.md` says starting positions (stick tip and T) should cover Q1–Q4, so this was changed
before running:
- **Sampling:** quadrant uniformly from `start_quadrants`, then a uniform point within ±15 cm of the centre in that quadrant.
  32 candidates per episode; the first at least 15 cm from the T's centre of mass is kept (the T reaches about 14 cm from it),
  else the farthest. Sampled independently of the goal.
- **Placement:** batched damped-least-squares inverse kinematics on the GPU (60 iterations) using `pytorch_kinematics`, which ManiSkill
  already uses for its end-effector controllers. Target: the sampled point at PushT-v1's rest tip height, with the rest stick orientation.
  Initial guess: the rest posture with the base joint turned toward the target. Joint limits enforced.
- **Fallback:** if inverse kinematics misses by more than 1 cm, that episode uses PushT-v1's rest posture, and is flagged.
- **Speed fix: lookup table (2026-11-23).** The first launch of run 3 trained PPO at only about **6,700 SPS** (about 2 hours for 50M
  transitions). Likely cause: during PPO training, some of the 1,024 environments reset on nearly every step, and each reset ran
  60 IK iterations. Not confirmed by a controlled comparison. That run was stopped. Now IK is solved **once per process** for a 64 × 64 grid
  of cell centres covering the ±15 cm square (200 iterations, one GPU batch). Each reset samples a point as before, uses the joint angles of the
  cell containing it (tip within about 3 mm of the sampled point; the actual tip position is recorded), and skips cells the solver could not reach.
  `check-env` reports the reachable fraction of the grid.
- **Records per episode:** `tip_start_xy`, `tip_start_quadrant`, `tee_start_quadrant`, `tip_ik_error`, `tip_ik_fallback`. Collected data
  saves these with the goal records, so start hold-outs and the 2 × 2 test grid can be built from it later.
- `random_tip_start=False` restores PushT-v1's tip start.
- **Unverified until it runs:** reachability of the whole ±15 cm square and the fallback rate; `check-env` reports both.
  Varied starts also make the task harder, so PPO may need more than 50M transitions.

**This does not stop the transformer from "cheating" with its weights.** The start state is visible in the query observation, so the
weights can use it directly; extra visible variety does not force reading the context. What forces context use is that the correct
action depends on something **hidden** (the goal) that only the demos reveal. Start randomization still helps: it matches the context,
makes teachers robust to varied starts, and enables start hold-outs.

**Remaining ways the transformer could avoid the context, and the guards:**
- **Goal leakage in inputs:** drop `goal_pos` (indices 21:24) and anything derived from it from transformer inputs.
- **Query states that hint at the goal:** a mid-episode query state from a teacher rollout (block already moving toward the goal) partly reveals the goal.
  Closed-loop evaluation from fresh starts avoids this; for action-error metrics, report early-step queries separately.
- **Starts correlated with goals:** keep start sampling independent of the goal (it is in `PushT-VariableGoal-v1`).
- **A good average policy:** the no-context and wrong-goal-context controls measure how far the transformer gets without the right demos.
  The ICL effect is the gap between correct context and those controls.

### What to look at when it runs
- `check-env` must pass.
- PPO's own `eval_success_once_mean` should climb; if it stays low, 50M transitions may not be enough for variable goals.
- Per-quadrant success of the expert and BC teacher: any weak quadrant matters, especially Q4, since the transformer will be tested there.
- BC vs expert gap, as in run 2.

### Run 3 result: PPO expert did not learn the task (2026-11-23)
**Drive session:** `state_bc/20261123T194232Z_run3_variable_goal`. PPO trained the full 50M transitions at roughly 8,000–10,000 SPS
(about 1.5 hours). The notebook's 80% gate then stopped the run before BC, as designed.

Final checkpoints on 200 validation episodes (seed 1001), success-once / success-at-end:

| Checkpoint | Overall | Q1 | Q2 | Q3 | Q4 |
|---|---|---|---|---|---|
| ckpt_2976 | 6% / 1% | 7% / 2% | 12% / 0% | 4% / 0% | 4% / 2% |
| ckpt_3001 | 6% / 3% | 7% / 4% | 10% / 5% | 5% / 2% | 4% / 2% |
| **ckpt_3026** (selected) | **11% / 9%** | 16% / 12% | 10% / 7% | 9% / 7% | 9% / 7% |
| ckpt_3051 | 4% / 1% | 2% / 0% | 5% / 2% | 5% / 2% | 4% / 2% |
| final_ckpt | 4% / 2% | 7% / 2% | 2% / 0% | 5% / 4% | 4% / 2% |

ppo.py's own 16-episode evaluations first showed a success (0.0625) partway through training.

**Reading:** the expert is far from usable (needs ≥80%). Success is low in every quadrant alike, so no single quadrant is the problem.
The last checkpoints hover at 4–11% rather than climbing, though 200-episode evaluations are noisy at this level.
Most likely the task became much harder than PushT-v1 (moving goals **and** random tip starts at once), and 50M transitions from random
weights is not enough; PushT-v1's released expert itself comes from ManiSkill's 4,096-environment `ppo_fast.py` setup.
A bug in the new environment is less likely: `check-env` passed (success check follows each goal; tip placement matches the simulator).
Not yet ruled out: an episode length of 100 steps being too short for far starts, and the reward shaping not guiding the stick to distant T positions.

### Run 3b plan: warm-started PPO (built 2026-11-23; ran the same day, results below)
Same notebook (`Train_PushT_VariableGoal_PPO_BC.ipynb`, rebuilt), session label `run3b_warmstart`. Only the PPO step changes:

| Setting | Run 3 | Run 3b | Why |
|---|---|---|---|
| PPO initial weights | random | **ManiSkill's released fixed-goal expert** (`ppo_pd_joint_delta_pos_ckpt.pt`), loaded with ppo.py's `--checkpoint` | It already pushes the T well from random T starts, with the same 31-number state (`goal_pos` included) and controller; it only has to learn that the goal moves and the tip starts elsewhere |
| Parallel environments | 1,024 | **4,096** | ManiSkill's own state Push-T baseline setting; more data per update. Changes the batch to 65,536 transitions (2,048 per minibatch) |
| Learning rate | 3e-4 | **1e-4** | Fine-tuning; a full-size step early could erase the pushing skill. A judgment call, not tuned |
| Transitions | 50M | 50M (unchanged) | |
| New measurement | | The released expert's success on the variable-goal task **before** fine-tuning (200 validation episodes), saved as `released_expert_on_variable_goal.json` | Shows how much of the task it already solves |

Everything else (environment, `check-env`, the 80% gate, expert data, BC, evaluation) is unchanged. Considered but not included: a diagnostic run with
fixed tip starts to see which change made run 3 hard; worth adding if 3b also stalls.

**Expected time (estimate, not measured):** install about 8 minutes; checks and the baseline evaluation a few minutes; PPO 35–90 minutes depending on
speed with 4,096 environments (run 3 managed 8,000–10,000 SPS with 1,024); expert selection, data collection, BC training and testing about 20–25 minutes.
Roughly **1¼ to 2 hours** in total.

### Run 3b result: both variable-goal teachers work (2026-11-23)
**Drive session:** `state_bc/20261123T213152Z_run3b_warmstart`. The whole notebook took about **65 minutes**, from session start at 21:32 UTC
to the summary at 22:37 UTC, below the estimate. Results were read straight from the Drive files (`summary.json`,
`released_expert_on_variable_goal.json`, `env_check.json`, `notebook.log`).

**`check-env`** passed:
- tip placement: no fallbacks, all 64 × 64 grid cells reachable, tip vs IK gap at most 0.01 mm
- closest tip start to the T: 15.07 cm
- stand-in T: overlap at least 0.948 on the goal, at most 0.339 when shifted 5 cm (threshold 0.9)
- goal quadrant and tip-start quadrant agree 23% of the time, close to the 25% expected if they are independent

**Released fixed-goal expert on moving goals, before fine-tuning:** 1% / 0.5% success-once / at-end (200 validation episodes; Q1 0%, Q2 0%, Q3 2%, Q4 2%).
It knows how to push, but not to a moving goal from a moving tip start, so the warm start began from essentially zero success.

**PPO speed and progress:**
- **Speed:** 4,096 environments ran at about **17,500 SPS** (16,500–18,500), about twice run 3's rate, so 50M transitions took about 48 minutes.
- **Progress:** ppo.py's 16-episode evaluations, success-once:

| Transitions | 0 | 1.6M–19.7M | 21.3M | 22.9M | 24.6M | 27.9M | 31.1M | 32.8M | 34.4M–49.2M |
|---|---|---|---|---|---|---|---|---|---|
| eval_success_once | 0 | 0–6% | 19% | 31% | 50% | 81% | 88% | 100% | 88–100% |

**Reading:** nothing happened for the first 20M transitions, then success-once rose from 0 to about 100% within about 12M. The risk named in the pre-run
assessment (near zero at 20–25M) was only just avoided. **Run 3b changed two things at once** (warm start and 4,096 environments), so this result
does not show which one mattered. The baseline of 1% suggests the larger batch or the transferred pushing skill helped only after a long search,
not that the expert already solved the task.

**Expert selection** (last five checkpoints, 200 validation episodes, seed 1001, success-once / success-at-end):

| Checkpoint | Overall | Q1 | Q2 | Q3 | Q4 |
|---|---|---|---|---|---|
| ckpt_676 | 98.5% / 28.5% | 98% / 33% | 98% / 22% | 100% / 35% | 98% / 20% |
| ckpt_701 | 98.5% / 28.5% | 95% / 18% | 100% / 27% | 100% / 37% | 100% / 33% |
| ckpt_726 | 99% / 39% | 96% / 40% | 100% / 44% | 100% / 28% | 100% / 47% |
| ckpt_751 | 97% / 24% | 96% / 21% | 98% / 24% | 98% / 37% | 96% / 11% |
| **final_ckpt** (selected) | **99.5% / 28.5%** | 100% / 32% | 98% / 24% | 100% / 32% | 100% / 24% |

**Expert data:** 16,384 episodes (1.64M transitions), with action noise 0 / 0.1 / 0.2 / 0.3 giving driver success-once of about 98% / 97.5% / 87.5% / 52%
(83.7% overall). Labels are always the expert's noise-free action.

**BC teacher:** best validation checkpoint in 5.7 minutes of training, at 97.5% / 34% on validation. Its validation MSE was still falling slowly at 145k iterations.

**Test** (200 episodes, seed 5001, never used for selection):

| Teacher | Overall | Q1 | Q2 | Q3 | Q4 | Steps to first success |
|---|---|---|---|---|---|---|
| PPO expert (`teachers/ppo_expert.pt`) | **98.5% / 29%** | 100% / 36% | 96% / 22% | 100% / 33% | 98% / 22% | 40.8 |
| BC teacher (`teachers/bc_teacher.pt`) | **99% / 33.5%** | 96% / 44% | 100% / 43% | 100% / 25% | 100% / 20% | 42.3 |

(Q1–Q4 have 45–55 test episodes each.)

**Conclusions:**
- **Both goal-conditioned full-state teachers are usable.** Success-once is at least 96% in every goal quadrant, including Q4, the transformer's OOD test quadrant.
  BC matches its expert, as in run 2, again without DAgger.
- **Success-at-end is low (about 30%, vs the fixed-goal expert's 72%).** The policies reach the goal in about 40 of 100 steps, then often push the T off it.
  This is likely because ManiSkill's PPO counts an episode as done at first success during training, so the policy is never rewarded for staying on the goal.
  This matters for transformer data. A demo's final T pose is a less reliable hint of the hidden goal than first-success, so **truncating demos at first success** (or
  recording the first-success step) looks worthwhile. Success-once should be the competence measure, as proposed earlier.
- **PPO and BC teachers behave almost alike,** so this pair adds little teacher variety by itself; goal variety does the work.

### Jimmy's shared variable-goal environment (found 2026-11-23, after run 3b)
Jimmy pushed `origin/jimmy-state-rl` (commit c87d8ae) with his own environment, `PushTVarGoal-v1` (`state_rl/pusht_vargoal.py`), and a frozen
goal-conditioned PPO teacher (`state_rl/teachers/ppo_vargoal_seed1_50M.pt`). His README says everyone using variable goals should use his file,
so success is measured the same way. **It is not the same task as our `PushT-VariableGoal-v1`:**

| | Ours (`PushT-VariableGoal-v1`) | Jimmy's (`PushTVarGoal-v1`) |
|---|---|---|
| Quadrant origin | (−0.156, −0.1), PushT-v1's goal | (−0.156, 0.0), PushT-v1's goal x, centred in y |
| Goal region | ±10 cm square, no gap | ±10 cm in x, ±20 cm in y, 2 cm / 3 cm band around each axis excluded |
| T start | PushT-v1's original fixed spawn box (absolute, so independent of the goal), random rotation | Anywhere in a larger fixed box, 8–30 cm from the goal, independent of goal quadrant |
| Tip start | ±15 cm square, IK lookup table, 15 cm from the T | Fixed box, library of 600 precomputed arm poses, 15 cm from the T |
| PPO teacher, test success-once / at-end | 98.5% / 29% (run 3b) | 90–97% / 86–97% per quadrant |

**Implications:**
- The transformer data must come from **one** environment, or the Q4 test means different things for different teachers. Jimmy's was written as the
  shared one (his decisions log: "Jimmy writes the shared variable-goal env"), and the plan calls for BC **distilled from the PPO teacher**.
- Jimmy's teacher holds the goal much better (at-end about 90% vs our 29%) with the same `ppo.py` recipe, which removes the success-at-end concern
  raised above.
- **Proposed next step (run 4):** distill the BC teacher from Jimmy's frozen PPO teacher in `PushTVarGoal-v1`. This reuses run 3b's collect/train/eval
  pipeline; only the environment and expert change, and no PPO training is needed (about 30–40 minutes). Run 3b's teachers stay as a record
  (and as evidence that the warm start works), but are not used for transformer data.
- **Why Jimmy's and not ours (discussed 2026-11-23, to take to the group):** mostly role and task design, not code quality.
  - For Jimmy's: PPO is his role and the plan distills BC from it; his file was announced as the shared one; his goal region is wider
    (±20 cm in y), which makes the Q4 test less mild (a weakness noted for ours above); the axis gap separates quadrants cleanly;
    his T starts vary more; his teacher holds the goal.
  - For ours: higher success-once (98.5% vs about 93%); a more thorough `check-env`; exact tip placement over the whole start square;
    and a `start_quadrants` option that makes the Q4-start hold-out possible, which Jimmy's lacks.
  - Options: adopt Jimmy's (recommended); adopt ours (Jimmy re-trains or uses run 3b's expert); or adopt Jimmy's and port `start_quadrants` into it.
- **Which teacher is better? (discussed 2026-11-23)** The numbers are from different tasks, so they cannot be compared directly; Jimmy's task is
  harder (wider goals, T starts up to 30 cm from the goal). For transformer data, holding the goal matters (cleaner demos), which favours Jimmy's.
  Proposed test to settle it: **cross-evaluate** both PPO experts in both environments (same 31-number state and checkpoint format), 200 episodes
  each, per quadrant, success-once and at-end.
- Agree the transformer rollout format with Jimmy first. He proposes `.npz` with `obs [N, 31]`, `actions [N, 7]`, `episode_ids [N]`, plus
  `goal_xy [N, 2]` and `goal_quadrant [N]`.

### Run 4 plan: BC distilled from Jimmy's PPO teacher (built 2026-11-23; ran the same day, results below)
Notebook `notebooks/pusht_maniskill/Train_PushT_VarGoal_BC_from_Jimmy.ipynb`, built by `state_bc/pusht_maniskill/build_notebook_run4.py`, session label `run4_bc_from_jimmy`.

| Item | Run 4 |
|---|---|
| Environment | Jimmy's `PushTVarGoal-v1`, `state_rl/pusht_vargoal.py` copied unchanged from `jimmy-state-rl` at commit c87d8ae |
| Expert | Jimmy's frozen `ppo_vargoal_seed1_50M.pt`, same commit |
| PPO training | none |
| Expert data, BC model, training | unchanged from run 3b: 16,384 episodes with noise 0 / 0.1 / 0.2 / 0.3, MLP 2 × 256, 200k iterations, no DAgger |
| Evaluation | Jimmy's per-quadrant protocol for **both** teachers: 100 episodes per quadrant, quadrant q uses seed base + 1000·q, validation base 1001, test base 5001 (once), freeze bar success-once ≥ 80% in every quadrant |

**How Jimmy's files get into Colab:** the GitHub repo is private, so Colab cannot clone it. The builder reads Jimmy's files with
`git show c87d8ae:<path>` and embeds them in the notebook: the two Python files as `%%writefile` cells, and the arm-pose library (22 KB) and the
teacher (1.1 MB) as base64, each checked against its SHA-256. The notebook is about 1.6 MB as a result.

**Checks in the notebook before any data is collected:**
- `audit`
- Jimmy's own `preflight`: observation layout, per-environment success, partial resets, quadrant restriction
- our `check-env`
- a **re-evaluation of Jimmy's teacher** on his validation and test seeds, printed next to his recorded numbers. The GPU differs (L4 vs his T4),
  so small differences are expected. The notebook stops if the teacher misses the bar in any quadrant.

**Code changes** (`pusht_state_bc.py`):
- `--env-id PushTVarGoal-v1` imports `pusht_vargoal`, and `--goal-quadrants` works with it.
- `rollout` also works on an unwrapped environment, and records each episode's goal position from the goal T when the environment does not
  expose `goal_xy`, so collected data has `goal_xy` and `goal_quadrant` per episode, as in Jimmy's proposed transformer format.
- New `eval-quadrants` subcommand that reproduces Jimmy's protocol: raw environment, no reconfiguration, goals restricted one quadrant at a time.

Offline tests: 28, all passing. The new ones cover the shared environment's options, goal records on an unwrapped environment, and the
per-quadrant protocol (seeds, restriction, restore, freeze bar). The builder check confirms every notebook cell parses and the embedded files
decode to the committed hashes. Not yet run on a GPU.

**Expected:** BC close to Jimmy's teacher (about 90%+ success-once per quadrant) and, unlike run 3b, high success-at-end. Expected time: about 30–40 minutes.

### Run 4 result: BC teacher passes the bar in every quadrant (2026-11-23)
**Drive session:** `state_bc/20261123T230947Z_run4_bc_from_jimmy`. The whole notebook took about **14 minutes** (23:10 to 23:23 UTC, L4), well under the estimate.
Results were read from the Drive files (`teachers/summary.json`, `env_check.json`, `notebook.log`).

**Checks:**
- `audit`: 31-number state with the goal at 21:24, `pd_joint_delta_pos`, 100 steps.
- Jimmy's `preflight`: all 10 checks pass.
- Our `check-env` passes: stand-in T on goal overlap ≥ 0.948, shifted 5 cm ≤ 0.339. Goals span x −0.256 to −0.057 and y −0.199 to 0.198; quadrants 67 / 56 / 72 / 61 of 256.

**Jimmy's teacher reproduced** (100 episodes per quadrant, success-once / success-at-end; Jimmy's Kaggle T4 numbers in brackets):

| Split | Q1 | Q2 | Q3 | Q4 |
|---|---|---|---|---|
| Validation (base 1001) | 91 / 86 [93 / 83] | 96 / 92 [93 / 90] | 92 / 88 [91 / 86] | 95 / 92 [96 / 94] |
| Test (base 5001) | 94 / 88 [94 / 86] | 95 / 95 [97 / 97] | 93 / 91 [92 / 87] | 93 / 92 [90 / 89] |

Every number is within 3 points of his. The episodes are seeded identically, so the small gaps come from GPU physics (L4 vs T4), not a protocol difference.

**Expert data:** 16,384 episodes, 1.64M transitions. Driver success-once by noise level 0 / 0.1 / 0.2 / 0.3: about 94% / 96% / 92% / 76%. Success-at-end by noise level: 90% / 71% / 31% / 14%.
Action noise mostly knocks the T off the goal *after* reaching it, which matters for transformer demos (see below).

**BC training:** 200k iterations in 5.7 minutes. Validation MSE fell from 0.0168 to 0.0031 with no sign of overfitting (train MSE 0.0039).
Closed-loop validation (200 mixed episodes) stayed at 89–94% success-once and 85–89% success-at-end from 25k iterations on. The best checkpoint
scored 94.5% / 89.5%.

**Test** (100 episodes per quadrant, base seed 5001, used once; success-once / success-at-end):

| Teacher | Q1 | Q2 | Q3 | Q4 | Worst once | Mean once / end |
|---|---|---|---|---|---|---|
| PPO (Jimmy, `teachers/ppo_expert.pt`) | 94 / 88 | 95 / 95 | 93 / 91 | 93 / 92 | 93% | 93.8% / 91.5% |
| **BC (distilled, `teachers/bc_teacher.pt`)** | 92 / 90 | 94 / 93 | 89 / 84 | 91 / 88 | **89%** | **91.5% / 88.8%** |

On validation, BC scored 88 / 81, 93 / 93, 91 / 88 and 90 / 88 (worst 88%). Both teachers **pass the 80% freeze bar in every quadrant**.

**Conclusions:**
- **The full-state BC teacher is done.** BC is about 2 points below its expert on average, within the noise of 100 episodes per quadrant (about ±3 points).
  This is the third time distillation without DAgger has matched the expert closely.
- **Success-at-end is solved:** about 89%, against 33% in run 3b, because Jimmy's teacher holds the goal. Demos mostly end with the T on the goal.
- **Q4 is no weaker than the other quadrants** for either teacher, so a transformer failure on Q4 goals will not be explained by weak teachers there.
- **For transformer data, use noise-free teacher rollouts.** The noisy rollouts here are for BC robustness only. With noise 0.2–0.3, most episodes end
  off the goal (success-at-end 14–31%), which would blur the hidden-goal signal in the context.
- Both teachers act almost identically (BC imitates PPO), as expected. They add little variety to the transformer's training mix on their own.

**Should DAgger or more tuning improve it? (discussed 2026-11-23) No; leave the teacher as is.**
- The gap to the expert (about 2 points) is within the noise of 100 episodes per quadrant, and BC cannot exceed its expert, so the most there is to gain is about 2 points.
- In run 2, DAgger added nothing measurable over noisy expert rollouts. The noise injection already covers the off-course states DAgger would add.
- The teacher's job is to clear the bar in every quadrant and give clean demos. It does both. Time is better spent on transformer data collection.
- If the gap ever matters, first evaluate with more episodes (for example 500 per quadrant) to see whether it is real, before changing training.

### Next: the transformer (discussed 2026-11-23)
Both v1 teachers are frozen and in the same environment: Jimmy's PPO and the run 4 BC. `CODEX_CONTEXT.md`'s first experiment is numerical only
("a balanced mixture of PPO and BC prompts"); camera teachers are a later extension. So the transformer can start now, and the full-state pair is
what it needs. No branch has transformer code yet.

**Settle with the group first:**
1. Who builds and trains the transformer (still open).
2. The prompt data format, with Jimmy. Proposed: `.npz` with `obs`, `actions`, `episode_ids`, `goal_xy` and `goal_quadrant`, plus a `teacher` field.
3. The data design:
   - number of training goals (Q1–Q3), validation goals (Q1–Q3) and Q4 test goals
   - episodes per goal
   - support snippet length and how many snippets (`N` ≤ 511 pairs; one 100-step episode is 100 pairs)
   - whether to truncate demos at first success

**Proposed stages:**
1. **Prompt data generator** (teacher side, natural next step for this folder). For each sampled goal (fixed through
   `reset(options=dict(goal_xy=...))` in `PushTVarGoal-v1`) and each teacher, roll out several noise-free episodes from different starts and save
   them grouped by goal. Support and query come from different episodes; labels are the teacher's actions. Drop `extra/goal_pos` (21:24) only
   when building prompts, so the teachers still see the goal. Separate goal sets for train (Q1–Q3), validation (Q1–Q3) and test (Q4).
2. **Transformer training** to the spec (GPT-2, 12 layers, width 256, 8 heads, one token per state or action, query-action MSE), with prompts
   sampled on the fly from stage 1's data.
**Time estimate (2026-11-23, rough, not measured; Nathan will train it):**
- The model is small: about 9.5M parameters.
- Cost per step depends mostly on prompt length: `N` = 64 pairs is 129 tokens, `N` = 200 is 401 tokens.
- On an L4 with batch 64, expect roughly 0.03–0.1 s per step. That makes 100k steps about 1–3 hours. Garg's 500k steps would be about 5–14 hours,
  too long for one Colab session, so checkpoint to Drive and support resuming.
- Prompt data: about 10 minutes, scaled from run 4's collection speed.
- Closed-loop evaluation: about 15–30 minutes for all conditions.
- Plan: a 30-minute pilot first, checking that correct-goal context beats wrong-goal context; then about 100k steps. First full pass: about 2–4 hours
  of GPU time. Measure steps per second in the pilot before committing to a longer run.

3. **Frozen closed-loop evaluation:** unseen Q1–Q3 goals and Q4 goals; correct-goal, wrong-goal and no context; context-size sweep. Plus the
   baseline from `CODEX_CONTEXT.md`: goal-conditioned BC trained on Q1–Q3 data only, given the goal estimated from a demo's final T pose.

### Transformer v1: built (2026-11-23, not yet run)
Nathan trains it. Notebook [`notebooks/pusht_maniskill/Train_PushT_ICL_Transformer.ipynb`](../notebooks/pusht_maniskill/Train_PushT_ICL_Transformer.ipynb), built by
`state_bc/pusht_maniskill/build_notebook_icl.py`; code in [`pusht_icl.py`](pusht_icl.py), with subcommands `collect`, `train`, `offline` and `eval`.

**What it is trained on:**
- **Teachers:** the two frozen full-state teachers in `PushTVarGoal-v1`, Jimmy's PPO and the run 4 BC, read from the run 4 Drive folder. Half
  the prompts come from each.
- **Demonstrations:** noise-free; 10 episodes per goal and teacher, from different starts, with the same goals for both teachers.

| Split | Goals | Quadrants | Use |
|---|---|---|---|
| `train` | 2,048 | Q1–Q3 | training prompts |
| `val` | 128 | Q1–Q3, unseen | checkpoint selection |
| `test_in` | 128 | Q1–Q3, unseen | final test |
| `test_q4` | 128 | Q4 | final test, held-out quadrant |

- **One prompt:** one teacher and one goal. It holds `k` ∈ {0, 1, 2, 4, 8} whole demonstration episodes (the same `k` within a batch, chosen at
  random per batch). Each episode is subsampled every 4th step and always includes the final step, so the final T pose is in the context: 25 pairs
  per episode, at most 200 pairs (401 tokens). Then one **query state from a different episode** of the same teacher and goal. The target is the
  teacher's action there. Successful demonstrations are used first.
- **The goal is hidden:** fields 21:24 are removed from every state the transformer sees (28 numbers instead of 31). Teachers still see the
  goal when generating data. Robot state and T pose stay.
- **Model, to `PushT_ICL_Transformer_Spec.md`:** Hugging Face `GPT2Model`, 12 layers, width 256, 8 heads, `gelu_new`, no dropout, learned
  positions, 1,024 positions; one linear projection per state or action token and a linear action head; 9.75M parameters, random init.
  States are normalized with training statistics.
- **Training:** query-action MSE, AdamW 1e-4 (1,000-step warmup, cosine to 10%), batch 64, gradient clip 1.0, bf16 autocast,
  100k steps.
- **Validation:** every 2,500 steps, validation action MSE per `k`, with correct-goal vs wrong-goal demonstrations on identical queries.
  `best.pt` has the lowest mean correct-goal (or no-context) error.
- **Resuming:** `last.pt` holds model, optimizer and sampler state, in a fixed Drive folder (`icl_runs/transformer_v1_seed0/`), so rerunning the
  notebook continues an interrupted run.

**Evaluation (frozen weights, unseen goals):**
- **Action error:** teacher-forced, per `k`, correct vs wrong goal, on `val`, `test_in` and `test_q4`.
- **Closed loop:** 128 goals × 4 new starts per split, demonstrations from PPO or BC, `k` ∈ {0, 1, 2, 4, 8}, correct-goal vs wrong-goal (the
  demonstrations of another goal from the same split and teacher), no context at `k = 0`. All conditions share the same starts (same seeds and
  goals). The two teachers, which see the goal, run on those starts too as the reference.
- Not included yet: the goal-estimate baseline (BC trained on Q1–Q3 data, given the goal from a demonstration's final T pose).

**Pilot first:** 3,000 steps, then the action-error gap between correct-goal and wrong-goal demonstrations on validation goals, plus a small
closed-loop check. Training prints it/s and an ETA, so the pilot measures the real speed.

**Changes elsewhere:** `pusht_state_bc.rollout` accepts `reset_options` (to fix goals) and, when labeling, returns each episode's first-success
step and success-at-end.

**Offline tests:** `test_icl_offline.py`, 13 tests. They cover:
- the goal is hidden
- snippets end at the final step
- prompts come from one teacher and one goal, with the query from a different episode
- wrong-goal prompts keep identical queries
- successful demonstrations come first
- model shapes, save/load, and that the actor ignores the goal fields
- a tiny model trained on CPU learns to use the context (correct-goal error below half of wrong-goal and no-context error)
- resuming
- `collect` groups episodes by goal

All 41 tests in both files pass. Not yet run on a GPU.

**Design choices to revisit after the pilot:**
- Whole subsampled episodes as snippets, rather than truncating at first success.
- One query per prompt, as in the spec, rather than predicting at every state token (more data per step).
- 2,048 training goals.
- The stride of 4.

### Transformer v1: progress check (2026-11-24, during training)
**Session** `20261123T234841Z_icl_transformer_v1`; training run in `icl_runs/transformer_v1_seed0/`.

**Demonstrations (collected, cached in `icl_data_v1/`)** — success-once / at-end, noise-free:

| Split | PPO | BC |
|---|---|---|
| train (2,048 goals × 10) | 93.8% / 89.3% | 93.1% / 86.8% |
| val | 93.5% / 87.1% | 92.2% / 84.8% |
| test_in | 94.1% / 91.1% | 93.4% / 87.7% |
| test_q4 | 94.5% / 93.4% | 92.7% / 90.5% |

**Pilot (3,000 steps):**
- **Speed:** 7.3–8.8 it/s (about 7.7) on the L4, so 100k steps take about 3.6 hours. That is longer than the 1–3 hour estimate, mostly
  because of 401-token prompts at `k` = 8.
- **Validation action error (MSE), correct-goal vs wrong-goal demonstrations:**

| Step | k = 0 (none) | k = 1 | k = 2 | k = 4 | k = 8 |
|---|---|---|---|---|---|
| 1,000 | 0.0250 | 0.0249 / 0.0275 | 0.0231 / 0.0258 | 0.0214 / 0.0236 | 0.0241 / 0.0263 |
| 2,000 | 0.0182 | 0.0184 / 0.0208 | 0.0168 / 0.0194 | 0.0150 / 0.0172 | 0.0173 / 0.0200 |
| 3,000 | 0.0157 | 0.0152 / 0.0189 | 0.0142 / 0.0181 | **0.0128** / 0.0163 | 0.0144 / 0.0182 |

  **The ICL signal is there:** with any context, correct-goal demonstrations beat wrong-goal ones by 18–27%, and `k` = 4 correct beats no
  context by 18%. `k` = 8 is worse than `k` = 4 so far; longer prompts may need more training.
- **Closed loop (64 validation goals × 2 starts, PPO demonstrations):** 0% for `k` = 0, `k` = 4 correct and `k` = 4 wrong. The teachers on the
  same starts scored 94% (PPO) and 91% (BC). This was expected this early: the transformer's action error (0.013) is about 4× the run 4 BC
  teacher's validation error (0.003), and small per-step errors compound over 100 steps.

**Full run (from checkpoint timestamps, because the logs had not synced to Drive):**
- Started about 00:04 UTC. The first checkpoint (2,500 steps) was at 00:09.
- `last.pt` was last saved at 01:34, so about 40k steps were done by then.
- `best.pt` last improved at 01:28, so validation error was still falling.
- Expected end about 03:45 UTC, plus about 30 minutes of final evaluation.

**Second check at about 95k steps (Drive revision history of the checkpoints, about 03:38 UTC):**
- `last.pt` has 38 saves, one per evaluation: 2,500 through 95,000 steps, about 5.6 minutes (≈7.4 it/s) apart.
- `best.pt` was rewritten at 33 of those 38 evaluations. It did not improve at 40k, 65k, 77.5k, 80k or 95k steps.
- Its last improvement was at 92.5k (03:32 UTC), so the validation action error (mean of correct-goal and no-context MSE) was still
  creeping down late in the cosine schedule, with no sign of overfitting.
- Not visible from Drive: the actual MSE values, the correct-vs-wrong gap and closed-loop success. They need the synced log or the
  final evaluation.

**Training finished (2026-11-24, about 03:48 UTC; `train_log.jsonl` synced on close).** Validation action error (MSE), correct-goal /
wrong-goal demonstrations:

| Step | k = 0 (none) | k = 1 | k = 2 | k = 4 | k = 8 |
|---|---|---|---|---|---|
| 2,500 | 0.0194 | 0.0172 / 0.0216 | 0.0166 / 0.0214 | 0.0154 / 0.0199 | 0.0176 / 0.0220 |
| 10,000 | 0.0104 | 0.0087 / 0.0352 | 0.0075 / 0.0410 | 0.0068 / 0.0442 | 0.0078 / 0.0442 |
| 30,000 | 0.0072 | 0.0044 / 0.0723 | 0.0038 / 0.0814 | 0.0033 / 0.0904 | 0.0038 / 0.0882 |
| 50,000 | 0.0059 | 0.0031 / 0.0937 | 0.0027 / 0.1058 | 0.0024 / 0.1144 | 0.0027 / 0.1114 |
| 70,000 | 0.0049 | 0.0023 / 0.1108 | 0.0020 / 0.1233 | 0.0018 / 0.1340 | 0.0021 / 0.1287 |
| 90,000 | 0.0044 | 0.0020 / 0.1161 | 0.0018 / 0.1285 | 0.0016 / 0.1393 | 0.0017 / 0.1335 |
| **100,000** | **0.0044** | **0.0020** / 0.1164 | **0.0017** / 0.1300 | **0.0015** / 0.1399 | **0.0017** / 0.1343 |

- **`best.pt` is the 100k checkpoint** (validation score 0.00227, the lowest of all 40 evaluations), so `best.pt` and `final.pt` match in quality.
- **Strong ICL signal:** at `k` = 4, correct-goal demonstrations give 0.0015 and wrong-goal ones 0.140, about 90× worse. The model follows
  the goal the demonstrations show. Wrong-goal error *rose* throughout training, as it committed more to the context.
- **Context helps:** `k` = 4 correct is about 3× better than no context (0.0044). `k` = 8 is now close to `k` = 4 (0.0017 vs 0.0015).
- **Compared with the pilot:** action error is about 9× lower than the pilot's 0.013 (which gave 0% closed loop) and about half the
  run 4 BC teacher's validation error (about 0.003, a different but comparable data set). This makes a decent closed-loop result
  plausible. The final evaluation (test splits, closed loop) is the real test.

**Final evaluation, part 1: action error on unseen goals** (`final_eval/action_error.json`, `best.pt` = 100k). Correct-goal / wrong-goal:

| Split | k = 0 (none) | k = 1 | k = 2 | k = 4 | k = 8 |
|---|---|---|---|---|---|
| val | 0.0045 | 0.0019 / 0.117 | 0.0017 / 0.128 | 0.0015 / 0.135 | 0.0017 / 0.127 |
| test_in (Q1–Q3) | 0.0044 | 0.0020 / 0.125 | 0.0017 / 0.137 | **0.0016** / 0.142 | 0.0018 / 0.134 |
| test_q4 (held out) | 0.0076 | 0.0031 / 0.077 | 0.0029 / 0.082 | **0.0027** / 0.088 | 0.0041 / 0.085 |

- **No overfitting to training goals:** test_in matches val.
- **Q4 generalizes, with a cost:** k = 4 error is about 1.7× in-distribution, but still about 3× better than no context and about 30× better
  than wrong-goal demonstrations. So the model reads held-out goals from the demonstrations. It does not fall back to a Q1–Q3 habit.
- **Q4's wrong-goal error is lower** (0.088 vs 0.142), probably because the wrong goal is another Q4 goal, so it is closer than
  across Q1–Q3.
- **k = 8 degrades most on Q4** (0.0041 vs 0.0027 at k = 4): longer prompts generalize worse out of distribution.
- **Decision table:** the bottom row (correct about equal to wrong) is ruled out. The choice between "keep v1" and "noisy-query fine-tune"
  waits for the closed-loop results.

**Final evaluation, part 2: closed loop, test_in** (128 goals × 4 starts = 512 episodes per cell; read from the Colab output while
test_q4 was still running). Success-once / success-at-end:

| Context | k = 0 (none) | k = 1 correct / wrong | k = 2 correct / wrong | k = 4 correct / wrong | k = 8 correct / wrong |
|---|---|---|---|---|---|
| PPO demos | 1% / 0% | **90% / 82%** · 2% / 1% | **92% / 88%** · 2% / 1% | **91% / 88%** · 1% / 1% | **92% / 89%** · 2% / 1% |
| BC demos | 1% / 0% | **91% / 84%** · 2% / 0% | **92% / 88%** · 2% / 1% | **92% / 88%** · 2% / 1% | **90% / 84%** · 1% / 1% |

Teachers, which see the goal, on the same starts: PPO 94% / 89%, BC 92% / 86%.

- **v1 works in closed loop:** with correct-goal demonstrations the transformer matches the teachers (within about 2 points of PPO and level
  with BC), without ever seeing the goal.
- **ICL in control, cleanly:** wrong-goal demonstrations give 1–2% and no context 0–1%. Success comes entirely from the context.
- **One demonstration is nearly enough:** k = 1 already reaches 90%; k ≥ 2 adds a few points at the end.
- **The noisy-query fine-tune is not needed** for in-distribution goals. The compounding-error worry from the pilot did not materialize
  once action error dropped about 9×.
- **First test_q4 cell:** PPO context, k = 0: 0% / 0%; k = 1 correct: 86% / 63%. Held-out goals are mostly reached, but holding
  the T there is weaker. Rest pending.
- **test_q4 headline (reported by Nathan from the Colab output):** success-at-end about 67%, compared with the teachers' 90–93% on Q4
  demonstrations. `closed_loop.json` on Drive held only test_in when checked (04:04 UTC); add the full Q4 table when it syncs.
- **Verdict (2026-11-24):** v1 is the main result. Freeze it, with no retraining from scratch.
  - In distribution, ICL in control matches the teachers.
  - On held-out Q4, it still works far above the controls but loses about 20–25 points at the end. Episodes mostly reach the goal
    (success-once is high) and then fail to hold the T.
  - That "reaches but doesn't hold" pattern is what the noisy-query fine-tune targets (recovering from its own drift near the goal), so
    v1b is now an optional experiment aimed at the Q4 gap, not a rescue. Report it as a separate row if run. Its training goals stay Q1–Q3.

**Final evaluation, part 3: closed loop, test_q4 (held-out quadrant)** (`final_eval/closed_loop.json`, complete 04:19 UTC; 512 episodes
per cell). Success-once / success-at-end:

| Context | k = 0 (none) | k = 1 correct · wrong | k = 2 correct · wrong | k = 4 correct · wrong | k = 8 correct · wrong |
|---|---|---|---|---|---|
| PPO demos | 0.2% / 0% | **86% / 63%** · 3% / 0% | **89% / 67%** · 4% / 0% | **86% / 67%** · 4% / 0% | **90% / 65%** · 4% / 0% |
| BC demos | 0.2% / 0% | **86% / 58%** · 3% / 0% | **89% / 66%** · 5% / 1% | **89% / 64%** · 4% / 0% | **89% / 64%** · 3% / 0% |

Teachers on the same starts: PPO 95% / 93%, BC 95% / 94%.

- **Reaching transfers to the held-out quadrant:** success-once is 86–90%, only 5–9 points below the teachers.
- **Holding does not:** success-at-end is 58–67%, about 27 points below the teachers. In-distribution, the once-to-end drop is 3–8 points;
  on Q4 it is about 22. On roughly a quarter of Q4 episodes the transformer gets the T onto the goal and then pushes it back off.
- **ICL is still clean on Q4:** wrong-goal 3–5% / 0–1%, no context 0.2% / 0%.
- **k does not close the gap:** at-end success plateaus at k = 2 (66–67%). More demonstrations of the new goal do not teach fine control near it.
- **Final verdict:** v1 is frozen as the main result. The Q4 holding gap is the headline limitation, and the noisy-query fine-tune (v1b)
  is the natural, optional experiment against it.

**Comparison with Jimmy's two-seed transformer run (2026-11-24, from his PDF summary; branch `jimmy-state-rl`, `state_icl/`):**

| | Nathan v1 (1 seed) | Jimmy (mean of 2 seeds) |
|---|---|---|
| Training | 100k steps, warmup + cosine to 10%, bf16, L4 | 50k steps, constant lr 1e-4, fp16, T4 |
| Validation MSE at k = 4: correct / wrong / none | 0.0015 / 0.14 / 0.0044 | 0.004–0.006 / 0.08–0.12 / 0.009–0.012 |
| Q1–Q3, k = 4, PPO / BC demos (once / end) | 91% / 88%, 92% / 88% | 83% / 68%, 84% / 67% |
| Q4, k = 4, PPO / BC demos (once / end) | 86% / 67%, 89% / 64% | 78% / 56%, 77% / 55% |
| Wrong-goal / no demos | 1–5% / 0–1% | 2–4% / 0–1% |

Same architecture, teachers, goal splits and evaluation protocol. Teacher success on the evaluation starts matches exactly (94 / 92 / 95 / 95),
so the closed-loop numbers are directly comparable.
- **Both runs show the same qualitative result:** clean ICL in control, k = 1 gives most of the effect, PPO and BC demos are
  interchangeable, wrong-goal error rises during training, and Q4 reaches but holds worse.
- **v1 is stronger everywhere,** by about 8 points success-once and about 20 points success-at-end in distribution. That fits the
  error-threshold story: about 3× lower action error buys far better holding at the goal.
- **Not a controlled comparison.** Steps, learning-rate schedule, precision and codebase all differ. At 50k steps v1's validation MSE
  was already 0.0024, so steps alone probably don't explain the gap. The decaying learning rate (and possibly fp16 vs bf16) likely matters.
- **Jimmy's seeds expose a risk in v1's numbers:** his Q4 success-at-end was 41% for seed 0 vs 72% for seed 1, with success-once stable.
  v1 is a single seed, so its 64–67% Q4 at-end could be anywhere in that range. The spec asks for 3 seeds.
- **Suggested team plan:** one recipe (v1's schedule, 100k steps) for 3 seeds. Either Nathan runs seeds 1–2 with `pusht_icl.py` (about
  3.6 h each on an L4), or Jimmy reruns with this schedule, as his PDF proposes. Report mean ± spread.

**Report draft readiness (2026-11-24; draft due on CMT 11:59 pm, NeurIPS style, 5–10 pages):**
- **Have:**
  - main result with controls
  - validation-loss curve
  - Q4 held-out result
  - an independent replication (Jimmy's run)
  - hyperparameters, mostly taken from Garg et al.'s GPT-2 setup
- **Gaps against the course guidelines:**
  - error bars: one seed, and only aggregate rates were saved, so binomial intervals per cell for now; seeds 1–2 later
  - training-loss curve: printed to stdout and `notebook.log` only, not in `train_log.jsonl`
  - results and plotting script not in the repo: the evaluation JSONs live only on Drive, and the guidelines require that reviewers
    can regenerate every plot and table
  - goal-estimate baseline missing
  - controlled-comparison commentary: the Jimmy comparison changes several things at once
- **Draft plan:** mark seeds and the baseline as in progress. Use binomial 95% intervals and say they ignore per-goal clustering. Commit the
  result files plus a figure script.

**Novelty and broader meaning (discussed 2026-11-24, while test_q4 finished):**
- **The core idea is not new.** Demonstration-conditioned policies go back at least to one-shot imitation learning (Duan et al., 2017).
  Related transformer work includes Prompt-DT, Algorithm Distillation, Decision-Pretrained Transformers and in-context robot
  transformers. Verify citations before the write-up.
- **The contribution is a clean, controlled study.** It follows Garg et al.'s function-class style, moved to closed-loop continuous
  control:
  - a hidden task variable
  - correct, wrong and no-context controls that isolate context use (90% vs 1–2% vs 0–1%)
  - a held-out goal region
  - a comparison with the goal-seeing teacher
- **Takeaways:**
  1. A demonstration can replace explicit goal specification at no cost in distribution.
  2. The policy commits fully to its context. Wrong demonstrations are followed confidently, so the prompt is a strong control
     channel and also a risk.
  3. Offline error has a closed-loop threshold: 0.013 gave 0%, 0.0015 matched the teachers.
  4. Out of distribution, coarse behavior (reaching) transfers better than precision (holding).
- **Caveat:** k = 1 is nearly enough, so this is close to goal retrieval from the final T pose. The goal-estimate baseline is needed to
  say more.
- **Ideas that would make it more interesting:**
  - **Task-diversity sweep:** train with 16 / 64 / 256 / 2,048 goals and measure when Q4 generalization emerges (memorization vs ICL,
    as in Raventós et al., 2023).
  - **Hidden variables the final state does not reveal:** dynamics such as T mass or friction, or the goal orientation.
  - **Imperfect demonstrations:** noisy or failed demonstrations in the context.

**Monitoring gap found:** `train_log.jsonl` and `notebook.log` stay open for the whole training step. Drive uploads them only when they
close, so live progress is visible only in the Colab cell output. Fix later: open, append and close the log at every evaluation.

**Main risk for closed-loop success, and the likely fix:**
- **Risk:** every query state comes from a clean, noise-free teacher episode, so the transformer never learns to recover from its own
  mistakes. This is exactly run 1's failure (19% with clean demonstrations only). Run 2 reached 98% by adding noisy-driver rollouts labeled
  by the clean teacher.
- **Fix if the full run's closed loop stays low ("v1b"):** keep the support demonstrations clean, but draw **query** states from teacher
  rollouts with action noise (0.1–0.3), labeled with the teacher's clean action.
  - It needs a second data collection (`collect` with a noise option for query episodes) and a retrain.
  - It changes nothing about the hidden-goal design.
  - **No need to retrain from scratch (discussed 2026-11-24).** Fine-tune from v1's `best.pt`:
    - weights only, with a fresh optimizer, in a new run folder
    - a lower learning rate (about 3e-5) with a short warmup, because Jimmy's PPO continuation collapsed when a fresh Adam restarted at full rate
    - about 20–30k steps (45–65 minutes), with queries mixed about 50/50 clean and noisy so it keeps what it learned
  - Needs a small code addition (`train --init-from`) and the extra noisy collection (about 10 minutes, cached).
  - For the write-up, a from-scratch run on the final recipe is cleaner. Do it later if time allows, or report the two-stage training as it is.

### Pre-run assessment (2026-11-23, before running)
The overall design is sound: the hidden goal forces context use, and Q4 goals test generalization. Risks, most likely first:
1. **PPO may not reach 80% in 50M transitions.** The task is now harder (moving goals and varied tip starts), and the fixed-goal
   camera PPO needed about 10M transitions before any success. If `eval_success_once_mean` is still near zero around 20–25M,
   expect to need about 100M or more, or a staged start (fixed tip first). The notebook's 80% gate stops before BC if so.
2. **First contact with real kinematics.** The inverse-kinematics code assumes the chain's root sits at the robot base (−0.615, 0, 0)
   and uses `pytorch_kinematics` calls not exercised offline. A mistake shows up immediately in `check-env` (crash, large tip gap,
   or high fallback rate), so it costs minutes, not a PPO run.
3. **100-step episodes** may be tight when the tip starts far from the T and the goal is far from the T. Watch steps-to-success.
4. **Corners of the ±15 cm tip square may be unreachable** with a downward stick; that shows up as fallbacks in `check-env`.

Research-level points to keep in mind:
- **Goal inference may be easy.** With a fixed goal rotation, the final T pose in a successful demo nearly is the goal. The transformer
  can succeed by reading it, so the explicit "estimate goal from final T pose" baseline may match it. That still counts as ICL.
  But the expert's success-at-end is only about 70%, so roughly 30% of demos end with the T pushed back off the goal; truncating demos at
  first success, or filtering, would make the context cleaner.
- **Q4 is closer to recombination than extrapolation.** Q4 goals have +x offsets (seen in Q1) and −y offsets (seen in Q3), and all goals
  lie within a 20 cm square, smaller than the T itself. This is a mild OOD test; describe it that way, or widen the goal square later.
- **PPO and distilled BC behave almost alike,** so the "balanced mixture of PPO and BC prompts" adds little teacher variety. Goal variety does the work.

### Idea: also vary the goal T's orientation (discussed 2026-11-23, deferred)
The movable T's *start* rotation is already random; only the *goal* rotation is fixed. Varying it would make the hidden goal
richer (x, y and angle), give more task variety, and allow an orientation hold-out. Reasons to wait:
- `CODEX_CONTEXT.md` fixes target orientation for the first numerical experiment.
- PPO reaching the goal reliably is already the main risk; rotating the T into arbitrary angles is much harder and may not fit in 100 steps.
- Code changes needed: the dense reward's rotation term uses the fixed `goal_z_rot` (must become per-episode), and the goal pose and
  success transform must carry each episode's rotation.
- It would not make goal inference harder in principle: the final T pose in a successful demo still reveals the whole goal.

Suggested path: run v1 with fixed rotation; if PPO handles moving goals comfortably, add a rotation range (for example ±45° first,
widening later) as a v2 axis, possibly with its own hold-out range.

**As an OOD hold-out axis** (follow-up, 2026-11-23): a good test, plausibly stronger than the Q4 position hold-out, because the
pushing strategy changes with the target angle (which way and how far to turn the T), not just where to push.
- **Gap vs beyond:** on a full circle, a held-out arc (say 270°–360°) sits between seen angles on both sides, so it is a gap in coverage.
  For genuine extrapolation, train on a limited range (for example ±30°) and test beyond it (for example 30°–60°).
- **Teachers must see the goal angle:** state observations include only the goal's *position* (`extra/goal_pos`), not its rotation.
  Goal-conditioned teachers would need the goal angle added to their observation (for example as sin/cos). The transformer would still hide it.
- **Teachers train on the full range;** only the transformer's training goals exclude the held-out angles.
- **Keep axes separate in testing,** as with the start hold-out: in-distribution, position hold-out only, angle hold-out only, and both.

## Decisions log

| Date | Decision | Reason |
|---|---|---|
| 2026-11-22 | ManiSkill `PushT-v1` instead of Gym-PushT | Group decision; articulated arm, GPU simulation, released experts |
| 2026-11-22 | `obs_mode="state"` is "full state": numbers only, no images | Full state vs camera is the modality comparison; Izat and Neil do camera |
| 2026-11-22 | `pd_joint_delta_pos` for all four people | Group decision; one action format keeps the state vs camera comparison clean. Neil's branch file still says `pd_ee_delta_pos` and is out of date. |
| 2026-11-22 | ManiSkill v3.0.1 (commit `a4a4f92`) with Neil's install recipe | Identical simulator code across teachers |
| 2026-11-22 | BC trains on the released PPO demos first | Available immediately; tests the pipeline before teacher diversity work |
| 2026-11-22 | Outputs in Nathan's Google Drive under `182_final_project/state_bc/` | Each person saves to their own Drive; results get compiled later |
| 2026-11-22 | Teacher: MLP 2 × 256 ReLU, tanh output, MSE | Matches the proposal's BC teacher |
| 2026-11-22 | Hyperparameters: Adam 3e-4, batch 1024, 100k iterations | Same as ManiSkill's BC baseline; not tuned |
| 2026-11-22 | Features with std < 1e-3 are centered, not scaled | The spec's 1e-6 floor would amplify simulator noise on near-constant fields like the goal position |
| 2026-11-22 | Checkpoints chosen on validation seeds; test seeds used once at the end | Never select on test data |
| 2026-11-22 | Run 2 adds expert rollouts and DAgger, other settings unchanged | Run 1 diagnosis: overfitting and compounding errors |
| 2026-11-22 | No Claude co-author lines in commits | Nathan's preference |
| 2026-11-22 | Accept run 2's round 2 checkpoint as the first full-state BC teacher | 98% / 78% on test seeds, matching the expert's 100% / 72% |
| 2026-11-22 | Treat DAgger as optional for future expert-distilled BC teachers | Run 2 round 0 (no DAgger) already matched the expert; later rounds were within noise |
| 2026-11-22 | **v1 of the project focuses on out-of-distribution tests**; Garg-style parameterized policy families are deferred | Group decision. Izat is updating the repo's project context to match; BC work waits for that update. |
| 2026-11-23 | **v1 design adopted: variable-goal Push-T** (`CODEX_CONTEXT.md` on main, commit 9915e87) | Teachers are goal-conditioned (see goal) and trained on goals in Q1–Q4. The transformer never sees the goal and trains on Q1–Q3 goals only; the OOD test is Q4 goals. Hidden goal makes context necessary. |
| 2026-11-23 | Train a goal-conditioned PPO expert inside the BC notebook | Not blocked on Jimmy; his PPO can replace it later |
| 2026-11-23 | Default quadrants: goals within ±10 cm of PushT-v1's goal, quadrants by sign of the offset | No group definition yet; easy to change |
| 2026-11-23 | No DAgger for the variable-goal BC teacher | Run 2 showed it added nothing measurable |
| 2026-11-23 | Randomize the stick-tip start (±15 cm, by quadrant, independent of the goal) | `CODEX_CONTEXT.md` puts starts in Q1–Q4; also enables start hold-outs. Not an anti-cheating measure: the hidden goal is. |
| 2026-11-23 | Run 3b: warm-start PPO from the released fixed-goal expert, 4,096 envs, learning rate 1e-4 | Run 3's from-scratch PPO stalled at 4–11%; Jimmy's PPO status unknown, so train now rather than wait |
| 2026-11-23 | **Accept run 3b's teachers as the variable-goal full-state teachers** (`teachers/ppo_expert.pt`, `teachers/bc_teacher.pt` in session `20261123T213152Z_run3b_warmstart`) | Test success-once 98.5% (PPO) and 99% (BC), at least 96% in every quadrant including Q4 |
| 2026-11-23 | Use success-once as the competence measure; consider truncating transformer demos at first success | Run 3b teachers reach the goal reliably but end on it only about 30% of the time |
| 2026-11-23 | **Freeze run 4's BC teacher as the full-state BC teacher** (`teachers/bc_teacher.pt` in session `20261123T230947Z_run4_bc_from_jimmy`) | Test success-once 89–94% in every quadrant (bar 80%), about 2 points below Jimmy's PPO; success-at-end 84–93% |
| 2026-11-23 | **Use Jimmy's `PushTVarGoal-v1` and his frozen PPO teacher; run 4 distills the BC teacher from it** | One shared environment for all transformer data; PPO is Jimmy's role and BC is distilled from it; his teacher holds the goal (at-end about 90%) and his goal region is wider. Run 3b's teachers are kept as a record, not used for transformer data. Cross-evaluation skipped for now. |
| 2026-11-24 | **The v1 report uses only the two full-state teachers: Jimmy's PPO and Nathan's distilled BC.** The camera-observation teachers (Izat, Neil) are future work | They are the only teachers trained on `PushTVarGoal-v1` so far. Both transformer runs (Nathan v1, Jimmy two-seed) already use exactly these two, so no new training is needed for the draft |
| 2026-11-24 | **PPO and BC are meant to be separate function classes; the full-state BC teacher will later be retrained on real demonstration data in sim, not distilled from PPO** (Nathan) | v1's BC is distilled from the PPO teacher, so the two classes are nearly identical by construction (closed-loop results agree within 1-3 points). That makes v1 a degenerate case of the two-class question. An independently trained BC teacher makes the classes genuinely different. Open: the demonstration source for PushTVarGoal-v1 goals (ManiSkill's released Push-T demos are fixed-goal), and retraining the transformer on the new BC data. |

## v1 plan: variable-goal Push-T (from `CODEX_CONTEXT.md`, 2026-11-23)

**Question:** can a frozen transformer infer an unfamiliar Push-T goal from demonstrations and control the robot to it,
without goal coordinates or weight updates? Target position varies; target orientation stays fixed for now.

**What this means for the BC teacher:**
- **Goal-conditioned BC:** same idea as run 2, but the expert is a goal-conditioned PPO teacher (Jimmy) trained on random
  starts and goals in Q1–Q4. The context calls the pair "PPO and distilled BC". The released fixed-goal expert no longer applies.
- The BC input keeps `extra/goal_pos` (indices 21:24), which now varies. The current normalization only centers it, because it was constant in runs 1–2; with varying goals it will be scaled normally.
- **Validate per quadrant:** report success separately for goals in Q1, Q2, Q3 and Q4, then freeze the teacher before any transformer data is collected.
- **Goal-estimate baseline (likely BC work):** a goal-conditioned BC trained only on Q1–Q3 source data, given a goal estimated
  from the final block pose of a successful demonstration.
- **Transformer data:** per prompt, one expert and one goal, several episodes from different starts; support and query from different episodes;
  teacher actions as labels. Transformer inputs drop the goal fields; robot state and block pose stay.

**Environment work needed first (shared by everyone).** In ManiSkill v3.0.1, `PushT-v1` hard-codes the goal:
- `goal_offset` and `goal_z_rot` are class constants. `_initialize_episode` always places the goal T there.
- `world_to_goal_trans`, which the **success check** uses, is computed once in `_load_scene` as a single matrix.
  A variable goal needs a per-environment transform, recomputed at every reset. Otherwise success is measured against the old goal.
- The dense reward's translation term already reads the goal T's live pose, but its rotation term uses `goal_z_rot` (fine while orientation is fixed).
- Start positions: the T spawns in a fixed box relative to the goal, and the stick tip starts at a fixed point.
  The plan randomizes both across Q1–Q4.
- Episodes are 100 steps; farther start-to-goal distances may need a longer limit.

**Open questions:** where the quadrant origin is and what the reachable sampling region is; who writes the shared variable-goal environment;
when Jimmy's goal-conditioned PPO will be ready; whether the goal-estimate baseline is part of the BC work.

**Idea under discussion (2026-11-23): also hold out Q4 *starts* during transformer training.** `CODEX_CONTEXT.md` currently
holds out Q4 *goals* only and lists start hold-outs as a later experiment. Assessment:
- Not a bad idea, but **don't apply both hold-outs to one test set.** If the transformer fails on "Q4 start + Q4 goal", you cannot
  tell which unfamiliarity caused it. Use separate test cells: Q1–3 start + Q1–3 goal (in distribution), Q1–3 start + **Q4 goal**,
  **Q4 start** + Q1–3 goal, and Q4 start + Q4 goal.
- **They test different things.** A goal hold-out tests in-context goal inference (the context is the only source of the goal).
  A start hold-out tests whether the learned "act toward the inferred goal" behavior extends to unfamiliar states, which is mostly
  generalization of the weights, unless the model learns to copy how support demos from nearby states behaved.
- **A start hold-out is leaky:** trajectories from Q1–Q3 starts still pass through Q4 states. It holds out initial configurations,
  not Q4 states, so describe it that way.
- **Define "start in Q4":** by the T-block's starting position, the stick tip's, or both.

## Ideas and open questions

### ICL context and DAgger (answered 2026-11-22)
**Do DAgger states or expert labels go into the transformer's context?** No. DAgger only changes how *this teacher is
trained*. Once trained, the BC teacher is a fixed function from state to action, and that function is what the
transformer must infer. ICL data comes from rolling out the **finished BC teacher itself** and recording **its own actions**.
Putting the PPO expert's labels in the context would show the transformer a different policy, the expert,
not the teacher being queried. The `collect` command currently always labels with the expert; ICL rollout collection
will need a mode where the teacher both drives and labels.

### Making many different teachers
The goal is teachers that all succeed but choose consistently different actions in the same state. Neil found that
short fine-tunes of one parent PPO policy stayed almost identical (contact points about 4 mm apart, routes about 1 mm apart).
- **BC distilled from each of Jimmy's state PPO teachers:** cheap, inherits his diversity, gives matched BC/PPO pairs. Depends on Jimmy.
  The same `collect` + DAgger code works with any of his checkpoints as the expert.
- **BC on strategy clusters of demos:** group demos by how they push (first contact side, approach direction, push order).
  Do not group by start position, which makes teachers that cover different regions instead of acting differently in the same state.
- **Procedural family:** one base policy plus a parameter z, for example a posture preference in the arm's redundant
  joint directions that changes joint actions without changing the stick tip's motion. Unlimited, controllable teachers,
  closest to Garg's random functions, but synthetic, so an extra experiment rather than a replacement.
- **For Jimmy:** independent from-scratch PPO seeds (state PPO is cheap) and strong reward differences.
- **Caveat:** DAgger toward one expert makes BC teachers more alike. Fine for proving the pipeline, not for diversity.

### Checks before scaling up the teacher count
- Competence: success-once on fixed seeds above an agreed bar.
- Action differences between teachers on a shared set of states.
- Identifiability: a small classifier that guesses the teacher from a short snippet. If it cannot, the transformer cannot use context either.

### Number of teachers vs task diversity (discussed 2026-11-22)
Garg's models each trained on one function class, but drew a **new random function for every prompt**
(roughly 30 million per model). Raventós et al. (2023) found that with a *finite* pool of tasks, a transformer only learns a general
in-context algorithm past a diversity threshold (thousands of tasks in their linear-regression setup). Below it, it memorizes the pool.
With tens of trained teachers, ours will likely learn to recognize training-like teachers rather than infer arbitrary new ones.
Options: frame the claim around a small family and report performance vs number of training teachers; add a procedural family for Garg-scale diversity; or both.
(The paper's exact numbers are from memory; check before citing.)

### Proposed pivot: out-of-distribution generalization (discussed 2026-11-22, not decided)
**Group idea:** train with starting states in only 3 of 4 quadrants, then test whether the transformer can act correctly in the
4th quadrant when given demonstrations from there in context.

**Assessment:**
- It is a real and interesting question, close to Garg's input-distribution-shift tests: can context substitute for training coverage?
- **Key risk: with a single teacher, the transformer has no reason to read the context.** If the same policy generates every prompt,
  the query action is fully determined by the query state, so the weights can learn the policy directly and ignore the demos.
  ICL appears in Garg's setup because the function changes from prompt to prompt and only the context reveals which one.
  So something must vary across prompts that only the context reveals.
- **Ways to keep context necessary:**
  1. Keep multiple teachers, and add the quadrant hold-out as an extra test axis.
  2. **Hidden goal:** randomize the goal pose and remove it from the observation, so demos are the only way to learn where to push.
     Gives continuous, unlimited task diversity like Garg's random w. The OOD version holds out goals in one quadrant.
     Cost: PushT-v1's goal is fixed, so this needs goal-randomized experts (new PPO training, practical in state mode).
- **Design if adopted:** train on teachers T_train with starts in Q1–Q3. Test four cells: {training teacher, held-out teacher} × {Q1–Q3, Q4}.
  Context conditions: correct teacher from Q4, correct teacher from Q1–Q3, none, wrong teacher.
  Baseline: a plain BC policy trained only on Q1–Q3 (pure extrapolation without context).
- **Variant: move the goal but keep it visible** (asked 2026-11-22). Then every teacher is one goal-conditioned policy
  π(state, goal), and the goal in the query observation already says where to push. The weights can learn π directly,
  so context is again redundant in training. This is the "goal conditioning alone is not demonstration-conditioned
  policy inference" case from `CODEX_CONTEXT.md`. A held-out goal quadrant then tests ordinary goal-conditioned extrapolation, not ICL.
  It becomes an ICL question only if something else still varies per prompt (multiple teachers), with the goal shift as the OOD axis.
  Middle grounds: show the goal only coarsely or with noise, so demos add information.
- **Practical notes:** quadrants would split the T-block spawn region (0.2 × 0.3 m), which needs custom resets.
  Teachers trained on the full region already act competently in Q4, so they can supply Q4 demos.

### Garg-style policy families (discussed 2026-11-22; OOD tests set aside for now)
Goal: many policies per "function class", fair evaluation when policies agree on some states, and evidence the transformer is not memorizing.

**1. Make policies parameterized, like Garg's random w.** Train one policy conditioned on a hidden parameter z, π(s, z).
Draw a fresh z for every prompt, so one training run yields unlimited teachers. z is never in the observation.
Candidate classes, each with infinite members:
- **Reward-parameterized family:** one PPO policy trained across sampled reward weights, e.g. the proposal's
  r = r_task − λx·vx² − λy·vy², with z = (λx, λy) as an extra input. Strong ranges are needed; Neil's short fine-tunes barely differed.
- **Skill / diversity family:** SMERL- or DIAYN-style latent skills, where a discriminator rewards behaviors that are distinguishable
  from z, with diversity only rewarded when the task is solved. Targets "competent and distinguishable" directly.
- **Null-space posture family:** π_z(s) = base(s) + (I − J⁺J)·z in joint space. Different joint actions, same stick-tip motion to first order.
  Different actions by construction; risk that the base policy is unfamiliar with the shifted arm postures.
- BC fits as **distillation of each conditioned expert into a z-conditioned BC network** (the run 2 recipe), or classes are defined by behavior family and the training method becomes secondary.

**2. Same answers are fine; evaluate like Garg.** Garg scores prediction error on the query, not recovery of w. With few
examples many w fit the data, and the best predictor averages over them. For policies:
- Baselines on the same queries: **no-context / mean policy** (best predictor without context), **oracle** (knows z; the floor),
  and a **fit-z baseline** that searches for the z that best explains the context and predicts π(s_q, ẑ), the analog of least squares.
  ICL is shown when the transformer beats the mean policy and approaches fit-z as k grows.
- Normalize error per query state by how much actions vary across z there, and report it on **informative states**
  (high variance across z) separately, since near the goal all policies may act alike.
- Check identifiability first: if the fit-z baseline cannot recover z from k demos, no learner can.

**3. Prove it is not memorizing.**
- Fresh continuous z per training prompt: effectively no repeats, as in Garg.
- Test on new z from the same distribution.
- **Diversity sweep** (Raventós-style): train with finite pools of 16, 256, 4,096 and unlimited z, and test on new z.
  Memorization shows as good training-pool error but poor new-z error at small pools.

**Data:** with one z per parallel env, 1,024 teachers roll out at once on the GPU, so about 100k episodes take minutes.

### Open questions for the group
- **Success metric:** the expert reaches the goal in 98–100% of episodes but stays there in only 65–72%, because ManiSkill's
  PPO ends episodes at first success during training. Proposal: report success-once as the competence measure, for all teacher types.
- **Who builds and trains the transformer?** Everyone owns a teacher type.
- **Rollout format** for the transformer (fields, support vs query rollouts, failed episodes), shared with Jimmy.
- **Teacher counts and splits:** how many teachers per type, and the train/validation/test split by teacher.
- **Why 238 demos fail to replay:** possibly a version difference from the commit that generated them. Not investigated.

## Changelog
- **2026-11-22:** Run 1 notebook and module created (`audit`, `prepare`, `train`, `eval`), offline tests added.
- **2026-11-22:** Fixed `max_episode_steps` being `None` on GPU environments (run 1 crash).
- **2026-11-22:** Run 1 completed: 19% / 10% test success. Diagnosis recorded above.
- **2026-11-22:** Run 2: added `collect` (expert rollouts with action noise, and DAgger labeling), multi-file training,
  per-source transition files, and the run 2 notebook. Offline tests extended to 12 (rollout and collection logic use a fake environment).
- **2026-11-22:** Run 2 completed: 98% / 78% test success (expert 100% / 72%). Results, analysis and proposed next steps recorded above.
- **2026-11-23:** Adopted the variable-goal v1 design from `CODEX_CONTEXT.md`; recorded what it means for the BC teacher and the environment changes needed.
- **2026-11-23:** Run 3 built: `variable_goal_env.py` (`PushT-VariableGoal-v1`), `ppo` and `check-env` subcommands, `--env-id` and
  `--goal-quadrants` options, per-quadrant success in every evaluation, goal quadrant and noise level recorded per collected episode,
  and the run 3 notebook. Offline tests extended to 19 (goal sampling, quadrant convention, per-goal success transform, per-quadrant reporting).
- **2026-11-23:** Random stick-tip starts added to `PushT-VariableGoal-v1` (inverse-kinematics placement, T clearance, fallback, per-episode
  start records), `--start-quadrants`, tip checks in `check-env`, and start records saved with collected data. Offline tests extended to 24
  (tip sampling and clearance, start/goal independence, IK solver on a test arm, initial guess). Notebook rebuilt.
- **2026-11-23:** First run 3 launch: PPO at about 6,700 SPS. Stopped. Replaced per-reset IK with a one-time 64 × 64 lookup table
  (`tip_grid_offsets`, `grid_index`, `choose_tip_cells`, `_build_ik_table`); `check-env` reports grid reachability. Offline tests: 25. Notebook rebuilt.
- **2026-11-23:** Second run 3 launch (with the lookup table): about **8,000 SPS** five minutes in, about 20% faster than 6,700. The per-reset IK was
  only part of the cost; most of it is the environment step itself (physics plus PushT's per-step pseudo-render success check). At this speed,
  50M transitions take about 1 hour 45 minutes. Possible future speed-ups: more parallel environments (ManiSkill's own state Push-T baseline uses 4,096
  with `ppo_fast.py`), which also changes PPO's batch size, so it is a training change, not just a speed change.
- **2026-11-23:** Run 3 PPO stalled at 4–11% success after 50M transitions (80% gate stopped before BC). Notebook updated for run 3b: warm start
  from the released expert, 4,096 envs, learning rate 1e-4, and a baseline evaluation of the released expert on moving goals.
- **2026-11-23:** Run 3b completed in about 65 minutes. The released expert scored 1% on moving goals before fine-tuning; PPO ran at about 17,500 SPS,
  stayed near zero for 20M transitions, then reached about 100%. Test success-once / at-end: PPO expert 98.5% / 29%, BC teacher 99% / 33.5%, every quadrant at least 96%.
  Results recorded above.
- **2026-11-23:** Found Jimmy's shared `PushTVarGoal-v1` and frozen PPO teacher; decided to use them. Run 4 built: `build_notebook_run4.py` and
  `Train_PushT_VarGoal_BC_from_Jimmy.ipynb` (Jimmy's files embedded at c87d8ae), `--env-id PushTVarGoal-v1` support, goal records on unwrapped
  environments, the `eval-quadrants` subcommand. Offline tests: 28.
- **2026-11-23:** Run 4 completed in about 14 minutes. Jimmy's teacher reproduced within 3 points of his numbers. BC test success-once / at-end per
  quadrant: Q1 92 / 90, Q2 94 / 93, Q3 89 / 84, Q4 91 / 88. Both teachers pass the 80% bar in every quadrant. Results recorded above.
- **2026-11-23:** Transformer v1 built: `pusht_icl.py` (`collect`, `train`, `offline`, `eval`), `build_notebook_icl.py`,
  `Train_PushT_ICL_Transformer.ipynb`, `test_icl_offline.py` (13 tests). `rollout` gained `reset_options` and per-episode success records.
  Offline tests: 41 in total.
- **2026-11-23:** Teacher weights added to the repo under `state_bc/pusht_maniskill/teachers/`, copied from Drive with a manifest (`teachers/README.md`):
  - run 4 BC (the frozen v1 teacher)
  - run 2 fixed-goal BC
  - run 3b BC and PPO (our own environment, records only)

  All load on CPU. Jimmy's PPO is not duplicated; run 4's Drive copy matches his committed file byte for byte. Transformer weights will
  follow after the v1 run.
- **2026-11-24:** Transformer v1 final results logged (training curve, action error and closed loop on test_in and test_q4), with the
  verdict: v1 is frozen as the main result.
- **2026-11-24:** Added the v1 transformer weights to `teachers/icl_transformer_v1.pt`. This is the run's `best.pt`, the 100k-step
  checkpoint, 39 MB. Downloaded from Drive by Nathan, checked to load and to be the 100k checkpoint, and hashed into the manifest.
- **2026-11-24:** Added the v1 result files to `results/transformer_v1_seed0/`, copied from Drive: training and validation logs,
  `notebook.log`, final action error, closed-loop results, config, and the pilot's closed loop. Also added `make_figures.py`, which
  regenerates the report figures and tables from them:
  - training loss (parsed from `notebook.log`) and the validation curve
  - closed-loop success vs k with 95% Wilson intervals
  - action error vs k
  - four tables, including hyperparameters with reasons

  Tests are in `test_figures.py` (4, all passing). The intervals treat the 512 episodes per cell as independent: they ignore goal
  clustering (128 goals × 4 starts) and seed variation.
- **2026-11-24:** Drafted the report's methods and results for the full-state teachers and the transformer:
  - `report_draft/nathan_sections.tex`, to `\input` into the team's NeurIPS paper
  - `nathan_refs.bib`
  - `preview.tex`, which compiles the sections on their own
  - `figures/`, copied from `make_figures.py` output

  Every number was checked against the committed result files. Facts still to confirm with the team are marked `%CHECK`: the
  quadrant convention, the success threshold, Jimmy's PPO details and the Garg et al. hyperparameters. In-progress items are
  marked in red: seeds 1–2 and the goal-estimate baseline. Not compiled locally (no LaTeX installed); only structure-checked.
- **2026-11-24:** Compiled the draft sections locally with Tectonic 0.15.0, a standalone LaTeX compiler kept in the session's temp folder
  and not part of the repo. The result is 7 pages in the plain article class, including references. Fixed two tables that overflowed
  the margin: the hyperparameter table now wraps, and the comparison table uses narrower column padding.
- **2026-11-24:** Drafted the rest of the team paper in `report_draft/`, so it now compiles as a full paper: 13 pages, of which about
  10 are core paper and the rest references and appendices.
  - New files: `main.tex` (title, abstract, appendices, reproducibility), `sec_intro.tex`, `sec_related.tex` (four subsections, about
    2.5 pages), `sec_conclusion.tex` and `refs.bib` (37 entries).
  - Earlier sections split into `sec_method.tex`, `sec_results.tex` and `sec_appendix_nathan.tex`. Team members' names were removed
    from the running text.
  - `preview.tex`, `nathan_sections.tex` and `nathan_refs.bib` were removed; `main.tex` replaces them.
  - The layout only approximates NeurIPS; switch to the official style file before submission.
  - Jimmy's PPO and environment appendix is a placeholder.
  - Every citation was written from memory and is marked to be checked.
- **2026-11-24:** Paper updated to make the teacher design explicit.
  - v1 is one mixed-teacher learner, and its BC teacher is distilled from PPO, so the PPO and BC classes nearly coincide.
  - The "PPO and BC interchangeable" claim is reframed accordingly, and a limitation is added.
  - The main table's column is now "Prompt", and the method says that one checkpoint is prompted with each teacher's demonstrations
    in turn.
  - Added a v2 plan to the introduction and conclusion: BC retrained on demonstration data, one transformer per class,
    cross-class evaluation.
  - Jimmy's run stays in the paper as an independent replication with its own 2 seeds, not as extra seeds of this run, because the
    training settings differ.
- **2026-11-24:** Ran the classmate-made `cs182-paper-skill` (github.com/YashDThapliyal/cs182-paper-skill) on the team's Overleaf
  draft, including its cold-reader test (a separate model instance that saw only the PDF).
  - 54 fixes in total, applied to `report_draft/`, which now mirrors Overleaf: the team's NeurIPS-style edits, their conclusion
    prose and their AI-use appendix were synced first.
  - Additions: explicit key questions and hypotheses, and whether each held; a full AI-use appendix; the Ranade group's CDC 2026
    paper on in-context control (arXiv 2611.07291); the exact success rule (90% overlap) and goal layout from `pusht_vargoal.py`;
    a compute paragraph; real reasons in the hyperparameter table; notation clashes fixed (H for the horizon, η for the BC noise);
    softened claims; "teacher types" instead of "function classes".
  - Removed the duplicated limitations section.
  - Moved four tables or blocks to the appendix to stay within 10 pages.
  - `make_figures.py` now also draws a setup diagram (new Figure 1), and the training and success figures are easier to read.
    `test_figures.py` checks the new figure.
  - The step-by-step list for applying the fixes in Overleaf is `CHANGES.md`, generated outside the repo.
- **2026-11-24:** The paper's AI-use appendix is now a red placeholder, because Neil is writing it in depth. LaTeX comments under it
  record what Claude Code and the review skill were used for on the state-BC and transformer work, so that information isn't lost.
- **2026-11-24:** Overleaf is now the main copy of the paper. `report_draft/` here holds the review-fixed version that was uploaded
  to Overleaf (with the original title kept). It does not yet include three edits Nathan made directly in Overleaf: the short BC
  history in Appendix C, the short PPO/environment appendix, and the plain-sentence note on seeds and the goal-estimate baseline in
  Section 3.5. Download the Overleaf source to sync before the final version.
- **2026-11-26:** Considered OCBench (Park and Levine, arXiv 2610.07056; seohong.me/projects/ocbench) as the source of BC training
  data for v2's independent BC teacher.
  - **Not usable directly:** it is MuJoCo with a UR5e arm and a Robotiq gripper, its tasks are block, drawer, puzzle and bowling tasks,
    and it has no Push-T task and no goal-conditioned target. Its states and actions cannot train a policy for ManiSkill's
    `PushTVarGoal-v1` (31-number state, 7 joint-delta actions, `panda_stick`).
  - **Useful idea:** its demonstrations come from scripted policies designed to be demo-like (smooth randomness, history-dependent,
    50 Hz) rather than from RL. A scripted Push-T pusher for `PushTVarGoal-v1` in that spirit is one candidate for an independent
    BC teacher. The others are human teleoperation in sim, or re-targeted released demos.
  - **Larger option, not recommended for this project:** moving the whole study to an OCBench task would discard v1.
- **2026-11-26:** Built a prototype scripted, demo-like Push-T pusher (`scripted_pusher/`), in OCBench's style, as a possible
  source of independent BC demonstrations for v2.
  - **Design:** a quasi-static push planner, approach with lift-over, pushing that steers while in contact, then a hold phase.
    It outputs native joint-delta actions through damped-least-squares IK and adds smooth randomness.
  - **Result:** 5% / 4% success-once / at-end over 25 validation episodes per quadrant, far from the 80% bar. Top-down videos are
    in `scripted_pusher/videos/`.
  - **Fixes found while building it:** push force (a lead target), the tip riding onto the T, inside-corner wedging, and a
    calibration of the limit-surface length (0.055 m to 0.08 m).
  - **Remaining failure:** the greedy one-push planner stalls on the angle, and repositioning takes most of the step budget.
    Next: plan several pushes ahead, or use the simulator as the model. Not committed.
- **2026-11-26:** Searched for an existing Push-T dataset compatible with `PushTVarGoal-v1`. **None found:** no ManiSkill or
  `panda_stick` data with varied goals. Candidates for re-targeting:
  - **ManiSkill `PushT-v1` Hub demos:** about 719 rollouts of a PPO policy, fixed goal. A LeRobot conversion keeps 706 episodes.
    Not independent of RL, so not useful for an independent BC teacher.
  - **`lerobot/pusht` (Diffusion Policy):** 206 human episodes and 25,650 frames, in a 2-D pymunk simulator in pixel units, with a
    fixed goal.
  - **Wei et al. 2025, sim-and-real co-training** (`weiadam8/sim_and_real_cotraining_push_t_dataset`, MIT licence):
    - 520 human gamepad-teleoperated episodes in Drake, at 10 Hz, in metres
    - absolute pusher xy target actions
    - per-episode goal, but only within about 1.5 cm and 0.06 rad
    - about 0.9 GB with images
  - **DINO-WM's PushT** (18,500 noisy expert trajectories, hosted on OSF): how it was generated is unverified.

  **Main concern for all human data:** episodes are much slower than ours. The Wei et al. median is 211 steps at 10 Hz (about 21 s);
  ours are 100 steps at 20 Hz (5 s). Re-targeted demos would have to run about 4× faster than recorded.
- **2026-11-26:** Re-targeted Wei et al.'s human Push-T demos into `PushTVarGoal-v1` (`scripted_pusher/retarget_wei/`). Only the
  8 MB of position arrays were downloaded, no images.
  - **Data facts:** metres; absolute pusher targets that are reached exactly. Each demo's target equals its final T pose
    (relabelled afterwards). Humans move the pusher at about 6 cm/s, 1.36 m per demo (median).
  - **Geometry check:** their T angle is ours − π, and their T is about 10% smaller. Both are corrected.
  - **Replay:** a rigid map from each demo's goal to a goal in our quadrants; the T and the arm are placed at the demo's start
    (IK error < 1 mm); the human pusher path is replayed through IK as joint-delta actions, with pauses skipped and a steady
    speed so it fits 100 steps.
  - **Results on 20 demos:** 0% success both at 0.3 m/s (55% of demos fit in 100 steps) and at 0.45 m/s (95% fit). Median final
    error is about 16 cm and 1.4–1.6 rad.
  - **Object-relative replay is flawed by design:** during a push the human's pusher moves with the T, so "stay at this spot on
    the T" just chases it off the table.
  - **Why world replay fails:** it is physically sensible, but differences in physics, T size and speed (about 4× faster) add
    up, so later pushes miss. Open-loop replay of human demos does not transfer.
- **2026-11-26:** The team reframed the paper ("Data Requirements for In-Context Control: Observation Modality and Demonstration
  Source in Push-T"). Hypothesis 2 is **RL-generated vs human** demonstrations, and the plan is **human teleoperation in
  `PushTVarGoal-v1`**, training on the raw human trajectories (not rollouts of a BC policy fitted to them).
  - **Implication:** a scripted pusher, with or without multi-step planning, is neither human nor RL. It would be a third source
    and does not test hypothesis 2. The scripted-pusher work is paused.
  - **Next:** a teleoperation tool. Suggestion: slow the simulator during recording (for example 0.25× real time) while still
    recording 100 control steps at 20 Hz, so humans can produce 5-second episodes comfortably.
  - **Also flagged:** the new draft's core runs to 12 pages; references start on page 13, over the 10-page limit.
- **2026-11-26: Teleop budget estimate** (for discussion).
  - **For comparison:** v1's RL data is 2,048 training goals × 10 demos per teacher. Human data cannot match that, so the
    human-vs-RL comparison should subsample the RL data to the human budget, as the paper's "matched budgets" already promises.
  - **Rough minimum:**
    - training: 128–256 goals × 4 demos = 512–1,024
    - evaluation prompts: 2 test splits × 64 goals × 4 demos = 512
    - validation: 32 goals × 4 = 128
    - total about 1,150–1,650 demos
  - **Throughput:** at about 30 s per demo (5 s episode in 0.25× slow motion plus reset), that is about 10–14 person-hours, or
    about 3–4 h each for four people.
  - **The real unknown** is how few training goals the transformer can learn in-context use from. The proposed first step is
    to measure that on RL data by subsampling goals and demos per goal. That is also the paper's planned budget sweep.
  - **Then:** pilot the teleop tool for 30 minutes to measure demos per hour and human success before splitting the work.
- **2026-11-26: Multi-step planner** (`scripted_pusher/planner_pusher.py`). The team chose a scripted source over teleop, so the
  report will be reframed.
  - **Design:** receding-horizon search over two-push sequences with the calibrated quasi-static model. Time costs cover
    approach, lift and push length, and stand-off points outside the arm's reach are filtered out. Only the first push is
    executed, then the pusher replans.
  - **Results** (validation seeds, 100 steps): success 3–12% across variants; the best was 12% (16 episodes), with angle weight
    0.2 and pushes up to 18 cm.
  - **Diagnostics:**
    - Predictions are decent: a 7–8 cm push lands within about 1.4 cm and 0.08 rad of prediction.
    - About 60% of steps go to approaches, and the tip averages about 1 cm per step, mostly lifts over the T.
    - **Success is very strict**, measured with the environment's own overlap: 0.5 cm off gives 0.85 and 1 cm gives 0.80
      (need 0.90); 3° gives 0.92 and 4° gives 0.90. So the T must end within about 3 mm and 3–4°.
    - Episodes typically get within about 2 cm and 5–10°, then can't do the final millimetres with discrete
      approach-and-push cycles in the time left. Even with 250 steps, success is about 12%.
  - **Conclusion:** stop-and-go scripted pushing is a poor fit for mm-precision in 5 s; the PPO teacher pushes continuously
    with closed-loop corrections. Proposed alternative: sampling-based MPC (MPPI/CEM over tip motions), using the GPU
    simulator itself as the model. It is still not RL and does not depend on PPO.
- **2026-11-26: MPPI expert, CPU prototype** (`scripted_pusher/mppi/`).
  - **Design:** sampling-based MPC that uses the simulator as its model. It samples tip-velocity plans, rolls them out with the
    state saved and restored, scores them with a plain geometric cost (T pose error plus a small tip-to-T term and effort, not
    PPO's reward), averages them with exponential weights, executes the first step, and warm-starts the next plan.
  - **Measured on the laptop CPU** with 16 samples × 6 steps: 1.6 s per control step, so about 2.7 min per episode.
  - **One episode:** from about 19 cm / 105° off to 8.8 cm / 57°. It pushes continuously, but the budget is far too small to
    succeed.
  - **Realistic settings** (256–512 samples × 10–15 steps) need the GPU. On Colab, an estimated (not measured) 1–3 s per episode
    when several episodes run in one batch: about 1–3.5 h for 4,096 episodes. A Colab pilot is needed to measure speed and
    success before committing.
- **2026-11-26: MPPI Colab pilot built** (`notebooks/pusht_maniskill/Pilot_PushT_MPPI_Expert.ipynb`, from `build_notebook_mppi_pilot.py`).
  - **Batched GPU expert** (`scripted_pusher/mppi/mppi_gpu.py`): E episodes run in lockstep, each with N simulator copies.
    Every step it syncs the copies to the episode's real state, rolls out N tip-velocity plans for H steps with batched IK,
    MPPI-weights them, restores the copies and takes the real step. It records the 31-number state, the clean joint-delta
    label and success; optional action noise gives DART-style data.
  - **Checked locally on CPU** (1 episode × 1 sample, the only mode the CPU simulator allows):
    - the whole step loop runs, and the copies stay in sync (difference 0.0)
    - the recorded state equals the environment's `state` vector exactly
    - the batched IK matches the validated IK to 5e-8
    - the notebook's video cell renders
  - **Not checkable locally:** the multi-copy GPU path. The notebook runs a GPU self-check first.
  - **Pilot:** 3 budgets (128×8, 256×10, 512×12) × 32 episodes. It reports success per quadrant, measured seconds per episode,
    and the extrapolated cost for 4,096 and 16,384 demos, plus top-down videos of the best budget.
- **2026-11-27:** MPPI pilot ran on Colab. The video cell failed with an ffmpeg broken pipe: 459×459 frames are odd-sized, which H.264
  rejects, and `macro_block_size=1` disabled padding. Fixed with `macro_block_size=2` in the builder and the notebook. The
  pilot results themselves were unaffected.
- **2026-11-27: MPPI pilot 1 results** (Tesla T4, 32 episodes per budget, 8 per quadrant; `pilot_summary.json` on Drive):

  | N × H | success once | at end | median end error | ended < 1 cm & 10° | ended < 3 cm & 20° | s / episode |
  |---|---|---|---|---|---|---|
  | 128 × 8 | 3% | 3% | 8.9 cm, 40° | 3% | 25% | 7.1 |
  | 256 × 10 | 6% | 3% | 6.1 cm, 23° | 6% | 38% | 13.8 |
  | 512 × 12 | 16% | 9% | 2.1 cm, 17° | 22% | 47% | 27.7 |

  - **Reading:** not usable as is. Small budgets are too short-sighted. At 512 × 12 the failures are mostly near misses, and
    rotation is the main miss: the cost counted 1 rad as only 6 cm (`rho` 0.06), so 17° cost about the same as 1.8 cm.
  - **Cost:** 512 × 12 would take about 126 T4-hours for 16,384 episodes, before filtering for success.
- **2026-11-27: MPPI pilot 2 built** (`notebooks/pusht_maniskill/Pilot_PushT_MPPI_Expert_v2.ipynb`, from
  `build_notebook_mppi_pilot.py --pilot 2`; the builder's default still builds pilot 1).
  - **Three changes to `mppi_gpu.py`.** Each is a new `MPPIConfig` field, and the defaults reproduce pilot 1 exactly:
    1. **`rho` 0.06 → 0.18 m/rad**, so rotation is weighted 3× more and 17° now costs about 5 cm.
    2. **`w_running` = 0.5:** the pose error averaged over the rollout is added to the end-of-rollout cost. This penalises
       plans that overshoot and come back, and slow plans.
    3. **Fine-alignment stage** (`fine_radius` = 4 cm, `fine_scale` = 0.3): when an episode's pose cost is under 4 cm, its
       perturbations, speed limit and weighting temperature shrink to 0.3×, allowing millimetre-scale corrections.
  - **Pilot now records per-episode errors:** end and best position error (cm) and angle error (degrees), plus the number of
    steps spent in the fine stage, in `summary.json`. The section 6 table shows the median end error and the near-miss rates.
  - **Pilot 2 runs** 256 × 10 and 512 × 12, both with the fixes, with the same seeds and goals as pilot 1, so the numbers are
    directly comparable.
  - **Checked on CPU** (1 episode × 1 sample):
    - pilot 2 settings run end to end
    - the fine stage switches on when forced (`fine_steps` = 100)
    - the copies stay in sync (difference 0.0)
  - **Decision rule:** continue with MPPI only if success-at-end reaches about 50%, or if 256 × 10 becomes good enough to
    halve the cost. Otherwise stop working on hand-built experts and choose between a different RL expert (e.g. SAC with a
    geometric reward) and reframing the demonstration-source comparison.
- **2026-11-27: MPPI pilot 2 results** (Tesla T4, 32 episodes per budget, same seeds as pilot 1):

  | config | success once | at end | median end error | ended < 1 cm & 10° | ended < 3 cm & 20° | s / episode |
  |---|---|---|---|---|---|---|
  | 256 × 10 + fixes | 25% | 22% | 2.0 cm, 2° | 38% | 56% | 11.3 |
  | 512 × 12 + fixes | 50% | 47% | 0.5 cm, 1° | 62% | 72% | 21.1 |

  - **Reading:** passes the decision rule (about 50% at end). Rotation is solved; the remaining miss is position, because
    success needs about 3 mm and the median ends about 5 mm off.
  - **At-end success by quadrant (512 × 12):** Q1 62%, Q2 38%, Q3 62%, Q4 25%.
  - **Decision:** MPPI 512 × 12 with the fixes is the non-RL expert for v2's BC teacher. The report's demonstration-source
    comparison becomes learned policy (PPO) vs planner (sampling-based MPC). Human teleoperation was judged not worth it:
    too costly, and humans would rarely reach the 3 mm / 3° bar in 5 s. It goes to future work.
- **2026-11-27: MPPI demo generation built** (`scripted_pusher/mppi/generate_demos.py`,
  `notebooks/pusht_maniskill/Generate_PushT_MPPI_Demos.ipynb` from `build_notebook_mppi_demos.py`).
  - **Plan:** 4 shards × (1,024 training + 64 validation episodes) = 4,096 training and 256 validation episodes. One shard
    per teammate's Colab account; about 6–7 h per shard on a T4, from pilot 2's measured 21 s per episode.
  - **Same recipe as run 4:** training batches cycle action noise 0 / 0.1 / 0.2 / 0.3, executing the noisy action and labelling
    the clean one. Validation is noise-free. Goals cover all four quadrants.
    - Differences from run 4: 4,096 training episodes instead of 16,384 (MPPI cost), and 256 validation episodes instead
      of 1,024.
  - **Resumable:** each batch of 8 episodes is saved to Drive as it finishes and skipped on restart.
  - **Seeds:** depend only on split, shard and batch (training 20,000+, validation 90,000+), so they never overlap with each
    other or with the evaluation seeds.
  - **Merge** writes `mppi_train.npz`, `mppi_train_near.npz` and `mppi_val.npz` in `pusht_state_bc.py`'s transition format,
    with per-episode goal, quadrant, noise, success and final error in the `.json` sidecar. `mppi_train_near.npz` keeps only
    episodes that ended within 1 cm and 10°. Training on all episodes or only near ones is decided at BC time.
  - **Checked on CPU** (1 sample, 10 steps):
    - two shards generate with distinct seeds and the noise cycle
    - a rerun skips every finished batch
    - merge output loads with `pusht_state_bc.load_transitions`
    - the goal columns match the sidecar
    - every notebook cell parses
  - **Not checked:** the GPU run itself, which uses the same expert code as pilot 2, and whether the shared Drive folder
    works across teammates' accounts.
- **2026-11-28: MPPI pilot 3 built** (`notebooks/pusht_maniskill/Pilot_PushT_MPPI_Expert_v3.ipynb`, from
  `build_notebook_mppi_pilot.py --pilot 3`). Goal: raise strict success before generating demos, by attacking the remaining
  position miss (median 5 mm; success needs about 3 mm).
  - **New in `mppi_gpu.py`** (defaults off, so pilots 1–2 and the demo generator behave as before):
    - a second fine stage (`fine2_radius`, `fine2_scale`): below 1 cm of pose error, sampled pushes, speed limit and
      temperature shrink to 0.1×
    - per-episode `first_fine_step`
    - a failure breakdown in the summary: never got within 4 cm, got close only after step 70 (time), or got close by step
      70 but missed (precision)
  - **Settings, 64 episodes each:**
    - pilot 2's best, rerun as the baseline
    - with the second fine stage
    - second fine stage plus speed limit 0.5 → 0.7 m/s
    - second fine stage with 1,024 samples (4 episodes per batch; about 2× the cost; different goals)

    The first three share seeds, and their first 32 episodes are pilot 2's. About 2 h on a T4.
  - **Checked on CPU:**
    - the two-stage scale runs
    - `first_fine_step` and the failure breakdown are recorded
    - the copies stay in sync
    - all three pilot notebooks rebuild and every pilot 3 cell parses
  - The demo generator notebook was rebuilt with the updated expert. Its settings are unchanged until pilot 3 picks a winner.
- **2026-11-28: MPPI pilot 3 results** (Tesla T4, 64 episodes per setting, 16 per quadrant):

  | setting | success once | at end | median end | < 1 cm & 10° | s / episode | failed, never close | failed, close after step 70 | failed, close by step 70 |
  |---|---|---|---|---|---|---|---|---|
  | 512 × 12, pilot 2 fixes (baseline) | 50% | 33% | 0.6 cm, 1° | 64% | 26.2 | 16% | 6% | 45% |
  | + second fine stage | 48% | **47%** | 0.6 cm, 1° | 66% | 26.0 | 14% | 6% | 33% |
  | + second fine stage, speed 0.7 m/s | 56% | 45% | 0.5 cm, 1° | 69% | 26.6 | 22% | 2% | 31% |
  | 1,024 × 12 + second fine stage (different goals) | 50% | 47% | 0.6 cm, 1° | 55% | 52.2 | 33% | 2% | 19% |

  - **Baseline:** rerun on 64 episodes, it scored 33% at end against pilot 2's 47% on 32 episodes. Pilot 2's number was
    partly luck; with 64 episodes the standard error is about 6 points. The baseline also often *lost* success after
    reaching it (50% once, 33% at end).
  - **Second fine stage:** +14 points at end on the same seeds, at the same cost, and it keeps the T in place once there
    (48% once, 47% at end). Its precision failures fell from 45% to 33%.
  - **Faster speed limit:** no gain at end (within noise). It reached success more often but held it less.
  - **Twice the samples:** no gain at twice the cost.
  - **Time is not the bottleneck:** only 2–6% of episodes fail by getting close too late.
  - **Decision:** use 512 × 12 with the second fine stage. Stop tuning; the remaining levers gave nothing measurable.
    `generate_demos.py` defaults and the generation notebook were updated. The measured 26 s per episode on a T4 means about
    8 h per shard (about 30 T4-hours in total). At 47% at end, about 1,900 strict successes and about 2,700 episodes within
    1 cm and 10° are expected from 4,096.
- **2026-11-28: Demo generator: automatic batch size, several shards per runtime.**
  - **Speed test** (generation notebook, section 5): before a shard's first batch, it runs 10 steps each at 8, 16, 32 and 64
    episodes per batch in a scratch folder.
    - It stops at the first size that fails (out of GPU memory).
    - It uses the size with the lowest seconds per episode, which is not always the largest that fits.
    - It prints the measured per-episode time and the per-shard estimate for the GPU in use.
    - Why: bigger GPUs (L4 24 GB, A100 40–80 GB) can run more episodes at once. Colab bills by runtime hours, so a faster
      batch size means fewer hours for the same data.
  - **Batch size locked per shard:** `generate_demos.py` saves `settings.json` (batch size, steps, expert settings) in the shard
    folder, and refuses to resume a shard with different settings. Batch files are numbered, so a changed size would skip or
    duplicate episodes.
    - The environment is created before the settings are saved, so a size that does not fit is never locked in.
    - A resumed shard skips the speed test.
  - **`SHARDS` list:** one runtime can generate several shards back to back, e.g. `[0, 1, 2, 3]` on one A100.
  - **Checked on CPU:**
    - the refusal on a changed batch size; the resume with the same size skips every finished batch
    - a failed start leaves no `settings.json`
    - the speed-test and resume logic, dry-run with a simulated GPU: it picked the fastest size, stopped at the out-of-memory
      size, ran the test once for two shards, and skipped it for an already-started shard
    - every notebook cell parses
  - **Not checked:** real L4 / A100 timings, which are measured by the speed test on first use.
- **2026-11-29: First MPPI generation run failed; generator fixed.**
  - **What happened:** shard 0 on an L4. The speed test chose 16 episodes per batch (13.6 s per episode against 15.6 s at 8;
    32 was the same speed; 64 was killed). The runtime died after 4 validation and 36 training batches (640 episodes, about
    2.5 L4-hours).
  - **Every batch checked had 0% success**, including the first noise-free validation batch. Episodes ended 9–27 cm from the
    goal at random angles, as if the T was barely pushed. Pilot 3, with the same expert settings, had a median of 0.6 cm and
    47% at end.
  - **Likely cause (unconfirmed):** 16 × 512 = 8,192 simulator copies. Every working run used 4,096 (pilots 1–3). A plausible
    mechanism is the GPU physics dropping contacts at that scale. The log stopped before the real run, so it shows no warning.
    The speed test measured only speed, not whether the expert still worked. A bug in `generate_demos.py` that the 1-sample
    CPU tests could not catch is the alternative; the next run's first validation batch distinguishes the two.
  - **Fixes:**
    - **Batch-size cap:** `generate_demos.py` refuses more than 4,096 simulator copies, unless `--allow-unvalidated-batch` is
      passed. The notebook now uses 8 episodes per batch by default; the speed test is effectively off.
    - **Health check:** once a shard has 16 noise-free episodes, generation stops with an error if fewer than 10% of them ever
      reached the goal (pilot 3: 48%). It also runs on resume, so a bad shard cannot be extended. It is skipped for short
      `--steps` smoke tests, or with `--no-health-check`.
  - **Checked on CPU:**
    - 16 × 512 is refused before anything is created
    - a deliberately broken expert (1 sample) stops right after the 16th noise-free episode
    - resuming that shard stops immediately
  - **To do:** delete `mppi_demos/shard0` on Drive (bad data, with 16 per batch locked in), then rerun. Expect about 4.7 h per
    shard on an L4.
- **2026-11-30: MPPI shard 0 finished** (L4, 8 episodes per batch, 1,088 episodes in about 4.9 h; 16.2 s per episode).
  The fix worked: the health check never tripped, and the noise-free results match pilot 3.

  | episodes | action noise | success at end | median of batch-median final error |
  |---|---|---|---|
  | 64 validation | 0 | 55% | 0.4 cm |
  | 256 training | 0 | 39% | 0.8 cm |
  | 256 training | 0.1 | 20% | 1.9 cm |
  | 256 training | 0.2 | 10% | 2.8 cm |
  | 256 training | 0.3 | 4% | 4.2 cm |
  | all 1,088 | | 20% (about 220 episodes) | |

  - **Noise-free success:** 42% over 320 episodes, against pilot 3's 47% (within noise).
  - **The 16-per-batch run's failure was the batch size:** the same code at 8 per batch works.
  - **Action noise costs a lot of success:** 0.3 drops it to 4%. That is expected: noisy episodes exist for state
    coverage (DART), and their labels are still the expert's clean action.
  - **Consequence for filtering:** `mppi_train_near.npz` (within 1 cm and 10°) will keep mostly noise-free episodes and
    discard most of the off-course states the noise was meant to add. Default to training on all episodes, as run 4 did,
    and use the near-only set as the comparison.
  - **Remaining:** shards 1–3, then the merge.
- **2026-12-02: OCBench task check for a hidden-goal ICL setup** (read from `seohongpark/ocbench`, commit ab6a2c2;
  nothing run yet). Shard 1 is done; shards 2 and 3 are running.
  - **Recommended task:** `block-lite-single-task1` (move one block), with a hidden target spot that changes per episode.
  - **What the code shows:**
    - The target is a mocap body. Its default is fixed at (0.425, 0, cube size). Success means the block is within
      4 cm of it, with no orientation check.
    - The state observation (joints, effector, gripper, block pose) **does not include the target**, so it is already
      hidden from the policy. In pixel observations the target marker is invisible unless `visualize_info` is set.
    - The scripted expert, on both CPU and GPU, **reads its goal from each world's mocap position**. Writing a random
      target there per episode is enough for it to go to that target.
    - The GPU reset kernel writes one shared `goal_xyzs` to every world. Per-world goals need either a small kernel change
      (a per-world goal array) or overwriting `mocap_pos` per world after reset, before the controller plans. Resample if
      the block already starts within 4 cm of its target.
    - **lite:** 10 Hz control, action scale 5×, 200-step limit (the full version is 50 Hz and 1,250 steps). That fits the
      transformer's limit of about 252 steps per episode at stride 4.
    - The expert makes deliberate "mistakes" (`p_mistake=0.1`: it moves the block to a random spot, then recovers).
      Decide whether context demos should keep them.
    - Target sampling bounds: x 0.20–0.62, y −0.55 to 0.55. The four quadrants can sit around (0.425, 0).
  - **Still to check:** the expert's success rate and episode lengths per quadrant with random targets, and whether
    Izat's PPO learns the task with the target visible to it.
- **2026-12-02: Review of Izat's `izat/mujoco-push-t` branch** (commits 4ebf6f7 and 68a9e2b; Jimmy's last commit is
  still c87d8ae / 5f988cb from 11-23/24).
  - **Izat's scripted Push-T teacher, OCBench-based, in MuJoCo** (UR5e with a stick, 50 Hz, 90% overlap, goals in four
    quadrants), on 200 fresh starts:
    - **5 s (250 steps): finishes 139/200 (70%).** By quadrant: 76%, 54%, 72%, 76%.
    - **15 s (750 steps): finishes 191/200 (96%),** at least 94% in every quadrant.
    - The waypoint controller it replaced: 13%.
    - The hidden goal is supported with `PushT(goal_visible=False)`.
  - **Compared with MPPI:** MPPI gets 42% noise-free at 5 s in ManiSkill; Izat's scripted teacher gets 70% at 5 s. They
    are in different simulators, but the scripted one is both stronger and cheaper.
  - **Open issues:**
    - **No working MuJoCo PPO teacher is committed yet.** The GPU continuation's handoff evaluation scored 0/16.
    - **At 50 Hz the episodes are too long** for the transformer (about 252 steps maximum): 5 s is 250 steps and 15 s is
      750. This needs subsampling or a lower control rate.
  - **Also on the branch:**
    - ManiSkill 15 s (300-step) state and camera PPO teachers: training, no results yet. 300 steps also exceeds the
      transformer limit.
    - PPO-only ICL, seed 0: the PPO teacher finishes 53% (succeeds at some point 92%); the learner with no context
      succeeds 1.6% of the time.
- **2026-12-04: Review of Izat's commit 10139d7** (`izat/mujoco-push-t`). The team convention is now **15 s episodes**:
  300 steps at 20 Hz in ManiSkill, 750 at 50 Hz in MuJoCo.

  | Teacher (15 s unless noted) | Sim | Finished |
  |---|---|---|
  | Jimmy's PPO (`ppo_vargoal_seed1_50M`) | ManiSkill | **363/400 (91%)**, also 361/400 at 5 s |
  | Izat's "branch" PPO continuation | ManiSkill | 209/400 (52%) |
  | Izat's state PPO from scratch | ManiSkill | 41/400 (10%) |
  | Izat's camera PPO from scratch | ManiSkill | 0/400 |
  | Izat's scripted teacher | MuJoCo | 35/40 |
  | "Contact-selection" PPO (state / camera) | MuJoCo | 36/40 / 32/40 |
  | Direct-action state PPO | MuJoCo | 0/40 and 0/100 |
  | BC on scripted demos, state / camera | MuJoCo | **1/100 / 0/100** |

  - **The contact-selection PPO is not an independent RL teacher.** PPO only chooses which face of the T to push; the
    scripted planner and controller produce the motor commands, and the PPO picked the planner's top face in 123 of 136
    decisions. Izat's README says to treat it as a separate model-assisted baseline.
  - **In MuJoCo, nothing that outputs raw joint actions works yet.** Direct PPO gets 0%, and BC distilled from the
    script gets 1%. That BC used only 100 successful demos per quadrant (400 in total) at 50 Hz over 750 steps.
  - **Consequence:** ManiSkill still has the only strong direct-action RL teacher (Jimmy's, 91% at 15 s). The MPPI → BC
    teacher in ManiSkill is untested, and it uses about 10× more demos (4,096 episodes) than Izat's MuJoCo BC.
  - **Transformer at 15 s in ManiSkill:** 300 steps at stride 4 gives 1,201 tokens for k = 8, over the limit. Stride 5
    gives 961, which fits.
- **2026-12-04: Timed Izat's scripted MuJoCo Push-T teacher** (`FeedbackPushT`, branch commit 10139d7; 15 s =
  750 steps at 50 Hz; state observations only, no RGB, no trace). Measured on this laptop (16 logical CPUs, Windows, CPU
  MuJoCo 4.0.1), with the same loop as `collect.py`.
  - **One process:** 1.66 s per episode (8 episodes, 1.3–2.2 s). The script itself takes about 37% of that; the rest is
    simulation and observation.
  - **8 processes in parallel:** 2.4–3.1 s per episode each, about **3 episodes/s in total**.
  - **Success at end in these runs:** 34/40 (85%). Izat's 200-episode benchmark got 96%, so assume about 90% when
    planning.
  - **Estimate for about 4,000 training + 250 validation successes (about 4,700 runs):** about 25 min with 8 parallel
    processes here, about 2.2 h in one process, about 1.3 h on a 2-core Colab CPU runtime (assumes about 2 s per episode
    per core there).
- **2026-12-04: Generated scripted MuJoCo Push-T BC data (15 s).**
  - **Code and settings:** Izat's `experiments/mujoco_push_t/collect.py` (feedback controller, branch commit 10139d7),
    750 steps at 50 Hz, state observations only. 8 parallel workers on this laptop, about 35 min in total
    (12:50–13:26 PST).
  - **Location:** `data/mujoco-pusht/scripted-15s/{train,val}/p0..p7/`, one `.npz` per episode, plus each worker's
    `manifest.json`, `logs/`, and the launcher `run_collect.sh`. It is not in git (`data/` is in `.git/info/exclude`).
  - **Contents of each `.npz`:** state [750, 41], proprio [750, 16], action [750, 7], overlap [750], goal [2],
    success_end, success_once.
  - **Seeds** (collect.py uses seed + 10000·quadrant + index): train worker k uses 2,000,000 + 100,000·k with 147
    episodes per quadrant; val worker k uses 3,000,000 + 100,000·k with 9 per quadrant. None overlap Izat's
    evaluation seeds.

  | split | runs | success at end | Q1 | Q2 | Q3 | Q4 |
  |---|---|---|---|---|---|---|
  | train | 4,704 | **4,364 (92.8%)** | 92% | 89% | 95% | 95% |
  | val | 288 | **275 (95.5%)** | 94% | 93% | 99% | 96% |

  - **Next:** train the BC teacher on the successful episodes, about 11× Izat's 400-demo BC. Izat's `train.py bc`
    reads collect.py folders. Evaluate at 15 s per quadrant.
- **2026-12-04: Built the BC notebook for the scripted MuJoCo data.**
  - **Code:** `state_bc/pusht_mujoco/scripted_bc.py` with three subcommands:
    - `pack` merges collect.py folders into one file per split.
    - `train` uses the run 4 recipe: MLP 43 → 256 → 256 → 7, tanh, MSE, Adam 3e-4 cosine, batch 1,024, 200k
      iterations. It trains on successful episodes only.
    - `eval` runs Izat's `PushT` at 15 s per quadrant in parallel CPU workers, optionally with Izat's script as a
      reference on the same starts.
  - **Notebook:** `notebooks/pusht_mujoco/Train_PushT_MuJoCo_Scripted_BC.ipynb`, built by `state_bc/pusht_mujoco/build_notebook_mujoco_bc.py`. It
    embeds `scripted_bc.py` and Izat's `env.py` and `scripted.py` (from 10139d7, checked by SHA-256).
  - **Evaluation:** Izat's four-teacher test starts (seed base 1111000, 25 per quadrant). These are directly comparable
    to his BC (1/100) and PPO (0/100).
  - **Packed data:** `data/mujoco-pusht/scripted-15s/packed/scripted15_train.npz` (4,704 episodes, 3.53M
    transitions, 419 MB) and `scripted15_val.npz` (288 episodes, 25 MB). Upload both to
    `MyDrive/182_final_project/state_bc/mujoco_scripted_bc/data/`.
  - **Local checks (CPU):**
    - Pack, train (2k iterations), BC eval and script eval all run.
    - The script went 8/8 on 2 starts per quadrant.
    - Training takes about 10 ms per iteration on this CPU (200k iterations is about 35 min); a GPU should be faster.
    - All notebook cells parse, and the SHA-256 check passes.
  - **Risk:** the scripted data has no action noise (run 4 used DART noise, which run 2 found does what DAgger would).
    If BC drifts off the demonstrated states, collect noisy-execution data next. collect.py would need a noise
    option, and the labels stay the clean script actions.
- **2026-12-04: Scripted MuJoCo BC data published.**
  - **GitHub:** `data/mujoco-pusht/scripted-15s/packed/scripted15_{train,val}.npz` are tracked with **Git LFS** (commit
    84a1573, `.gitattributes`). Run `git lfs install` before cloning or pulling to get the real files.
  - **Drive:** the same two files are in `MyDrive/182_final_project/state_bc/mujoco_scripted_bc/data/`, where the BC
    notebook reads them. Copied through Google Drive for desktop; SHA-256 matches.
- **2026-12-04: MuJoCo scripted BC, run 1 results: 0/100.** Colab T4; 200k iterations; final val MSE 0.00226,
  R² 0.94 against the action variance. Evaluated on Izat's test starts, seed 1111000, 25 per quadrant, 15 s.

  | policy | success at end | reached | mean final overlap |
  |---|---|---|---|
  | Izat's script (reference) | **95/100** (Q1–Q4: 24, 23, 24, 24) | 96 | 0.88 |
  | BC `best.pt` | **0/100** | 0 | 0.12 |
  | BC `last.pt` | 0/100 | 0 | 0.11 |

  This is the same result as Izat's 400-demo BC (1/100), so 11× more data did not help. Diagnosis: local rollouts of
  `best.pt` and the script from the same 4 starts, plus the validation data.
  - **BC drifts from the very start.** The tip is 1–8 cm from the script's path by step 10 (0.2 s) and 4–17 cm by
    step 25.
  - **The error is concentrated where it matters.** On the script's own states, BC's error is 0.006–0.009 over steps
    0–150, the approach and pushing. It is about 0 after step 300.
  - **75% of the training transitions come after first success.** Median first success is step 166 (p10 101, p90
    275). The low validation MSE is mostly the easy post-success part.
  - **BC's behaviour looks like averaging:**
    - Its actions are 2–5× larger than the script's (mean |action| 0.08–0.24 vs 0.04–0.09).
    - It drags the tip low: median height 1–4 cm, against the script's 7 cm.
    - In 2 of 4 starts it never gets within 3 cm of the block.
  - **Likely cause: the script is non-Markovian.** Its action depends on internal state the 43-number observation does
    not contain: the current plan, the time along a seeded Hermite spline, and the stroke phase. The same state can
    therefore have different actions, so single-step BC averages them. This is the central point of the OCBench paper.
    With no noise in the data, BC has no recovery examples either.
  - **Candidate fixes, cheapest first:**
    1. Train only up to first success plus a short margin.
    2. Give the policy history (previous actions or states) or action chunks (predict H actions and execute several).
    3. Recollect with DART noise (about 35 min locally).
    4. Control at 10 Hz so there are fewer steps to compound over.
- **2026-12-04: Built MuJoCo scripted BC run 2: trimming and history/chunking** (the user chose fixes 1 and 2 first).
  - **`scripted_bc.py train` gains three options:**
    - `--trim-margin M` keeps steps up to first success + M.
    - `--history K` adds the K previously executed actions as input, most recent first, zeros before the start.
    - `--chunk H --execute E` predicts H actions and executes E before predicting again.

    The defaults reproduce run 1. Validation MSE and checkpoint selection use the next action.
  - **`pack` now stores** per-step `overlap` (needed for trimming), `executed` actions and per-episode `noise_std`. The
    clean data was repacked to 472 MB (train) and 29 MB (val). The Drive copies were replaced (SHA-256 matches). **The
    Git LFS copies (84a1573) are the old pack without overlap.**
  - **Trim margin 50** keeps 1,023,374 of 3,273,000 training steps (31%).
  - **Local checks:** a unit check of the history, chunk and trim indexing on real validation data passed. A 1k-iteration
    train with trim, history 8 and chunk 8/4 ran, and its eval ran. The script went 4/4.
  - **Notebook (`bc_run2`):** three variants, `trim`, `trim_hist8` and `trim_hist8_chunk8x4`. Each gets 200k
    iterations, and best and last are evaluated on the same 100 test starts, with the script as a reference.
  - **DART collection** (`collect_noisy.py`, noise 0/0.1/0.2/0.3, clean labels) was started by mistake and stopped after
    a few minutes at the user's request. Its partial output in `data/mujoco-pusht/scripted-15s-dart/` is unused. A
    16-episode check at noise up to 0.2 succeeded 13/16.
  - Update: the repacked data (which includes overlap) was pushed via Git LFS in the run 2 setup commit, so GitHub and Drive now match.
- **2026-12-04: MuJoCo scripted BC run 2 results: all variants fail (0/100).** These are the same 100 test starts as run 1;
  the script scores 95/100 (success at end) with mean final overlap 0.88.

  | variant | best: success end / once / overlap | last: end / once / overlap | val MSE (next action) |
  |---|---|---|---|
  | trim (margin 50) | 0 / 1 / 0.15 | 0 / 0 / 0.13 | 0.0071 |
  | trim + history 8 | 0 / 4 / 0.13 | 0 / 0 / 0.13 | 0.0066 |
  | trim + history 8 + chunk 8, execute 4 | 0 / 1 / 0.08 | 0 / 0 / 0.09 | 0.0081 |

  - **Not an eval bug.** For a validation episode, the live observation equals the packed observation exactly at step 0.
  - **Open loop is fine.** BC fits well on the script's own states: R² is 0.93–0.94 on the trimmed data (action
    variance 0.111), and per-step MSE is 0.002–0.018.
  - **Closed loop fails from the start.** With BC driving, its disagreement with the script's label on the same states
    is 0.06–1.07 MSE, 30–100× the open-loop error, already in steps 0–50. The tip is 1–7 cm off the script's path by
    step 10 (0.2 s) and 4–13 cm off by step 25.
  - **Diagnosis:** compounding error (covariate shift) from deterministic, narrow demonstrations. Trimming, history and
    chunking slightly lower validation MSE but do nothing for this.
  - **Next:** the planned noise step. Collect DART data (`collect_noisy.py`), or DAgger-style data, since the script is
    closed-loop and can label any state: when queried on BC-visited states it gives large corrective actions.
  - Diagnostic script: a scratchpad `diag_run2.py`, not committed.
- **2026-12-04: DART data collection started**, after the run 2 failure.
  - **Command:** `data/mujoco-pusht/scripted-15s-dart/run_collect.sh`, with 8 workers.
  - **Seeds:** worker k uses seed 4,000,000 + 100,000·k and runs 148 episodes per quadrant, 4,736 episodes in total.
  - **Noise:** the executed action is the clean script action plus N(0, std). Std cycles 0 / 0.1 / 0.2 / 0.3 by episode
    index, and the label is always the clean action.
  - **Validation:** reuses the clean validation set.
  - **Earlier partial data:** the output of the run that was stopped earlier was moved to
    `scripted-15s-dart-stopped-partial/`, not deleted.
- **2026-12-04: DART collection finished.** All 4,736 episodes were written, 592 per worker, with no errors (827 MB, in
  `data/mujoco-pusht/scripted-15s-dart/train/`). Success of the noisy execution by noise level, 1,184 episodes each:

  | noise std | success at end | ever reached success |
  |---|---|---|
  | 0.0 | 94.0% | 95.5% |
  | 0.1 | 92.6% | 95.3% |
  | 0.2 | 42.2% | 72.4% |
  | 0.3 | 7.7% | 31.5% |

  - **Noise 0.2 and 0.3 often break the task.** At 0.3 the noisy run rarely finishes.
  - **Labels stay valid:** they are the script's clean actions, which correct the drift even in episodes that fail.
  - **Consequence for training:** filtering to `success_end` episodes would throw away most of the 0.2–0.3 data, which is
    the recovery data. Run 3 should either keep all episodes or filter on the clean 0/0.1 episodes only.
- **2026-12-04: Set up MuJoCo scripted BC run 3, on DART data.**
  - **Packed data:** `data/mujoco-pusht/scripted-15s-dart/packed/dart15_train.npz` holds 4,736 episodes (2,800 of
    them succeed at the end), 3,552,000 steps and 646 MB. It has 1,184 episodes per noise level. The mean gap between
    the executed action and its label is 0 / 0.079 / 0.156 / 0.230 for std 0 / 0.1 / 0.2 / 0.3.
  - **New `--val-selection` option in `scripted_bc.py train`:** training uses `--selection all`, so failed noisy
    episodes are kept (their clean labels still show recovery), while validation stays on the clean validation set's
    successful episodes. Those are 275 episodes and 64,718 steps after trimming, the same as run 2, so validation MSE
    is comparable. Episodes that never succeed keep all 750 steps under trimming. With margin 50, 1,984,968 of 3,552,000
    training steps are kept.
  - **Notebook:** `RUN_NAME = "bc_run3"`, with new `TRAIN_FILE` / `VAL_FILE` / `VAL_SELECTION` settings. The variants
    mirror run 2: `dart_trim`, `dart_trim_hist8` and `dart_trim_hist8_chunk8x4`.
  - **Checks:** a 400-iteration local smoke train ran, and the notebook cells parse with the SHA check passing.
  - **Drive:** `dart15_train.npz` was copied to `mujoco_scripted_bc/data/`.
- **2026-12-04: Fixed a notebook crash on CPU runtimes.** On a Colab runtime without a GPU, `nvidia-smi` does not exist
  and the first cell raised `FileNotFoundError`. Both `nvidia-smi` calls now check `shutil.which` first. The settings
  cell prints a warning to switch to a GPU runtime, and the install cell falls back to CPU torch.
- **2026-12-04: MuJoCo scripted BC run 3 (DART data) results: still ~0/100.** These are the same 100 starts as before;
  the script scores 95/100.

  | variant | best: success end / once / overlap | last: end / once / overlap | val MSE |
  |---|---|---|---|
  | dart_trim | 0 / 3 / 0.18 | 0 / 3 / 0.18 | 0.0108 |
  | dart_trim_hist8 | 1 / 2 / 0.12 | 0 / 1 / 0.12 | 0.0092 |
  | dart_trim_hist8_chunk8x4 | 0 / 0 / 0.08 | 0 / 0 / 0.06 | 0.0109 |

  - **Same failure as run 2.** Open loop, R² is 0.90–0.92. With BC driving, its disagreement with the script's label
    on the same states is 0.04–0.75 MSE in steps 0–50, and the tip is 1–7 cm off the script's path by step 10. DART
    noise up to std 0.3 did not cover the states BC reaches.
  - **Step trace (Q1, `dart_trim`):**
    - Already at t = 0, from the same state, BC is off: dim 1 is −0.85 vs the script's −0.66, and dim 5 is 0.70 vs 1.0.
    - When BC drives, its dim 5 falls to −0.07 by t = 2 and −0.84 by t = 6, while the script would output 0.5–1.0.
    - The tip differs by only millimetres at t = 1–2, so BC's output is very sensitive to small state changes.
  - **Likely root cause: the action space.**
    - `FeedbackPushT.act` returns `env.joint_position_action(waypoint, wrist_yaw, .8)`, i.e. an IK solve to a
      Cartesian tip waypoint, minus the current joint angles, normalized.
    - The waypoint comes from the script's hidden plan (stage, subgoal, spline phase). `wrist_yaw` is drawn at random
      per episode, uniform in ±0.25 rad, and the observation does not show it.
    - So BC has to learn IK and the hidden plan at once, in a joint-delta space where small errors move the tip
      centimetres.
  - **Proposed next step (not started):**
    - Log the script's waypoint and wrist yaw. Collection is deterministic per seed, so this means re-running with the
      same seeds and logging extra fields.
    - Train BC to predict the waypoint (tip-relative) plus the yaw, and at test time convert it with the env's own
      `joint_position_action`, as the script does.
    - The alternative is DAgger with the script as the labeller, but its labels on BC states depend on its stale
      internal plan.
  - Diagnostic scripts: scratchpad `diag_run2.py` and `diag_steps.py`, not committed.
- **2026-12-05: Reviewed Izat's commit 5dd458f** on `izat/mujoco-push-t`, "direct MuJoCo PPO checkpoints and
  scripted-demonstration ICL results". It is directly relevant to our scripted-BC failure. (The transformer work is
  Izat's; Jimmy's branch is unchanged since 11-24.) Sources: `experiments/mujoco_push_t/direct15/README.md` and
  `results/mujoco-pusht/direct15/`.
  - **A new action interface ("direct15").** Each step chooses a tip-relative XY displacement (at most 2 cm per axis)
    and lift/lower. There are 150 decisions at 10 Hz, and the robot's IK converts each to joint commands. It comes with
    a new motion script for this interface. This is the action-space change proposed after our run 3.
  - **Plain neural BC still fails on it.** State MLP BC (`bc-state`) finished 0–1 of 12 development starts with 2–256
    demonstrations per quadrant. Diffusion BC finished 0, and camera BC finished 0.
  - **BC with extra structure partly works.** `bc-state-rest` adds a learned "parking" (lift) gate, two motor heads,
    sensor history, the future tip target as an auxiliary label, and 5-step chunks that commit 2. With 1,024
    demonstrations it finished 6/12.
  - **The qualified teacher is not a neural network.** `intent-bc` is a nearest-neighbour clone that retrieves
    demonstrated command sequences, with hand-designed lift-cycle segments. It finished 32/40 and 28/40 on two
    independent cohorts; the script finished 35/40 and 32/40.
  - **ICL transformers on direct15**, goal hidden, trained on Q1–Q3, with two correct demonstrations:

    | demonstrations from | new Q1–Q3 goals | held-out Q4 goals |
    |---|---|---|
    | script | 5/24 | 3/24 |
    | BC teacher | 4/24 | 4/24 |

    Both scored 0 with wrong-goal or empty prompts, while the source teachers with the true goal finished 15–22 of 24.
  - **Direct PPO:** 0/12 finished.
  - **Takeaway:** even with the easier action space, a goal-conditioned neural policy that imitates the script is the
    hard part. Izat's working teacher relies on retrieval and hand-made segments. This supports the hidden-plan
    diagnosis from our runs 1–3.
- **2026-12-05: Read the code of Izat's "state BC" teacher (`intent-bc/frozen-1024`): it has no learned parameters.**
  Files: `direct15/validate_intent.py`, `intent_memory.py`, `sequence_memory.py` and `memory_bc.py` at 5dd458f.
  - **The "checkpoint" is a list of demonstration files.** `frozen-1024.json` lists 1,024 successful script
    demonstrations plus source-file hashes. `load_frozen` rebuilds the actor from the demonstrations at load time.
    Nothing is trained by gradient descent.
  - **"Fitting" builds lookup tables.** SciPy KD-trees are built over every demonstration state, using hand-designed
    features: tip and goal in the T's frame, T yaw, recent tip movement and the previous command, each with a
    hand-chosen scale. Each entry stores the next 3 recorded script commands.
  - **Rest gate:** a 17-nearest-neighbour vote, with a hand-set threshold of 0.60, decides whether the pusher should
    stay parked (the final lifted interval of a demonstration).
  - **Intent:** demonstrations are cut into lift/press cycles using the recorded lift command. At each new cycle the
    actor picks the nearest demonstrated cycle start and keeps its descriptor (press location in the T frame and mean
    push direction) for that cycle's recorded duration.
  - **Acting:** the actor takes the single nearest neighbour, preferring to continue the same demonstration when it is
    within 0.6 of the best match. It replays that demonstration's 3 recorded commands, rotated into the world frame.
    Each XY command is averaged with a step toward the demonstration's commanded tip target in the T frame.
  - **Conclusion:** this is non-parametric retrieval that stitches together pieces of the script's recorded
    trajectories, with hand-designed features and rules. It is not a learned policy in the sense of our ManiSkill
    neural BC teacher, and its demonstrations are close to re-sequenced script demonstrations.
- **2026-12-05: MuJoCo scripted BC outputs added to the repo** under `state_bc/pusht_mujoco/results/bc_run{1,2,3}/`
  (5.7 MB), copied from Drive `mujoco_scripted_bc/runs/`. Each run folder has:
  - `summary.json`, with per-quadrant success for every checkpoint and for the script reference
  - `eval_script.json`
  - `code/`: the exact `scripted_bc.py` used, plus Izat's `env.py` and `scripted.py` at 10139d7
  - for each variant, `config.json`, `history.json` (training curves), `eval_best.json`, `eval_last.json`, and the
    `best.pt` / `last.pt` checkpoints (about 0.3 MB each)

  Results at a glance (success at end on Izat's 100 four-teacher test starts; the script scores 95/100): run 1 0/100,
  run 2 0/100 for all variants, run 3 (DART) 0–1/100.
- **2026-12-05 (idea, not started): a stateless version of Izat's script as a clean ICL teacher.**
  - **Why:** with a teacher whose action depends only on (state, goal), the goal is the student's only hidden
    variable. Izat's direct15 teacher is `FeedbackPushT` (`scripted.py`, unchanged) behind `shared_xy/control.py`'s
    `Script`, which outputs an absolute tip XY target and a lift bit at 10 Hz, with `wrist_yaw = 0`, a fixed height and
    no spline.
  - **Easy to remove:**
    - per-episode random `bend` and `speed_scale` (fix them)
    - the previous block pose (use the observed velocity)
    - `lift_start` (use the current tip)
    - `settle_steps` and the withdraw position (derive them from success or overlap)
  - **Hard to remove:**
    - the stage machine (pick / lift / travel / lower / push / withdraw)
    - the chosen contact and subgoal, which are held for a whole stroke
    - the failure `penalty` and the `losses` stall detector
    - the `phase_steps` timeouts
    - the `tracking_bias` / `side_bias` running corrections

    Replanning from scratch every tick risks switching between contacts and losing stall recovery.
  - **Plan if pursued:** remove the easy items first, check that success holds, then replace the stroke memory with rules
    computed from the state (the current contact is the model point nearest a pressing tip; lifted vs pressing comes
    from tip height). Measure success on Izat's 40-start cohort after each step.
- **2026-12-05: Read Izat's direct15 ICL student** (`direct15/icl_chunk_policy.py`, `icl_chunk_train.py`, and
  `context-motor-chunks/protocol.json` for the script teacher). It is not the 12 × 256 GPT reference; it is a small
  custom model in two parts.
  - **Demonstration encoder:** a GPT with width 48 and 2 layers. It reads 2 demonstrations, each subsampled to 25
    state/action points, and outputs a 2-D goal estimate (the "anchor"). An earlier probe measured 0.47 cm mean error.
  - **Motor transformer:** width 96 and 2 layers. It reads 9 physical sensors at lags 0 / 2 / 6 ticks (0.6 s) plus
    previous commands, and the goal enters only through the anchor.
  - **Output head:** a park gate plus 5 candidate 6-command chunks per park state, trained winner-take-all with a
    scorer, and a 2-D intent.
  - **Training:** oversamples lift transitions, presses and travel, and drops the query action history 25% of the time.
  - **Selected checkpoint (script teacher):** update 10,000, executing 1 command per tick at 10 Hz.
  - **Implication:** it already has short chunks (0.6 s), a head that can represent several actions, and short
    history, so the "ACT-style" changes are partly in place.
  - **Evidence the motor part, not goal inference, is the bottleneck:**
    - the encoder's goal error is under a centimetre
    - Izat's hybrid (this encoder plus a retrieval motor) finished 7/24 and 5/24, against 16/24 and 15/24 for the
      teacher with the true goal
  - **Proposed first experiment (not started):**
    1. Reproduce the published script student (5/24 Q1–Q3, 3/24 Q4).
    2. Evaluate the same frozen student with the true goal fed in as the anchor, on the same starts.
    - If the score barely changes, the remaining gap is motor imitation of the script, the same problem as our runs
      1–3, and later student experiments should be iterated with the true goal first.
    - If it jumps, improve the demonstration encoder instead.
- **2026-12-05: Reproduced Izat's direct15 script student and tested it with the true goal. The motor is the main
  bottleneck.**
  - **Setup:** Izat's branch at 5dd458f, in a scratch git worktree with LF line endings so his source-hash checks pass.
    His collector-runtime path points at our local venv, which has the same pins: torch 2.6.0 CPU, mujoco 4.0.1,
    shapely 2.1.2 and OCBench ab6a2c2. `transformers==4.49.0` was added for his demonstration encoder, and a no-op
    `fcntl` stand-in is used on Windows. His published `direct-script.zip` dataset and the step-10,000 student were
    run with his replay procedure. Same 24 + 24 fresh starts.
  - **Reproduction:** with correct demonstrations, 4/24 on Q1–Q3 (published 5/24) and 3/24 on Q4 (published 3/24).
    Wrong and empty prompts give 0 everywhere, as published. 43/72 and 38/72 episodes match his final overlap to
    1e-6; the rest differ slightly, presumably from Windows vs Linux numerics. One Q1–Q3 finish flipped (seed
    2040030603: 0.937 published, 0.847 here).
  - **True goal:** the same frozen student, with its goal estimate (the anchor, in table-centred coordinates
    `goal_xy − (0.44, 0)`) replaced by the true goal. In this model the demonstrations reach the motor only through
    that anchor, so this is perfect in-context goal inference. Script: `scratchpad/oracle_goal.py`.

    | | Q1–Q3 | Q4 | total |
    |---|---|---|---|
    | wrong or empty demonstrations | 0/24 | 0/24 | 0/48 |
    | correct demonstrations (published) | 5/24 | 3/24 | 8/48 |
    | **true goal** | **8/24** | **6/24** | **14/48** |
    | script teacher with the true goal | 21/24 | 22/24 | 43/48 |

    The encoder's goal error was 0.46 cm on average on Q1–Q3 (max 1.48 cm) and 1.22 cm on Q4 (max 15.9 cm, one
    outlier).
  - **Conclusion:** perfect goal inference closes only about 6 of the 35 finishes between student and teacher. The
    other ~29 are lost in the motor part, i.e. imitating the script's commands with the goal known. That is the same
    problem as our runs 1–3. With 24 starts per split these counts are noisy (±3 or so), but the split is lopsided
    enough to hold.
  - **Next (proposed):** iterate on the motor with the true goal fed in (faster and free of goal-inference noise):
    longer chunks (6 → about 15 ticks), longer history (0.6 s → 1–2 s) and more data, at matched model size. Then
    reattach the encoder and rerun the correct / wrong / empty comparison.
- **2026-12-05: Motor tests on Izat's direct15 student: longer history and longer executed chunks help 2–3×
  relative to our retrained baseline, but our retrained models are weaker than his published student.**
  - **Setup:** scratchpad `motor/motor_variants.py` wraps Izat's `ChunkStudent`, `Dataset` and `loss` without editing
    them. Chunk length (`PREDICT`) and history lags (`PAST`) are set per run, and the motor is trained with the
    **true goal** as its anchor.
    - Training: all 1,080 training episodes from the start, batch 96, 10,000 updates, AdamW 4e-4, seed 95381,
      346k trainable parameters, about 4–6 minutes on CPU.
    - Development cohort: 60 new starts, 15 per quadrant, goal seeds 2,090,000,000+ and reset seeds 2,091,000,000+,
      separate from Izat's confirmation starts. The script finishes **48/60** on it.
  - **Development results** (finishes out of 60, true goal, at 3k / 6k / 10k updates):

    | variant | 3k | 6k | 10k |
    |---|---|---|---|
    | baseline: 6-step chunks, lags 0/2/6 (0.6 s), execute 1 | 3 | 8 | 6 |
    | 1.8 s history (lags 0/2/4/8/12/18), execute 1 | 11 | 12 | 11 |
    | 15-step chunks, execute 1 | 0 | 15 | 5 |
    | 15-step chunks, execute 5 | 13 | 11 | 14 |
    | 15-step chunks + 1.8 s history, execute 1 | 1 | 8 | 11 |
    | 15-step chunks + 1.8 s history, execute 5 | 10 | 17 | 16 |

  - **Confirmation** (Izat's 48 fresh starts, 24 + 24; the script finishes 43/48). Each motor was scored with the true
    goal and with Izat's published step-10,000 demonstration encoder attached:

    | model | true goal | correct demos | wrong | empty |
    |---|---|---|---|---|
    | Izat's published student | 14/48 | 8/48 | 0 | 0 |
    | our retrained baseline (6k, execute 1) | 3/48 | 5/48 | 0 | 0 |
    | our best variant (15-step chunks + 1.8 s history, 6k, execute 5) | 7/48 | 3/48 | 0 | 0 |

  - **Reading:**
    1. **Relative gains:** the history and executed-chunk changes roughly double to triple finishes over our own
       baseline, on both cohorts (6 → 17/60 on development, 3 → 7/48 on confirmation with the true goal).
    2. **Weaker retraining:** our retrained baseline is well below Izat's published student (3 vs 14/48 with the true
       goal). Possible causes:
       - his student was trained with its own noisy encoder estimate as the anchor, not the true goal; noise in the
         goal may act as useful augmentation, and it also matches what the motor sees at test time
       - his staged data schedule
       - seed-to-seed luck
    3. **Variance:** single seeds and 48–60 starts give swings of ±4 or more.
    4. **Still far from the script:** every model is far below the script (43/48).
  - **Next (proposed):**
    - run 3 seeds each of the baseline and the best variant, to measure seed variance
    - train with Izat's own recipe (encoder anchor, staged data) plus the two changes, so the comparison against his
      published student is like for like

- **2026-12-05: Reproduction on an OCBench-native task, block-lite-single (task 1) with random goals.**
  - **Why:** our Push-T script was adapted from OCBench to a new task, so its quirks (stateful feedback script,
    50 Hz, 750 steps) may explain the poor BC and ICL results. We redo the pipeline on a task OCBench supports out
    of the box: scripted demos → PPO teacher → BC / ICL transformers trained on the scripted demos.
  - **Task:** `block-cpu-lite-single-task1-v0` (CPU) and `block-lite-single-task1-v0` (MuJoCo Warp).
    - UR5e with a gripper moves one 6 cm cube to a target.
    - 10 Hz, at most 200 steps.
    - Actions: 7 normalized joint/gripper deltas in [−1, 1].
    - Observation: 28-D state (joints, joint velocities, gripper pose, cube position and orientation). The goal is not
      in it.
    - Success: cube centre within 4 cm of the target; the episode ends on success.
  - **Random goals:**
    - The stock task always puts the target at (0.425, 0).
    - Here each episode draws the target uniformly over x 0.20–0.62, y −0.55 to 0.55. Quadrants are taken around
      (0.425, 0).
    - CPU: passed through `env.reset(options={'task_info': ...})`, which OCBench supports natively.
    - GPU: written into each world's target mocap after reset, then success is recomputed. Checked: each world's
      target matches its goal, and moving one world's goal onto its cube flips only that world to success.
    - No OCBench patch needed.
  - **Scripted expert:** `ocbench.oracles.BlockController` with its default `p_mistake=0.1`. About 10% of episodes
    start by moving the cube to a wrong place, then correct. A per-step `mistake` flag is saved so BC can mask or
    drop these.
  - **Collector:** `state_bc/ocbench_block/collect.py`. Each goal gets 4 demos with different reset seeds (cube start,
    arm start, expert speed), so ICL can use 2–3 as support demos and one as the query for the same goal.
  - **Data** (`data/ocbench-block/raw/`, copied to `MyDrive/182_final_project/state_bc/ocbench_block/data/`):

    | split | goals × demos | episodes | steps | expert success | per quadrant Q1/Q2/Q3/Q4 | mean length |
    |---|---|---|---|---|---|---|
    | train (seed 0, 4 shards) | 1000 × 4 | 4,000 | 322,992 | 96.2% | 95.3 / 96.9 / 96.7 / 95.9% | 80.7 |
    | val (seed 1) | 100 × 4 | 400 | 31,503 | 97.0% | 95.2 / 95.0 / 100 / 97.2% | 78.8 |

    - Episodes with a mistake: 10.2% of train. They succeed only about 70% of the time, against 99% for clean
      episodes, so most expert failures come from the deliberate mistakes.
    - Each npz holds:
      - per-step `obs` (one extra row per episode), `act`, `block`, `eff` and `mistake`
      - per-episode `goal`, `goal_id`, `demo`, `seed`, `quadrant`, `success`, `success_step` and `speed`
      - `ep_start` / `ep_obs_start` / `ep_len` index arrays
  - **PPO** (`state_bc/ocbench_block/ppo.py`, notebook `notebooks/ocbench_block/Train_OCBench_Block_PPO.ipynb`, built by
    `state_bc/ocbench_block/build_notebook_ocbench_ppo.py`):
    - Env: 1,024 MuJoCo Warp worlds on a Colab GPU, with per-world random goals and auto-reset.
    - Input: the 28-D observation + (goal − centre)·10 + (goal − cube)·10, 32-D in total.
    - Output: the same 7-D action as the demos.
    - Reward: 10 on success, plus 10·ΔΦ with Φ = −(|gripper − cube| + 2|cube_xy − goal|). Time-limit truncations are
      bootstrapped.
    - Network: MLP 3×256, tanh, Gaussian with learned std, running observation normalization.
    - Optimization: 32-step rollouts (32k transitions per update), 5 epochs × 8 minibatches, lr 3e-4 with linear
      decay, γ 0.99, λ 0.95, clip 0.2.
    - Evaluation: deterministic policy on 1,024 fixed starts and goals, reported overall and per quadrant.
    - Resumable from `last.pt` on Drive.
    - Smoke-tested end to end locally on Warp's CPU device (8 worlds); no training numbers yet.
  - **Version pins:** mujoco 4.0.1 with **mujoco-warp 4.0.1**. 4.1.0 renamed `Data.site_xmat`, which OCBench reads, and
    3.5.0 does not import against mujoco 4.0.1.
  - **Next:** run the PPO notebook on a Colab GPU; then BC (goal-conditioned) and ICL transformers (goal inferred from
    support demos) on the scripted data, evaluated on the same random-goal starts.

- **2026-12-05: PPO early-stop gate for overnight runs.**
  - `ppo.py --gate-steps 25_000_000 --gate-success 0.02` (the notebook defaults, `GATE_STEPS` / `GATE_SUCCESS`):
    - At the first evaluation at or past 25M steps, if deterministic eval success is below 2%, the run saves
      `last.pt` and a checkpoint, writes `early_stop.txt` and exits.
    - The idea: a run that hasn't started succeeding by 25M needs a reward or hyperparameter change, not more steps.
  - Set `GATE_STEPS = 0` to always run to `TOTAL_STEPS`.
  - The gate is checked only once, so resuming past 25M won't stop again.
  - Tested on CPU Warp with a 64-step gate: it stopped as expected.

- **2026-12-05: Automatic retries for the overnight PPO run.**
  - **Notebook:** `ATTEMPTS` lists configurations that are tried in order. Each runs in
    `runs/<RUN_NAME>_<attempt>/`.
    - Every attempt except the last stops itself at the first evaluation past 25M steps if deterministic eval
      success is below 2%. The next attempt then starts from scratch.
    - The first attempt that passes the check trains to `TOTAL_STEPS`. The last attempt has no check and always
      runs to the end.
    - On a rerun after a disconnect, attempts with `early_stop.txt` or `done.txt` are skipped, and the current one
      resumes from its `last.pt`.

    | attempt | changes from the defaults |
    |---|---|
    | `a_base` | none: reach weight 1, goal weight 2, initial std 0.61 |
    | `b_calm_reach` | seed 1; initial std 0.37 (fewer cubes knocked off the table early); reach weight 3; entropy 0.001 |
    | `c_big_long` | seed 2; initial std 0.37; reach weight 3; 512-wide MLP; 64-step rollouts; γ 0.995 |

  - **`ppo.py`:**
    - new flags `--w-reach`, `--w-goal`, `--init-log-std`
    - writes `done.txt` when it finishes
  - Smoke-tested on CPU Warp with attempt c's flags: the overrides take effect and `done.txt` is written.

- **2026-12-05: PPO run 1 (L4, 1,024 worlds) crashed at 2.0M steps; fixes for run 2.**
  - **Crash:** at update 63 the policy mean became NaN for every world.
    - Cause: one world's physics blew up. Its state values were huge but not flagged by OCBench's
      `numerical_failure` check, and they went straight into the running observation normalizer, which turned NaN
      for all worlds.
    - Before the crash: eval success 0.3% at 0.8M and 1.6M steps, so it was too early to judge learning.
  - **Speed:**
    - The logged `sps` was a cumulative average including the GPU compile at startup, so it under-reported.
    - From update deltas, training ran at about 4.3k env steps/s. Each evaluation (200 steps × 1,024 worlds) took
      about 50 s.
    - Effective rate: about 3.3k steps/s, i.e. about 2 h to the 25M gate and about 17 h for 200M. Too slow for one
      night.
  - **Fixes in `ppo.py`:**
    - A world whose observation is non-finite or exceeds 1e3, or that OCBench flags as a numerical failure, ends as a
      failed episode with zero reward and is reset. The count is logged as `blowups`.
    - Observations are cleaned and clipped before the normalizer.
    - Minibatches with a non-finite loss are skipped and logged as `skipped_minibatches`.
    - `sps` is now per update, and `wall_min` gives elapsed time.
    - Tested on CPU Warp by injecting NaN and 1e30 into two worlds: both ended with zero reward and were reset,
      and the other worlds were unaffected.
  - **Notebook changes for run 2 (`ppo_run2`):**
    - 4,096 worlds × 16-step rollouts (65k batch, up from 32k), aiming for better GPU use. The speed-up is not measured yet.
    - Evaluation every 50 updates.
    - On a crash, each attempt resumes from `last.pt` up to 3 times.
    - Attempt c now uses 32-step rollouts.

- **2026-12-05/06: PPO run 2 results (`ppo_run2_a_base`, L4, 4,096 worlds, 200M steps).**
  - **Run:**
    - Finished all 200M steps in 345 min of training, including one Colab disconnect and a resume from `last.pt`.
    - About 10.3k steps/s per update, about 7.9k on average including evaluations.
    - Passed the 25M gate at 2.5% (just over 2%), so attempts b and c never ran.
    - Blow-up guard: 96–512 worlds reset in the first 7M steps, then almost none. No NaN crash.
  - **Deterministic eval** (GPU, 1,024 fixed starts and goals):

    | steps | 26M | 50M | 75M | 100M | 125M | 150M | 175M | 200M |
    |---|---|---|---|---|---|---|---|---|
    | success | 2.5% | 7.0% | 8.7% | 11.3% | 14.2% | 15.7% | 17.7% | **19.2%** |

    - Final per quadrant: Q1 32.1%, Q2 17.1%, Q3 15.9%, Q4 13.4%.
    - Mean episode length 160 of 200 steps.
    - Still slowly improving at the end. The learning rate decays linearly to 0, so the flattening is partly the
      schedule.
    - Policy std fell from 0.61 to 0.096.
  - **`train_success` is not a policy success rate.** It is about 36% over the last 30 updates. It counts episodes
    that *ended* in each 16-step window, and successes end early while failures run the full 200 steps, so
    successes are over-represented.
  - **CPU check** of `last.pt` on the CPU env (`block-cpu-lite-single-task1-v0`): 200 episodes per mode, random
    goals balanced over quadrants, seeds 7–8.
    - Deterministic: **39/200 (19.5%)**. Stochastic: **38/200 (19.0%)**. This matches the GPU eval, so the policy
      transfers to the CPU env the demos were collected on, and the noise doesn't help.
    - **What it does:** it moves the cube toward the goal in about 88% of episodes. The median distance falls from
      about 40 cm to about 15 cm. It lifts the cube in about 60% of episodes, and in about 40% it only pushes.
      Success is similar either way.
    - **Failure mode:** precision. It gets the cube close but rarely within the 4 cm success radius. The shaping
      reward (linear in distance) gives almost no extra signal for the last few centimetres.
  - **Comparison:** the scripted expert scores 96–97% on the same task. PPO at 19% is a weak teacher.
  - **Possible improvements** (not run):
    - add a sharp near-goal reward, e.g. `exp(-d / 3 cm)`, or a bonus for being within 8 cm
    - initialise PPO from BC trained on the scripted demos, then fine-tune
    - don't decay the learning rate to 0

- **2026-12-06: BC run 1 on the OCBench block demos: 0/200 in the simulator; PPO pilot setup.**
  - **BC** (`state_bc/ocbench_block/bc.py`; outputs in `state_bc/ocbench_block/results/bc/run1_joint/`):
    - Data: 281,008 training steps from 4,000 demos. The 41,984 steps inside the expert's mistake segments were
      dropped. Validation: 28,277 steps.
    - Input: the same 32-D vector as PPO. Output: the 7 joint/gripper deltas. MSE loss, MLP 3×256 tanh, Adam 3e-4
      with cosine decay, batch 1,024, 50k iterations, on the laptop CPU (about 27 min).
    - Variants: `mlp` (Markov, same shape as the PPO actor) and `hist8` (also sees the previous 8 actions).
    - Evaluation: 200 random-goal episodes, balanced over quadrants, seed 2026, CPU env.

    | variant | val MSE | val R² (joints 1–6, gripper) | rollout success | cube lifted |
    |---|---|---|---|---|
    | mlp | 0.00121 | .97 .95 .94 .94 .60 .85 / .98 | **0/200** | 4.0% |
    | hist8 | 0.00041 | .98 .98 .97 .96 .47 .98 / .99 | **0/200** | 1.5% |
    | scripted expert, same starts | | | **190/200 (95%)** | |

  - **Where it fails** (12 episodes per variant):
    - BC heads for the cube but stops short. The closest the gripper gets is a median **5.9 cm** (mlp) or
      **8.4 cm** (hist8) from the cube, against 0.4 cm for the expert.
    - It never closes the gripper within 3 cm of the cube. It goes down to table height beside the cube and misses
      the grasp.
    - **Reading:**
      - Per-step actions are accurate (R² about 0.95), but they are joint-angle deltas. Small errors in six joints
        add up to centimetres of gripper error, and grasping needs about 1 cm.
      - The expert avoids this because it plans in gripper space and solves IK every step against the arm's
        current pose, so it corrects drift.
      - The same precision problem limits PPO (run 2 got the cube to about 15 cm but rarely inside 4 cm).
      - The action history makes the per-step fit better but the rollouts worse.
  - **Calibrating early PPO signals** (CPU re-evaluation of run 2 checkpoints, 120 episodes each, seed 11):

    | steps | success | within 8 cm | within 15 cm | median final distance | closer than start | lifted |
    |---|---|---|---|---|---|---|
    | 9.8M | 0.8% | 0.8% | 10.8% | 39.4 cm | 45% | 9% |
    | 19.7M | 0.0% | 0.8% | 13.3% | 33.1 cm | 63% | 23% |
    | 26.2M | 3.3% | 5.0% | 20.0% | 25.7 cm | 69% | 25% |
    | 49.2M | 5.8% | 11.7% | 31.7% | 22.3 cm | 69% | 44% |
    | 98.3M | 10.8% | 18.3% | 38.3% | 19.7 cm | 78% | 51% |
    | 200.0M | 15.8% | 21.7% | 49.2% | 15.1 cm | 84% | 61% |

    Within-15 cm and the median distance move well before success, so they are usable early signals.
  - **PPO changes:**
    - `ppo.py` evaluations now report `within_8cm`, `within_15cm` and `median_final_cm`.
    - New flags:
      - `--w-prec` / `--w-reach-prec`: a sharp exp(−d / 3 cm) term in the shaping potential for the cube-to-goal
        and gripper-to-cube distances
      - `--lr-schedule const`
      - `--init-from` (start from a bc.py checkpoint), `--freeze-norm`, `--critic-warmup`
    - New defaults reproduce run 2. Smoke-tested on CPU Warp.
  - **Pilot notebook** `notebooks/ocbench_block/Pilot_OCBench_Block_PPO.ipynb` (built by
    `state_bc/ocbench_block/build_notebook_ocbench_ppo_pilot.py`):
    - Runs each candidate for 20M steps (about 40 min on an L4) with a constant learning rate.
    - Plots each candidate against run 2's curve and prints a verdict. A candidate is worth a full run if it has at
      least 3× run 2's success (≥ 3%), or at least 2× its within-15 cm rate (≥ 27%) with a median final distance
      ≤ 25 cm.
    - Candidates: `prec` and `prec_ent`. `bc_prec` is disabled because BC scores 0%.

- **2026-12-06: BC run 2: gripper-space ("end-effector") actions. 3.5% and 2%, against 0% for joint-space BC.**
  - **Why:**
    - The expert plans gripper poses and turns them into joint actions every step with
      `env.joint_position_action` (IK from the current joints), so its gripper position never drifts.
    - Joint-space BC (run 1) stopped 6–8 cm from the cube.
  - **Data:**
    - `collect.py` now also records the expert's gripper-space command each step, `ee_act`:
      [dx, dy, dz, dyaw, dgripper] / the env's ee delta limits (0.25 m, 0.25 m, 0.25 m, 1.5 rad, 0.6).
    - It is captured by wrapping `joint_position_action` (`state_bc/ocbench_block/ee_actions.py`).
    - `ee_actions.ee_to_joint` converts it back with the same IK call.
    - Re-collected into `data/ocbench-block/raw_ee/` with the same seeds. Episodes, joint actions and successes are
      identical to `raw/`.
    - Converting the labels back reproduces the expert's joint action with median error 0 and max under 0.1. One
      episode in about 4,000 reaches 1.35, probably a different IK branch.
    - Driving the expert from its ee labels instead of its joint actions: 39/40, against 39/40 for the expert.
  - **BC** (`bc.py --action ee --data .../raw_ee`; otherwise as in run 1; outputs in
    `state_bc/ocbench_block/results/bc/run2_ee/`):

    | variant | val MSE | val R² (dx dy dz dyaw dgrip) | rollout success (200) | cube lifted |
    |---|---|---|---|---|
    | ee mlp | 0.00193 | .93 .98 .96 .85 .98 | **7/200 (3.5%)** | 10.5% |
    | ee hist8 | 0.00061 | .98 .99 .99 .98 .99 | **4/200 (2.0%)** | 9.0% |
    | joint mlp (run 1) | | | 0/200 | 4.0% |
    | expert, same starts | | | 190/200 | |

  - **Where it fails now** (12 traced episodes, ee mlp):
    - **Reaching now works.** The gripper gets to within 1–4 cm of the cube, at cube height, in most episodes.
    - **The grasp sequence falls apart.** The gripper opens and closes at the wrong moments, sometimes closing in
      mid-air. It drifts off and comes back, or ends up holding the cube for 100+ steps without lifting it
      (episode 10).
    - **Reading:** the remaining problem is the expert's hidden timing.
      - Its keyframe plan (random approach height, an optional pause, timed gripper close and lift) decides when to
        descend, close and lift. The current state doesn't show where in the plan it is.
      - In states that look the same, the expert sometimes waits and sometimes moves, so an MSE policy averages
        the two and stalls or dithers. This is the same non-Markov problem as Push-T.
      - The action history doesn't fix it.
  - **Next options** (not run):
    - action chunks in gripper space (predict the next ~10 commands, execute ~5), so the policy commits to a
      descend → close → lift sequence
    - add a state history
    - DART-style noisy data so BC learns recoveries

- **2026-12-06: BC run 3: gripper-space action chunks. 34% success (best BC so far, above PPO run 2's 19%).**
  - `bc.py --chunk K --execute E`:
    - The MLP predicts the next K gripper-space commands at once.
    - The loss is masked past the episode end and on mistake steps.
    - In rollouts the first E commands run open-loop (each still converted by IK at its own step), then it predicts
      again.
    - The idea is to commit to a whole descend → close → lift sequence instead of re-deciding (and averaging) every
      step.
  - Setup: MLP 3×512 tanh, 50k iterations, otherwise as in run 2, on CPU (about 40 min). Same 200 evaluation
    episodes. Outputs in `state_bc/ocbench_block/results/bc/run3_chunk/`.

    | variant | val MSE (all chunk steps) | val R² of first action (dx dy dz dyaw dgrip) | success (200) | per quadrant Q1/Q2/Q3/Q4 | lifted | median final distance |
    |---|---|---|---|---|---|---|
    | chunk 10, execute 5 | 0.0083 | .88 .95 .94 .81 .97 | **68/200 (34.0%)** | 36 / 30 / 28 / 42% | 42.5% | 21.9 cm |
    | chunk 20, execute 10 | 0.0145 | .83 .94 .93 .78 .97 | 45/200 (22.5%) | 24 / 26 / 22 / 18% | 30.0% | 26.5 cm |
    | no chunks (run 2, ee mlp) | | | 7/200 (3.5%) | | 10.5% | 36.8 cm |
    | PPO run 2 (CPU check) | | | 19% | | ~60% | ~15 cm |
    | scripted expert | | | 190/200 (95%) | | | |

  - **Reading:**
    1. **Chunking was the missing piece.** It is a 10× gain over single-step gripper-space BC, which confirms that
       the expert's hidden timing was the main obstacle once joint drift was removed.
    2. **Long chunks hurt.** 20 / 10 is worse than 10 / 5: longer open-loop stretches react less to what actually
       happens.
    3. **Overfitting.** The 10 / 5 train loss (0.0035) is well below validation (0.0083), so more data or
       regularization may help.
  - **Next options** (not run):
    - shorter execution (10 / 3, or 10 / 1 with ACT-style temporal ensembling)
    - more demos
    - DART noise
    - add a short state history
    - use chunk-BC as the starting policy for PPO (this needs chunk support in ppo.py)
- **2026-12-06: BC run 3 tuning: execute/ensemble sweep, then regularization. Dropout 0.1 reaches 67.5%.**
  - **Code:** `bc.py eval CKPT [--execute E] [--ensemble M]` re-evaluates a checkpoint with a different execute
    length or ACT-style temporal ensembling (predict every step, average overlapping chunks with weights
    exp(-m*i), oldest first). New training flags `--dropout` (after every hidden tanh) and `--weight-decay`
    (AdamW); the checkpoint stores dropout.
  - **Sweep on the run-3 chunk-10 checkpoint** (200 episodes, seed 2026; `results/bc/run3_chunk/c10x5_sweep/`):

    | execution | success | lifted | median final |
    |---|---|---|---|
    | execute 1 | 7.0% | 10.5% | 36.2 cm |
    | execute 2 | 14.0% | 22.5% | 29.5 cm |
    | execute 3 | 23.5% | 33.5% | 23.3 cm |
    | execute 5 (trained) | 34.0% | 42.5% | 21.9 cm |
    | execute 7 | 38.0% | 43.5% | 19.9 cm |
    | execute 10 | 25.0% | 31.0% | 29.2 cm |
    | ensemble m=0.01 | 31.5% | 40.5% | 24.9 cm |
    | ensemble m=0.1 | 24.5% | 33.5% | 26.2 cm |
    | ensemble m=0.5 | 11.0% | 15.0% | 35.1 cm |

    Re-planning more often hurts, and ensembling hurts too: averaging blurs the grasp timing. 5 and 7 are within
    noise (SE about 3.4 points at n=200).
  - **Regularized retrains** (chunk 10, execute 5, gripper-space, 50k iterations; `results/bc/run4_reg/`):

    | variant | train / val MSE | success (exec 5) | per quadrant | lifted | median final | success (exec 7) |
    |---|---|---|---|---|---|---|
    | run 3 baseline | 0.0035 / 0.0083 | 34.0% | 36 / 30 / 28 / 42 | 42.5% | 21.9 cm | 38.0% |
    | **dropout 0.1** (`do1`) | 0.0069 / 0.0068 | **67.5%** | 74 / 70 / 64 / 62 | 74.0% | **2.8 cm** | 63.5% |
    | dropout 0.2 + wd 0.05 (`do2_wd`) | 0.0081 / 0.0072 | 42.5% | 44 / 48 / 32 / 46 | 50.5% | 19.5 cm | |
    | 512×4, dropout 0.2 (`big_do2`) | 0.0058 / 0.0067 | 64.5% | 76 / 60 / 62 / 60 | 71.0% | 3.3 cm | 57.0% |
    | scripted expert | | 95% | | | | |

  - **Reading:** overfitting was the main remaining problem. Mild dropout closes the train/val gap and doubles
    success; the median episode now ends inside the 4 cm success radius. Too much regularization (weight decay
    0.05) underfits. A bigger network does not help. Execute 5 stays the best setting once the model is regularized.
    Best BC is now `bc_run4_reg/do1` at 67.5%, well above PPO run 2 (19%).
  - **Next options:** more demos, DART noise, dropout 0.05 / 0.15, chunk-BC as PPO init, and the transformer/ICL
    models on the same data with chunked gripper-space outputs.
- **2026-12-06: PPO pilot 1 (20M steps each, constant LR, `notebooks/ocbench_block/Pilot_OCBench_Block_PPO.ipynb`).**
  - Eval at 20M (4,096 episodes), against run 2 at about 20M:

    | run | success | within 8 cm | within 15 cm | median final |
    |---|---|---|---|---|
    | run 2 (linear shaping) | ~0% | 0.8% | 13.3% | 33.1 cm |
    | **`prec`** (`--w-prec 3 --w-reach-prec 1`) | **3.8%** | 7.1% | 20.2% | 28.6 cm |
    | `prec_ent` (+ `--ent-coef 0.0005`) | 1.4% | 3.8% | 14.8% | 33.9 cm |

  - `prec` passes the verdict rule (at least 3% and at least 3× run 2). It was still rising steeply at 20M (0.4%
    at 10M, 1.7% at 15M, 3.8% at 20M). `prec_ent` fails: the entropy bonus slows learning.
  - The `train_success` field in the log spikes to about 40% on some updates. That is an artifact: most 16-step
    rollout windows only see the episodes that terminate early, which are the successes. Use the eval numbers.
  - **Next:** a full-length run with the `prec` settings (precision terms, constant LR) in the main notebook.
- **2026-12-06: PPO run 3 set up (`notebooks/ocbench_block/Train_OCBench_Block_PPO.ipynb`, `RUN_NAME = "ppo_run3"`).**
  - All attempts use pilot 1's `prec` settings (`--w-prec 3 --w-reach-prec 1 --lr-schedule const`). The ladder:
    1. `a_prec`
    2. `b_prec_seed1` (new seed)
    3. `c_prec_big` (hidden 512, ungated)
  - Same gate as before: below 2% at the first eval after 25M steps hands over to the next attempt. The pilot was
    at 3.8% by 20M.
  - 200M steps, about 6 h on an L4.
- **2026-12-06: Branch reorganized into per-task folders** (see [Folder layout](#folder-layout-reorganized-2026-12-06)).
  - `state_bc/` now holds `pusht_maniskill/`, `pusht_mujoco/`, `ocbench_block/` and `report_draft/`. Results are grouped
    by policy type (`results/bc/`, `results/icl/`).
  - Notebooks moved to `notebooks/<task>/`. The builders now write there and read code from their own folder.
  - Notebooks that were rebuilt (path text only): OCBench PPO and pilot, MuJoCo BC, ICL transformer, MPPI demos,
    and MPPI pilot v3. The notebooks kept as run (runs 1–4, MPPI pilots 1–2) were moved unchanged.
  - Drive paths are unchanged, so resumes still find their runs.
  - Checks:
    - `test_figures` and `test_icl_offline` (13 tests) pass.
    - The OCBench modules import and `bc.py eval` runs from the new folder.
    - `test_offline` needs `h5py`, which this local environment does not have (the same before the move).
- **2026-12-06: No released OCBench policies; BC scaled to the paper's recipe (run 5, Colab notebook).**
  - **Search:** OCBench ([repo](https://github.com/seohongpark/ocbench), [HF datasets](https://huggingface.co/datasets/seohongpark/ocbench),
    [paper](https://arxiv.org/abs/2610.07056)) releases datasets and training code only, no checkpoints. I found no
    trained block policy elsewhere either.
  - **Paper results for `block-lite-single-task1`** (summarized from the paper, not checked against the table text):
    - task1 has a fixed target
    - scripted expert 97% on 10K demos
    - BC 93%, FBC 64%, FSQBC 96%
  - **Paper BC command** (`impls/commands.sh`): resmlp 8 × 1024 with layer norm, lr 1e-4 constant, batch 1024,
    `--action_chunk_length=3` (whole chunk executed open-loop), 2M steps, `--success_only=1`, L2 loss.
  - **Gap to our best BC (67.5%):**

    | | paper | our run 4 |
    |---|---|---|
    | network | 8 × 1024 resmlp | 3 × 256 |
    | training | 2M steps | 50k steps |
    | demos | 10K | 4K |
    | targets | fixed | random |

  - **Data:** collected 12K more random-goal demos with `collect.py --seed 1 --goals 3000 --demos 4 --shards 12`,
    saved as `data/ocbench-block/raw_ee/train_s4..15.npz` (expert success 94.9–97.1% per shard). Together with
    `train_s0..3` that is 16K episodes. After `--success-only`, mistake steps are dropped: 15,376 episodes and
    1.07M training steps.
  - **Code (`bc.py`):**
    - `--arch resmlp`: OCBench-style residual MLP; blocks h += GELU(Linear(LayerNorm(h))) and a zero-initialized head
    - `--success-only`
    - `--lr-schedule const`
    - `--device` (CUDA training; the simulator evaluation stays on CPU)
    - `--save-every` with automatic resume from `last.pt` (optimizer state included; tested by killing and rerunning)
    - `--eval-every`: periodic 200-episode simulator evaluation that keeps `best.pt`; at the end, `best.pt` is
      re-evaluated on the final starts
    - evaluation pools now use the `spawn` start method, so they are safe after CUDA initializes
  - **Notebook:** `notebooks/ocbench_block/Train_OCBench_Block_BC.ipynb`, built by `build_notebook_ocbench_bc.py`.
    - Downloads the 16 shards plus `val.npz` from the repo's Git LFS files and caches them on Drive.
    - Trains three configs, each 1M steps (about 1 h on an L4; untimed):
      - `a_paper_c3`: the paper recipe
      - `b_paper_c10x5`: chunk 10, execute 5
      - `c_paper_c3_do`: the paper recipe + dropout 0.1
    - Evaluates `last.pt` and `best.pt` on 500 episodes.
    - Output goes to `runs/bc_run5_scaled_<config>/`, resumable.
  - **Local check:** a 40-step smoke run on the full 16K-episode data with the 8.46M-parameter network runs end to end
    (training, periodic evaluation, `best.pt`, final evaluation).
- **2026-12-06: BC run 5 (paper-scale BC on Colab L4): 93.8%, close to the expert's 95.8% on the same starts.**
  - **Setup:** 16K random-goal demos, resmlp 8 × 1024, 1M steps each. Final evaluation: 500 episodes, seed 2026,
    quadrant-balanced random goals. `best.pt` was chosen by the 200-episode checks on separate starts (seed 2027),
    so the final numbers do not leak.
  - **Results** (`results/bc/run5_scaled/summary.json`, `notebook.log`):

    | config | checkpoint | success | Q1 / Q2 / Q3 / Q4 | lifted | median final |
    |---|---|---|---|---|---|
    | `a_paper_c3` (paper recipe) | last | 87.6% | 87 / 79 / 91 / 93 | 91.8% | 1.75 cm |
    | | best (500k) | 87.2% | 90 / 86 / 86 / 87 | 92.2% | 1.59 cm |
    | `b_paper_c10x5` | last | 92.2% | 93 / 91 / 94 / 91 | 95.2% | 1.66 cm |
    | | best (700k) | 92.2% | 89 / 91 / 94 / 94 | 95.2% | 1.67 cm |
    | `c_paper_c3_do` (+ dropout 0.1) | last | 92.2% | 97 / 92 / 87 / 93 | 95.4% | 1.38 cm |
    | | **best (700k)** | **93.8%** | 95 / 94 / 95 / 91 | 97.4% | 1.34 cm |
    | scripted expert, same 500 starts | | 95.8% | 97 / 97 / 94 / 95 | | |
    | run 4 BC (3 × 256, dropout), 200 starts | | 67.5% | | 74.0% | 2.8 cm |

  - **Reading:**
    1. Scale was the missing piece: the same data and actions with a 30× larger network trained 20× longer went from
       67.5% to 88–94%.
    2. On random goals we match the paper's fixed-goal BC (93%) and are within 2 points of our own expert.
    3. Dropout still helps with chunk 3. Chunk 10 / execute 5 matches it without dropout.
    4. The periodic checks show `a` peaking around 500k steps, so more steps alone would not fix it.
  - **Time:** about 2 h 40 min per config (9,520–9,578 s), so about 8 h for all three. That is longer than my
    5.5–7 h estimate. Training ran at about 9.5 ms per step on the L4, against the 4–6 ms I had assumed; the
    simulator checks add about 4% on top.
  - **Best teacher:** `runs/bc_run5_scaled_c_paper_c3_do/best.pt` on Drive (8.46M parameters, gripper-space
    actions, chunk 3, run with `bc.py eval`).
  - **Decision (2026-12-06), not BC-initialized PPO:** the PPO teacher stays trained from scratch.
    - Starting PPO from BC weights would make it a tuned copy of the BC teacher. That is the same coupling as our
      earlier BC-from-PPO teacher, in reverse.
    - It would break both the BC vs PPO comparison and the independence of the ICL policy population.
    - If PPO needs help, the fair lever is giving it the same gripper-space action space (OCBench's IK, no demos).
    - BC-initialized PPO may only appear as a separately labeled "demos + RL" result.
- **2026-12-06: Data issue: `val.npz` duplicates training episodes.**
  - The 12K demos collected for BC run 5 used `--seed 1`, the seed `val.npz` was collected with. `collect.py` draws
    goal lists and episode seeds from `--seed`, so all 400 `val.npz` episodes are also in `train_s4..15`.
  - **Effect:** BC run 5's validation MSE curves are not a held-out measure.
  - **Not affected:**
    - Every BC success rate: simulator rollouts use fresh starts and goals (seed 2026 for the final evaluation,
      2027 for the periodic checks).
    - Runs 1–4: these trained only on `train_s0..3`, seed 0.
  - **Fix:** a fresh validation set `valfresh_s0..3` (seed 2, 100 goals, 400 episodes) and a test set `test_s0..7`
    (seed 3, 200 goals, 800 episodes). Zero episode overlap among train, valfresh and test, checked by episode seed.
    Expert success was 97–100% on valfresh and 93–97% on test. Seeds 0–3 are now used; new collections should
    start at seed 4.
- **2026-12-06: ICL transformer for the random-goal block task (`ocbench_block/icl.py`,
  `notebooks/ocbench_block/Train_OCBench_Block_ICL.ipynb`).**
  - **Question:** can a transformer infer a hidden goal from k scripted demos and then do the task from a new start?
    It sees only the 28-D OCBench observation. I checked that this contains no goal: two resets with the same seed
    and different goals give identical observations.
  - **Prompt:** `[s_1, a_1, ..., s_N, a_N, s_q] -> next 3 gripper-space actions`.
    - Each support demo contributes 16 evenly spaced (state, action) pairs from its first to its last step, so
      N = 16k; at k = 3 the prompt is 97 tokens.
    - Support and query come from different successful demos of the same goal.
    - The loss is masked on the expert's deliberate-mistake steps.
  - **Training:** k cycles through 0–3. The model is a GPT-2 backbone, 8 layers × 256 (about 6.4M parameters):
    batch 512, lr 3e-4 with warmup and cosine decay, 250k steps on an L4, resumable. Validation MSE is reported per
    k for correct-goal and wrong-goal support on identical queries. `best.pt` is the checkpoint with the lowest k = 3
    correct-goal validation MSE.
  - **Closed-loop test:** CPU MuJoCo on 200 test goals × 2 new starts, with the same starts for every condition:
    - transformer with k = 0–4 correct-goal demos (k = 0 is the floor)
    - transformer with k = 1–4 wrong-goal demos, success measured against the true goal
    - goal-conditioned BC run 5 (sees the goal, so it is the ceiling)
    - the scripted expert

    The support is encoded once per episode with a KV cache; I checked that this matches a full forward pass to
    within 3e-7.
  - **Note:** test goals are new draws, but 4,000 training goals cover the table densely; the median distance to the
    nearest training goal is 0.5 cm. So this tests inferring the goal from demos, not reaching unseen regions.
  - **Local checks:**
    - prompt shapes are correct
    - wrong-goal batches share queries and labels with correct-goal batches
    - a 300-step CPU training run with checkpoints and resume works
    - a 20-episode closed-loop run covers every condition (untrained transformer 0%, run-4 BC 2/4, expert 4/4)
- **2026-12-06: ICL transformer: two changes adopted from Izat's MuJoCo Push-T ICL work** (`izat/mujoco-push-t`,
  `experiments/mujoco_push_t/direct15/`, results in `results/mujoco-pusht/direct15/README.md`).
  - **His result:** a goal-hidden student trained on script demos finished 5/24 with two correct demos, against
    21/24 for the script itself given the true goal. Both wrong-goal and empty prompts finished 0/24.
  - **His design:** a demonstration encoder that estimates the goal from each demo's end state and pools the
    estimates by learned confidence. Short state history at the query, 6-step chunks with 3 executed.
  - **Adopted here:**
    1. Each support demo now ends at its final state, after the last action, with the cube at the goal.
       That action token is zero.
    2. An auxiliary goal head on the query token predicts (goal − centre) × 10, with weight `--goal-aux 0.1`,
       for k ≥ 1. It is a training signal only and never an input. Validation reports its median error in cm per
       k, for correct vs wrong demos.
  - **Smoke check** (2-layer, 64-wide model, 600 CPU steps): goal error at k = 3 was 2.5 cm from correct demos,
    35 cm from wrong-goal demos and 25 cm with no demos. So the demos carry the goal and the model starts reading
    it almost at once.
  - **Not adopted yet:**
    - query-state history
    - multimodal chunk heads

    Revisit them if closed-loop success lags the goal estimate.
- **2026-12-06: ICL transformer aligned to the team spec** (`PushT_ICL_Transformer_Spec.md` on `origin/main`).
  The first version (above) used its own size, optimizer and prompt; it now follows the spec like the other
  transformers. `icl.py`, `build_notebook_ocbench_icl.py` → `Train_OCBench_Block_ICL.ipynb` (`RUN_NAME = icl_spec`).
  - **Now as in the spec:**
    - GPT2Model 12 × 256 × 8 heads, n_inner 1024, gelu_new, no dropout, n_positions 1024, vocab 1 with frozen word
      embedding; 9.75M parameters. Linear state encoder, action encoder and action head, normal(0, 0.02) weights,
      zero biases.
    - Tokens `[s1, A1, ..., sN, AN, s_q]`, where `A_i` is the chunk of H actions from step i (encoder input H × 5).
    - Query-only MSE on the H × 5 prediction before clipping (the old code clamped before the loss); clip to [-1, 1]
      only when executing.
    - State normalization with training mean and max(std, 1e-6).
    - k ∈ {0, 1, 2, 4, 8} (was 0–3); same k within a batch, varied across batches.
    - Anchors (query and support) need H valid future actions in the same episode; no loss masking.
    - H = 1 primary run and H = 8 chunking experiment, both evaluated executing 1 action before replanning
      (was chunk 3, all executed).
    - Wrong-goal control, offline test action MSE (new `icl.py offline`) and closed-loop success.
    - Optimizer as our Push-T v1: AdamW lr 1e-4, warmup 1,000, cosine to 0.1×, no weight decay, clip 1.0, bf16.
  - **Removed from the default** (kept as labelled flags, off): the final-state token (`--final-state`) and the
    goal head (`--goal-aux`), both from Izat's work.
  - **New data, 9 demos per goal** (needed for k = 8 plus a separate query episode): `data/ocbench-block/icl9/`,
    train seed 4 (2,000 goals), val seed 5 (100 goals), test seed 6 (200 goals). New seeds, so no overlap with the
    earlier raw_ee sets (seeds 0–3).
    - Checked: 9 demos for every goal; expert success 95.8% (train), 96.6% (val), 95.8% (test); no start state
      shared between any two splits or with raw_ee; a test goal is a median 0.7 cm from the nearest training goal.
    - 31% of goals have at least one failed demo among their 9. The query is always a successful demo; at k = 8 a
      failed demo can then be in the support (27% of k = 8 prompts).
    - 246 MB in 28 files, tracked with Git LFS (`.gitattributes`).
  - **Choices the spec leaves open** (recorded in `config.json`): one snippet = one whole demo at 16 evenly spaced
    anchors (k = 8 → 257 tokens); batch 64 and 100k steps per config (as v1); `best.pt` = lowest validation MSE at k = 8 with
    correct demos; query anchors skip the expert's deliberate-mistake segments; the query is a successful demo and the
    remaining successful demos fill the support first.
  - **Checks:** 9,750,277 parameters at H = 1; cached prefix vs full forward pass agree to 5e-7 (H = 1 and 8);
    wrong-goal batches share queries and labels with correct-goal ones; k = 0 gives an empty prefix; a CPU smoke run
    of train (with resume checkpoints), `offline` and `eval` (expert 2/2) completes.
- **2026-12-06: ICL batch size back to 64, as in our Push-T v1** (was 256, my choice, not from a pilot).
  `icl.py --batch` default and the notebook's `COMMON` are now 64; with 100k steps this matches v1's samples seen.
  Nothing had been trained with 256.
- **2026-12-07: ICL spec run `icl_spec_h1` results** (Colab L4; Drive `runs/icl_spec_h1/`; session log
  `logs/20261207T003047Z_icl_spec.log`).
  - **Training:** 100k steps in 9,286 s (about 93 ms/step, 2.6 h; my estimate was 45–80 min). `best.pt` = step 92,500.
    Validation MSE at k = 8: correct 0.00127 vs wrong-goal 0.00139. Correct and wrong were equal until about 30k
    steps; the gap then grew to about 9%.
  - **Offline test** (200 new goals, teacher-forced action MSE; correct vs wrong share queries, but each k uses its
    own queries, so rows are not comparable with each other):

    | k | 0 | 1 | 2 | 4 | 8 |
    |---|---|---|---|---|---|
    | correct | 0.00126 | 0.00135 | 0.00143 | 0.00147 | 0.00142 |
    | wrong goal | | 0.00144 | 0.00153 | 0.00158 | 0.00152 |

  - **Closed-loop test** (200 test goals × 2 new starts = 400 episodes per condition, executing 1 action per
    prediction, 4,400 episodes in 29 min):

    | condition | success | Q1 / Q2 / Q3 / Q4 | lifted | median final distance |
    |---|---|---|---|---|
    | k = 0 | 1.5% | 1 / 4 / 1 / 0% | 44.2% | 40.4 cm |
    | k = 1 | 12.0% | 15 / 23 / 4 / 4% | 42.2% | 22.6 cm |
    | k = 2 | 12.8% | 11 / 24 / 9 / 6% | 40.0% | 24.1 cm |
    | k = 4 | 11.5% | 14 / 19 / 5 / 6% | 38.8% | 25.4 cm |
    | k = 8 | 12.2% | 17 / 21 / 5 / 4% | 38.8% | 27.3 cm |
    | k = 1 / 2 / 4 / 8, wrong-goal demos | 2.2 / 1.5 / 1.0 / 1.0% | | 40–43% | 39–40 cm |
    | BC teacher (sees the goal, run 5) | 91.2% | 88 / 90 / 94 / 94% | 95.2% | 1.4 cm |
    | scripted expert | 96.2% | 98 / 94 / 96 / 97% | 100% | 1.6 cm |

  - **Reading:**
    - **The context matters.** With correct demos it succeeds about 12% of the time and ends a median ~24 cm from
      the goal, against 1–2% and ~40 cm with no demos or wrong-goal demos (48 vs 6 successes out of 400). So it
      infers the goal from the demos and uses it.
    - **No gain beyond one demo:** k = 1 to 8 are all 11.5–12.8%.
    - **Main bottleneck is control, not goal inference.** It lifts the cube in only ~40% of episodes in every
      condition, including k = 0, where the goal doesn't matter for grasping; BC lifts in 95%. This matches BC
      without chunks (run 2: 3.5%), which also failed at the grasp sequence. Quadrants 3 and 4 are weaker.
- **2026-12-07: ICL spec run `icl_spec_h8` results** (8-action chunks, executing 1 action then replanning; Drive
  `runs/icl_spec_h8/`; same session log).
  - **Training:** 100k steps in 9,258 s. `best.pt` = step 80,000. Validation chunk MSE at k = 8: correct 0.0041 vs
    wrong-goal 0.0064 (about 57% higher), vs k = 0 at 0.0050. The wrong-goal gap was already 13% at 2.5k steps (h1:
    none until 30k).
  - **Offline test** (chunk MSE; same per-k query caveat as h1):

    | k | 0 | 1 | 2 | 4 | 8 |
    |---|---|---|---|---|---|
    | correct | 0.00507 | 0.00453 | 0.00457 | 0.00454 | 0.00462 |
    | wrong goal | | 0.00676 | 0.00684 | 0.00677 | 0.00697 |

  - **Closed-loop test** (400 episodes per condition, 3,600 episodes in 27 min; BC and expert are in the h1 entry):

    | condition | success | Q1 / Q2 / Q3 / Q4 | lifted | median final distance |
    |---|---|---|---|---|
    | k = 0 | 2.2% | 5 / 1 / 2 / 1% | 45.0% | 39.6 cm |
    | k = 1 | 22.5% | 21 / 25 / 22 / 22% | 50.0% | 18.1 cm |
    | k = 2 | 21.8% | 23 / 25 / 17 / 22% | 48.0% | 19.4 cm |
    | k = 4 | 25.5% | 27 / 29 / 20 / 26% | 51.0% | 18.1 cm |
    | k = 8 | 24.0% | 24 / 24 / 26 / 22% | 47.2% | 19.4 cm |
    | k = 1 / 2 / 4 / 8, wrong-goal demos | 2.2 / 1.2 / 1.2 / 1.2% | | 46–50% | 38–41 cm |

  - **Reading:**
    - **Chunking roughly doubles ICL success** (h1 ~12% → h8 ~22–26%), while the no-demo and wrong-goal controls
      stay at 1–2%. The correct-vs-control gap is now about 90 vs 5 successes out of 400.
    - **The quadrant imbalance is gone:** h1 was weak in Q3/Q4 (4–9%); h8 is 17–29% in every quadrant.
    - **Still flat in k:** k = 1 to 8 span 21.8–25.5% (±~4 points of noise at n = 400), so no clear gain from more
      demos.
    - **Grasping is still the bottleneck:** lifted only ~50% (BC 95%). Chunking helped grasping less than it did for
      BC (run 2 → run 5), so most of the gain is in carrying to the goal once lifted (about half of lifted episodes
      succeed, vs about 30% for h1).

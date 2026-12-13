# Push-T goal inference with in-context learning

**Current handoff (December 13, 2026 UTC)** — [Jimmy’s 15-second Run B follow-up](snapshots/pusht-20261213/RUN_B.md) uses his privately shared checkpoint 631. Launch `bash run_jimmy.sh` in the dedicated checkout on the new cluster. Generate fresh state labels there. Keep the same training budget, seeds and starts, the frozen camera and script students and both evaluation protocols. The [original snapshot](snapshots/pusht-20261213/README.md) used Jimmy’s five-second PPO. The earlier results and proposal below use different demonstration protocols.

> Read `CODEX_CONTEXT.md` and inspect the repository and Git status before making changes. Follow the variable-goal experiment below. Use the transformer spec for the compatible backbone and tokenization details. Follow my current request for the scope of this session.

## Research question

Can a frozen transformer infer an unfamiliar Push-T goal from demonstrations and successfully control the robot, without explicit goal coordinates or test-time weight updates?

## Izat's MuJoCo experiment

The earlier stroke-based MuJoCo results are a model-assisted comparison. A geometric
planner proposes and ranks eight contacts, and a fixed controller executes
the push. PPO learns to select a contact. BC learns that selection from
scripted demonstrations. The successful stroke transformers also use this
controller. The camera stroke policy also uses an image-corrected physics model
to track the T. Their context gains measure goal inference and contact selection
with shared execution. For the original direct-control comparison, PPO must
learn the per-step motor commands and BC must imitate the script's executed
commands on the same action interface. Distill each source into a student
that predicts those commands.
The [direct motor teacher runs](experiments/mujoco_push_t/direct15/README.md)
use tip-relative XY and lift on the full randomized 15-second task. Only the
direct runs' separate 40-start test qualifies a source for this comparison.
The 1,024-demo direct state BC passed its independent test with 32/40
finishes and repeated at 28/40 on a second cohort. Across all 80 starts
the frozen BC finished 60 and the source script finished 67. Its frozen
source is `runs/mujoco-pusht/direct15/intent-bc/frozen-1024.json`; it
retrieves direct motor commands from demonstrated lift/lower segments.
Train a separate student for each teacher. Measure the change in each frozen
student's success with correct, wrong-goal and empty demonstrations on the
same new starts. Report the student action representation and the true-goal
teacher ceiling separately. The study of independent human demonstrations
requires human recordings. [MuJoCo protocol](experiments/mujoco_push_t/teacher_icl/README.md)

The direct sim-state student trained on executed script commands finished 5/24 new
Q1–Q3 goals and 3/24 held-out Q4 goals with two correct demonstrations. The
student trained on the frozen BC teacher's commands finished 4/24 in each split
on the same starts. Both finished zero with wrong-goal or empty prompts. The direct
PPO teachers have separate development records and qualification criteria.
[Frozen checkpoints, datasets and evaluation records](results/mujoco-pusht/direct15/README.md)

## ManiSkill numerical reference

Use Jimmy's shared ManiSkill `PushTVarGoal-v1` environment and its existing reset sampler for the numerical experiment. Nathan's Run 4 BC setup targets the same environment. Target orientation and robot base pose stay fixed. Each episode samples a reachable arm pose from the tip-start library and adds joint noise. The movable T starts with a sampled position and yaw.

| Stage | Starting positions | Target positions | Explicit target coordinates |
|---|---|---|---|
| PPO teacher training | Q1–Q4 | Q1–Q4 | Yes |
| BC teacher training | Q1–Q4 | Q1–Q4 | Yes |
| Transformer training | Q1–Q4 | Q1–Q3 only | Hidden |
| Transformer validation | Q1–Q4 | Separate goals and episodes in Q1–Q3 | Hidden |
| In-distribution test | Q1–Q4 | Separate unseen goals in Q1–Q3 | Hidden |
| Out-of-distribution test | Q1–Q4 | Q4 | Hidden. Demonstrations convey the goal. |

Q4 starts and trajectories that pass through Q4 are allowed during transformer training. The holdout applies to target positions so the experiment isolates generalization to unfamiliar goals. Use the shared environment's quadrant origin and sampling bounds. Match the reset sampler across splits and use the same evaluation seeds across context conditions. The block starts 8–30 cm from the goal, so start observations can carry some information about the goal even when goal coordinates are hidden. Retain the no-context control to measure what the learner can infer from the observation alone.

Shared environment source: `state_rl/pusht_vargoal.py` on `jimmy-state-rl` at commit `c87d8ae3669c10894d765df2d0dd4b61c010e272`.

## Episode duration

Allow 15 simulated seconds for training episodes, scripted demonstrations, and closed-loop policy and transformer evaluations. The MuJoCo benchmark executes 150 commands at 10 Hz. A 20 Hz environment executes 300 commands and a 50 Hz environment executes 750. Report success reached during the episode and success at the deadline. Historical five-second scores retain their original horizon.

## Goal-conditioned teachers

Train PPO with randomized starts and targets across Q1–Q4, using numerical robot state, movable block pose, and explicit target coordinates. Collect demonstrations across that workspace and train a numerical BC teacher with the same goal-conditioned input. If BC learns from PPO demonstrations, describe the comparison as PPO and distilled BC. Validate both teachers across all quadrants and freeze them before collecting transformer supervision.

## Transformer prompts and training

Each prompt uses one expert and one target. Collect multiple episodes with that same expert and target from different starting configurations. Use distinct episodes for support demonstrations and query observations. Teacher actions on query observations serve as labels.

Keep robot state and the movable block pose in both support and query inputs. Exclude target coordinates, goal-relative features, and simulator-state fields that reveal the target. Demonstration movements and final block poses can convey the intended destination.

Nathan's historical mixed-source setup trained one learner on PPO and BC prompts. For Izat's current comparison, train a separately initialized learner for each teacher. The numerical motor reference uses 12 causal layers, width 256 and eight attention heads. For a comparison of pixel and numerical inputs, use the same recorded actions and match the backbone and training budget. The motor learner predicts one action at a time. Use Q1–Q3 targets for training and select checkpoints on separate Q1–Q3 validation goals.

Use [the transformer spec](PushT_ICL_Transformer_Spec.md) for backbone and tokenization details. Its earlier split focuses on held-out policies. The primary split for this experiment holds out goal locations.

## Frozen evaluation

Evaluate on unseen Q1–Q3 goals and separately on Q4 goals. For each target, provide expert demonstrations for that goal and roll out from separate initial configurations. Predict and execute one action at a time with frozen weights. Q4 demonstrations are available as evaluation context.

Compare correct-goal demonstrations, equally sized wrong-goal demonstrations from the same expert, and no context. Match query states, rollout starts, and support duration across conditions. Vary context size and report action error, closed-loop success, alignment overlap, and the gap to the expert.

Include a baseline that estimates the goal from the final block pose in a successful demonstration and passes it to a goal-conditioned BC policy trained on the same Q1–Q3 source data.

## Status and extensions

The existing fixed-target teacher and transformer pilots are preliminary work. The variable-goal setup above is the new experiment design. The hypothesis is that correct demonstrations improve control of unfamiliar targets, including Q4.

Later experiments can hold out starting configurations, compare action chunking, or add vision and proprioception. In the visual setting, hide the target outline in the transformer's rendered observations.

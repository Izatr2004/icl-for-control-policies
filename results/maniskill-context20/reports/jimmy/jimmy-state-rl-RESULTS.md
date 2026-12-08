# ICL transformer results (Jimmy, state_icl/)

Learner: 9.75M-parameter GPT-2-style transformer, goal removed from its input. Teacher: `state_rl/teachers/ppo_vargoal_seed1_50M.pt`.
Schedule: 100k steps, batch 64, lr 1e-4, 1k-step warmup, cosine decay to 10%, fp16 on Kaggle T4s. Data: 2,048 Q1–Q3 training
goals × 10 episodes. Evaluation: 128 goals × 4 starts per split, same starts for every condition. Numbers are
success-once / success-at-end (%), PPO demonstrations, k = 4 unless stated.

## Main result, 3 seeds (Kaggle: Train_PushT_ICL_PPO_NathanRecipe seeds 0–1, Train_PushT_ICL_PPO_Seed2_Baselines seed 2)

| | Seed 0 | Seed 1 | Seed 2 | Mean |
|---|---|---|---|---|
| Q1–Q3 test | 93.8 / 87.1 | 91.8 / 86.5 | 91.4 / 86.9 | 92.3 / 86.8 |
| Q4 test | 89.5 / 79.9 | 87.9 / 74.4 | 85.4 / 70.9 | 87.6 / 75.1 |

Wrong-goal demonstrations 2–5% success-once, no demonstrations 0–1.4%. Teacher with the true goal on the same starts:
92–94% (Q1–Q3), 94–95% (Q4).

## Goal-estimate baseline (`goal_baseline.py`)

Goal = mean final T position over the k context demonstrations; the PPO teacher gets that estimate in place of the true goal.

| k = 4 | Goal estimate + teacher | Goal error |
|---|---|---|
| Q1–Q3 test | 84.2 / 44.7 | 0.59 cm mean |
| Q4 test | 73.2 / 3.1 | 0.77 cm mean |

k = 1–8 give the same picture. The estimate is within a centimetre, but the teacher pushes the T to that slightly wrong
spot, so it rarely ends above the 90% overlap bar. The transformer holds far better, so it is not just reading off the
endpoint. Caveat: this is the simplest estimator.

## Goal-seeing ceiling

Same transformer and schedule, goal visible (`PUSHT_ICL_KEEP_GOAL=1`), no demonstrations (k = 0), trained on Q1–Q3 only.

| | Ceiling | ICL transformer (3-seed mean) |
|---|---|---|
| Q1–Q3 test | 93.4 / 89.1 | 92.3 / 86.8 |
| Q4 test | 94.3 / 91.6 | 87.6 / 75.1 |

Imitation itself generalizes to Q4; the Q4 holding drop appears only when the goal must be inferred from context.

## Earlier run (superseded)

PPO + BC mixture, 50k steps, constant lr (Train_PushT_ICL_TwoSeed): Q1–Q3 83 / 68, Q4 78 / 56 (2-seed mean). The gap to
the 100k warmup + cosine runs came from the schedule.

## Teacher at 15 s (CPU physics, 100 test episodes per quadrant)

The frozen 5 s PPO teacher run for 300 steps: 93 / 87 (vs 92 / 85 at 100 steps). No retraining needed for 15 s.

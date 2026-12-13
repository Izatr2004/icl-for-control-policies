# Matched one-second context on ManiSkill Push-T

Three goal-blind students each learned from a single teacher. State PPO and direct script students used the same 28 numerical inputs. The camera student used 21 robot fields plus a goal-hidden 64 × 64 RGB image. The teacher saw the goal. All students output seven native joint deltas.

Each arm used the same 60 training targets, 1,440 independent 300-step training query episodes, and 2,400 one-second clips from two curves per target. Each clip supplied 12 fixed observation/action pairs across 20 ticks. Three random seeds per arm trained for 24,000 AdamW updates, with 16 prompts and 16 query labels per prompt. Every evaluation used the final update.

On each of 24 fresh evaluation curves, all configurations, seeds and context counts used the same 20 independently randomized physical query starts. Every query had 300 control ticks at 20 Hz. Q1–Q3 and Q4 each have 12 curves and 240 physical starts. The native criterion is at least 90% T overlap and includes orientation. Center distance alone does not measure alignment.

The main sweep nests the first 0 through 20 one-second teacher nudges. Waypoints are the midpoints of equal arc-length intervals and approach the target. More context therefore also supplies a closer landmark. The three teacher policies have different native success rates. The script is synthetic demonstration data.

Jimmy’s state teacher is the 50M-transition PPO distributed on his branch. Its original episode deadline was five seconds. The single-camera PPO is Clifford’s frozen 15-second precision checkpoint. Their prior training histories differ. The 15-second supervision and evaluation budgets match for the three ICL students. Q4 is a held-out quadrant for these students. Teacher development included Q4.

Success and distance graphics include 95% percentile intervals from 2,000 paired resamples of training seeds and target curves. Q1–Q3 resampling preserves quadrant representation. Each curve keeps all its matched query starts. Intervals for neighboring counts are pointwise. A separate wrong-target check at 1, 10 and 20 demos substitutes a different target from the same quadrant.

Student metrics and paired source differences include every dose. Positive distance gain refers to a reduction in final distance. The raw rollout array axes are context count, training seed, target index and query start. The support geometry table records actual physical start, final visible position and post-clip position. Files with teacher reference scores use the identical query starts.

| Split | Student | Reached 0 / 1 / 10 / 20 (%) | Finished 0 / 1 / 10 / 20 (%) | Final distance 0 / 20 (cm) |
|---|---|---|---|---|
| id | Simulator-state PPO | 0.3 / 4.0 / 4.4 / 5.3 | 0.3 / 1.1 / 0.6 / 0.6 | 14.5 / 6.2 |
| id | Camera PPO | 0.1 / 1.4 / 1.4 / 1.8 | 0.0 / 0.8 / 0.4 / 0.4 | 16.2 / 11.3 |
| id | Direct script | 0.4 / 0.1 / 0.1 / 0.1 | 0.0 / 0.0 / 0.0 / 0.0 | 21.5 / 17.2 |
| q4 | Simulator-state PPO | 0.4 / 0.4 / 0.1 / 0.4 | 0.0 / 0.0 / 0.0 / 0.0 | 20.2 / 11.4 |
| q4 | Camera PPO | 0.0 / 0.0 / 0.1 / 0.0 | 0.0 / 0.0 / 0.0 / 0.0 | 18.9 / 14.3 |
| q4 | Direct script | 0.0 / 0.3 / 0.0 / 0.1 | 0.0 / 0.1 / 0.0 / 0.1 | 23.3 / 19.4 |

| Split | Goal-aware teacher | Reached at least once (%) | At goal after 15 s (%) |
|---|---|---|---|
| id | Simulator-state PPO | 96.2 | 91.7 |
| id | Camera PPO | 47.1 | 37.9 |
| id | Direct script | 92.9 | 92.1 |
| q4 | Simulator-state PPO | 95.4 | 93.3 |
| q4 | Camera PPO | 48.3 | 41.2 |
| q4 | Direct script | 89.2 | 89.2 |

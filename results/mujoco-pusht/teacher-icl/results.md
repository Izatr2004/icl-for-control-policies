# MuJoCo hidden-goal transformer evaluation with model-assisted teachers

All four demonstration sources use shared geometric contact planning and stroke execution. The positive stroke-student results measure the effect of demonstrations with that controller available. The direct-action student rows report motor imitation from the same assisted teachers.


## Independent numerical confirmation on 48 fresh goals

For each goal, both stroke students received the same pair of unfiltered demonstrations from their own teacher and faced the same new query start. The revised model selects support frames around contacts and changes in motion. Its training targets are estimated from training demonstrations using the known controller. At deployment it receives only observed motion and actions. Both students use the same stroke executor.

| Source | Split | Student | Empty | One correct | Two correct | Two wrong | Change vs. empty | Teacher with true goal |
|---|---|---|---:|---:|---:|---:|---:|---:|
| state-ppo | ID | Uniformly sampled | 0/24 | 6/24 | 8/24 | 0/24 | +33.3 pp | 22/24 |
| state-ppo | ID | Contact and motion frames | 0/24 | 8/24 | 15/24 | 0/24 | +62.5 pp | 22/24 |
| state-ppo | Q4 | Uniformly sampled | 0/24 | 4/24 | 10/24 | 1/24 | +41.7 pp | 24/24 |
| state-ppo | Q4 | Contact and motion frames | 0/24 | 13/24 | 10/24 | 0/24 | +41.7 pp | 24/24 |
| state-bc | ID | Uniformly sampled | 0/24 | 11/24 | 6/24 | 0/24 | +25.0 pp | 24/24 |
| state-bc | ID | Contact and motion frames | 0/24 | 11/24 | 17/24 | 0/24 | +70.8 pp | 24/24 |
| state-bc | Q4 | Uniformly sampled | 0/24 | 7/24 | 7/24 | 1/24 | +29.2 pp | 24/24 |
| state-bc | Q4 | Contact and motion frames | 0/24 | 10/24 | 14/24 | 1/24 | +58.3 pp | 24/24 |

The [registered protocol](confirmation-numerical-actions-v1/manifest.json) lists all goals, query seeds and frozen checkpoints. The [paired confirmation results](confirmation-numerical-actions-v1/summary.json) include per-contrast gains, losses and reaches.

## Teacher benchmark

The held-out teacher benchmark gives each teacher the true goal on the same 40 randomized starts across all four quadrants.

| Teacher | Tracking version | Reached | Finished |
|---|---|---:|---:|
| state-ppo | Original | 40/40 | 39/40 |
| state-bc | Original | 40/40 | 39/40 |
| camera-ppo | Original | 36/40 | 33/40 |
| camera-bc | Original | 37/40 | 37/40 |
| camera-ppo | Corrected camera crop | 37/40 | 34/40 |
| camera-bc | Corrected camera crop | 38/40 | 38/40 |

The original camera tracker could throw an exception when a proposed T pose fell outside the image. The original benchmark scores these as failures. The corrected tracker rejects off-image candidates. Both versions use the same actor weights.

## Original student evaluation

Each cell gives successful finishes at 15 seconds, with a 90% overlap threshold. The four conditions for a student use the same 12 fresh query starts in each split. Training used Q1–Q3 goals. ID uses new Q1–Q3 goals. Q4 measures held-out-region performance.

| Teacher source | Student | Split | No demo | One correct | Two correct | Two wrong | Two correct minus empty |
|---|---|---|---:|---:|---:|---:|---:|
| state-ppo | 12-layer motor | ID | 0/12 | 0/12 | 0/12 | 0/12 | +0.0 pp |
| state-ppo | 2-layer motor | ID | 0/12 | 0/12 | 0/12 | 0/12 | +0.0 pp |
| state-ppo | 2-layer stroke | ID | 0/12 | 5/12 | 4/12 | 0/12 | +33.3 pp |
| state-ppo | 12-layer motor | Q4 | 0/12 | 0/12 | 0/12 | 0/12 | +0.0 pp |
| state-ppo | 2-layer motor | Q4 | 0/12 | 0/12 | 0/12 | 0/12 | +0.0 pp |
| state-ppo | 2-layer stroke | Q4 | 0/12 | 3/12 | 2/12 | 0/12 | +16.7 pp |
| state-bc | 12-layer motor | ID | 0/12 | 0/12 | 0/12 | 0/12 | +0.0 pp |
| state-bc | 2-layer motor | ID | 0/12 | 0/12 | 0/12 | 0/12 | +0.0 pp |
| state-bc | 2-layer stroke | ID | 0/12 | 2/12 | 5/12 | 0/12 | +41.7 pp |
| state-bc | 12-layer motor | Q4 | 0/12 | 0/12 | 0/12 | 0/12 | +0.0 pp |
| state-bc | 2-layer motor | Q4 | 0/12 | 0/12 | 0/12 | 0/12 | +0.0 pp |
| state-bc | 2-layer stroke | Q4 | 0/12 | 4/12 | 4/12 | 0/12 | +33.3 pp |
| camera-ppo | 2-layer paired numerical motor | ID | 0/12 | 0/12 | 0/12 | 0/12 | +0.0 pp |
| camera-ppo | 2-layer visual motor | ID | 0/12 | 0/12 | 0/12 | 0/12 | +0.0 pp |
| camera-ppo | 2-layer stroke | ID | 0/12 | 4/12 | 3/12 | 0/12 | +25.0 pp |
| camera-ppo | 2-layer paired numerical motor | Q4 | 0/12 | 0/12 | 0/12 | 0/12 | +0.0 pp |
| camera-ppo | 2-layer visual motor | Q4 | 0/12 | 0/12 | 0/12 | 0/12 | +0.0 pp |
| camera-ppo | 2-layer stroke | Q4 | 0/12 | 2/12 | 3/12 | 0/12 | +25.0 pp |
| camera-bc | 2-layer paired numerical motor | ID | 0/12 | 0/12 | 0/12 | 0/12 | +0.0 pp |
| camera-bc | 2-layer visual motor | ID | 0/12 | 0/12 | 0/12 | 0/12 | +0.0 pp |
| camera-bc | 2-layer stroke | ID | 0/12 | 3/12 | 3/12 | 0/12 | +25.0 pp |
| camera-bc | 2-layer paired numerical motor | Q4 | 0/12 | 0/12 | 0/12 | 0/12 | +0.0 pp |
| camera-bc | 2-layer visual motor | Q4 | 0/12 | 0/12 | 0/12 | 0/12 | +0.0 pp |
| camera-bc | 2-layer stroke | Q4 | 0/12 | 2/12 | 3/12 | 0/12 | +25.0 pp |

The state PPO and scripted-data BC sources have identical recorded float32 commands for all 150 ticks on 152 of 216 matched training trajectories. They share a planner and executor. This overlap limits conclusions about distinct demonstration styles.

The two camera sources had identical float32 training labels for all 150 actions on 55/216 shared starts. Both sources recorded full-precision command digests on 207 starts, and 55 of those digests matched. Each recorded rollout used the stock renderer specified in its dataset provenance when available.

### True-goal teacher ceilings on the student queries

| Teacher | Split | Reached | Finished |
|---|---|---:|---:|
| state-ppo | ID | 11/12 | 11/12 |
| state-ppo | Q4 | 11/12 | 11/12 |
| state-bc | ID | 12/12 | 12/12 |
| state-bc | Q4 | 11/12 | 11/12 |
| camera-ppo | ID | 11/12 | 10/12 |
| camera-ppo | Q4 | 12/12 | 12/12 |
| camera-bc | ID | 11/12 | 9/12 |
| camera-bc | Q4 | 11/12 | 11/12 |

### Inferring the goal by averaging the final demonstrated T positions

This baseline sends the average of the two observed endpoints to the frozen teacher. The empty condition uses the mean training goal. Counts are 15-second finishes.

| Teacher | Split | Empty | Two correct | Two wrong |
|---|---|---:|---:|---:|
| state-ppo | ID | 0/12 | 2/12 | 0/12 |
| state-ppo | Q4 | 0/12 | 4/12 | 0/12 |
| state-bc | ID | 0/12 | 3/12 | 0/12 |
| state-bc | Q4 | 0/12 | 4/12 | 0/12 |

### State stroke students on six development starts

The two-by-two check varies the goal and face selector independently, using the same six starts and the same frozen weights. Each cell counts 15-second finishes.

| Source | Median inferred goal error | Inferred goal, student selector | Inferred goal, teacher selector | True goal, student selector | True goal, teacher selector |
|---|---:|---:|---:|---:|---:|
| state-ppo | 5.5 mm | 3/6 | 3/6 | 6/6 | 6/6 |
| state-bc | 4.6 mm | 2/6 | 2/6 | 6/6 | 6/6 |

Motor students predict XY and lift from the prompt and robot observations. The stroke student predicts a goal and contact preferences from the prompt, then uses the shared geometric planner and stroke executor. Its location training labels come from the movable T's observed position in separate successful demonstrations. It runs without teacher weights or a visible query goal.

Each split has twelve distinct target locations and one fresh start per target. The paired report records reaches as well as finishes and gives gains and losses on individual starts. A source appears here once all four context conditions are complete. The scripted-data BC sources describe simulated demonstration data.

[Paired outcomes and individual-run file paths](paired-effects.json)

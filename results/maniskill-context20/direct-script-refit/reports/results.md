# Retraining the direct-script ManiSkill ICL student

The rows aggregate three frozen training seeds on 192 matched starts per region. Each trial lasts 300 control steps (15 seconds). A finish requires native overlap of at least 90% at the deadline.

| New test goals | Previous, 20 correct | Retrained, 20 correct | Paired gain in percentage points (95% interval) | Retrained, 20 wrong | Retrained, empty | Goal-visible script |
|---|---:|---:|---:|---:|---:|---:|
| Q1–Q3 | 121/576 (21.0%) | 187/576 (32.5%) | +11.5 (3.0, 20.1) | 1/576 | 0/576 | 181/192 |
| Q4 | 109/576 (18.9%) | 188/576 (32.6%) | +13.7 (5.0, 21.7) | 0/576 | 0/576 | 171/192 |

With 20 correct demonstrations, the previous student held 230/376 placements once it reached the overlap threshold (61.2%). The retrained student held 375/445 (84.3%).

### Finish rate by number of correct demonstrations

| New goals | No demos | One | Five | Ten | Twenty | Reaches with twenty |
|---|---:|---:|---:|---:|---:|---:|
| Q1–Q3 | 0.0% | 25.0% | 30.4% | 30.4% | 32.5% | 38.4% |
| Q4 | 0.0% | 23.8% | 28.1% | 34.5% | 32.6% | 38.9% |

### Frozen checkpoints

| Training seed | Selected stage | Fine-tuning update in stage | Validation finishes / 72 | Previous / retrained test finishes, Q1–Q3 | Previous / retrained test finishes, Q4 |
|---:|---|---:|---:|---:|---:|
| 11 | expanded | 13000 | 27 | 40 / 59 | 40 / 62 |
| 29 | expanded | 13000 | 26 | 52 / 62 | 46 / 64 |
| 47 | expanded | 18500 | 29 | 29 / 66 | 23 / 62 |

The training set expanded from 1,440 to 2,880 clean scripted trajectories. The motor transformer was fine-tuned with supervised contact-region labels derived from future stick and T motion. A learned withdrawal head uses terminal motion in successful demonstrations. The frozen student sees its inferred goal and causal numerical observations and issues seven native joint deltas. The previous and new models use identical frozen demonstration encoders.

The selection rule uses closed-loop Q1–Q3 validation finishes, then reaches, mean peak overlap and final distance. Newly sampled targets and reset seeds are disjoint from training and earlier evaluations. Intervals resample training seeds and entire goals while retaining paired starts. The data expansion and motor-training changes were evaluated together.

[Detailed scores](by-demo-count.csv) · [Paired effects](paired-effects.csv) · [Context curve](context-curve.png) · [Frozen checkpoint selection](../selection.json) · [Registered test](../protocol.json)

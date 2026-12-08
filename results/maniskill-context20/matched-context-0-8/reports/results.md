# ManiSkill ICL at 0, 1, 2, 4 and 8 demonstrations

Both frozen students faced the same 48 held-out goals and 384 physical starts, using their own teachers’ demonstrations. Each percentage covers 192 starts per region across three training seeds. Success requires at least 90% native T overlap at the 15-second deadline.

| Demonstration source | Goal region | 0 | 1 | 2 | 4 | 8 |
|---|---|---:|---:|---:|---:|---:|
| Jimmy state PPO | Q1–Q3 | 0.2% | 68.2% | 73.3% | 79.9% | 79.3% |
| Jimmy state PPO | Q4 | 0.0% | 4.9% | 6.6% | 5.6% | 6.6% |
| OCBench-style direct script | Q1–Q3 | 0.0% | 23.4% | 24.7% | 32.3% | 31.6% |
| OCBench-style direct script | Q4 | 0.0% | 23.6% | 25.9% | 27.3% | 28.1% |

## Jimmy student on its original test goals

This repeat uses the original 12 goals per region with 16 query starts per goal. The matched comparison above uses 24 goals per region with eight query starts per goal.

| Goal region | 0 | 1 | 2 | 4 | 8 |
|---|---:|---:|---:|---:|---:|
| Q1–Q3 | 0.0% | 66.7% | 75.9% | 79.2% | 80.4% |
| Q4 | 0.0% | 10.1% | 12.3% | 11.8% | 12.3% |

Each nonempty context size also has a same-quadrant wrong-goal control. The CSV includes success at any step, final success, distance to the target and distance gained per additional demonstration. The paired intervals resample whole goals and training seeds. Jimmy’s Clifford ICL student trained on 1,440 numerical PPO trajectories. The direct-script student trained on 2,880 scripted trajectories with a demonstration encoder and a separate motor transformer.

[Detailed outcomes](by-demo-count.csv) · [Context curve](context-curve.png) · [Paired intervals](paired-effects.csv) · [Teacher success](teachers.csv) · [Earlier results on repeated starts](historical-repeats.csv) · [Frozen protocol](../protocol.json)

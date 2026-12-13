# In-context control on ManiSkill Push-T

Can a frozen transformer infer a hidden goal from one teacher demonstration? We progressively reveal a **single 15-second trajectory** to a GPT-2 student, then give it 15 seconds to push the T from an independent start. The primary outcome is at least 90% overlap at the deadline.

[Results and figures](results/standardized/README.md) · [Reproduction guide](docs/reproduction.md) · [Protocol](docs/protocol.md) · [Experiment code](experiments/maniskill_15s/standardized/) · [Earlier studies](results/README.md)

## Standardized evaluation

**Interim release.** All three sources have completed the standardized evaluation for training seed 11. The state PPO student also has results for seeds 29 and 47. The cross-source table uses **only seed 11** so that every row has the same 240 physical starts per region. The nine-model analysis requires all three seeds for every source.

| Demonstration source | Q1–Q3 final success | Held-out Q4 final success | Q1–Q3 final XY gap | Q4 final XY gap |
|---|---:|---:|---:|---:|
| State PPO · Run B checkpoint 631 | 111/240 (46.25%) | 84/240 (35.00%) | 1.73 cm | 2.58 cm |
| Single-camera PPO | 7/240 (2.92%) | 0/240 (0%) | 5.60 cm | 18.49 cm |
| Direct OC-Bench-style script | 0/240 (0%) | 0/240 (0%) | 14.83 cm | 16.87 cm |

![Final success at each fraction of one demonstration for all three students. Each panel has its own percentage scale.](results/standardized/matched_11.png)

Each increment reveals another 0.75 seconds. **20/20 is one complete demonstration** with the original 12 observation–action pairs, including behavior after alignment. Each panel uses a separate vertical scale to show small rates. The shaded intervals above describe variation across targets for seed 11.

Across **three training seeds**, the [state PPO student](results/standardized/state_three_seeds.png) finished 328/720 trials on Q1–Q3 (45.56%) and 277/720 trials on Q4 (38.47%) with the complete demonstration. On the matched Q1–Q3 trials, stopping the demonstration at first alignment reduced final success to 2/720 (0.28%) with a growing prefix.

[All curves (PDF)](results/standardized/standardized.pdf) · [All 21 points and gains (CSV)](results/standardized/metrics.csv) · [Paired contrasts (CSV)](results/standardized/full_minus_approach.csv)

## Rebuild the results on CPU

From the repository root with Python 3.11, the following commands reproduce the estimates, confidence intervals and plots from the included target totals. No GPU, simulator or private checkpoint is needed for this analysis.

```bash
python3.11 -m venv .venv-analysis
source .venv-analysis/bin/activate
python -m pip install -r experiments/maniskill_15s/standardized/requirements-analysis.txt
python -m unittest discover -s tests -v
python experiments/maniskill_15s/standardized/analysis.py --plots
```

Outputs go to `runs/standardized/analysis/`. For training and closed-loop simulation, see the [GPU instructions](docs/reproduction.md). The state teacher requires authorized access to checkpoint 631.

## Experiment map

| Question | Where to start |
|---|---|
| How do full-episode-trained students respond to one demonstration, its approach or independent clips? | [Primary benchmark](results/standardized/README.md) |
| What happens when all nine students train on one-second nudges? | [Completed three-seed Run B comparison](results/maniskill-run-b/README.md) |
| How did the original five-second teacher, historical cohorts and MuJoCo pilots differ? | [Archive index](results/README.md) |

The training protocols differ in context sampling and checkpoint selection. Their results alone cannot identify the causal effect of demonstration duration.

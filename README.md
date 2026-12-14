# In-context control on ManiSkill Push-T

Can a frozen transformer infer a hidden goal from one teacher demonstration? We progressively reveal a **single 15-second trajectory** to a GPT-2 student, then give it 15 seconds to push the T from an independent start. The primary outcome is at least 90% overlap at the deadline.

[Results and figures](results/standardized/README.md) · [Reproduction guide](docs/reproduction.md) · [Protocol](docs/protocol.md) · [Experiment code](experiments/maniskill_15s/standardized/) · [Earlier studies](results/README.md)

## Standardized evaluation

The **complete nine-model evaluation** covers all three demonstration sources and training seeds 11, 29 and 47. The table shows performance at 20/20 on all assigned targets. For each source and region, each of three students trained with different seeds faces the same 240 starts (12 targets × 20 queries).

| Demonstration source | Q1–Q3 final success | Held-out Q4 final success | Q1–Q3 final XY gap | Q4 final XY gap |
|---|---:|---:|---:|---:|
| State PPO · Run B checkpoint 631 | 328/720 (45.56%) | 277/720 (38.47%) | 1.84 cm | 2.48 cm |
| Single-camera PPO | 18/720 (2.50%) | 0/720 (0%) | 6.47 cm | 15.67 cm |
| Direct OC-Bench-style script | 0/720 (0%) | 0/720 (0%) | 14.86 cm | 15.67 cm |

![Final success at each fraction of one demonstration across three seeds. Each panel has its own percentage scale.](results/standardized/three_seeds.png)

Each increment reveals another 0.75 seconds. **20/20 is one complete demonstration** with the original 12 observation–action pairs, including behavior after alignment. Each panel uses a separate vertical scale to show small rates. Shading shows pointwise 95% bootstrap intervals across targets and training seeds.

On the same Q1–Q3 trials, the state PPO students finished successfully 328 times with the full episode, twice with a growing prefix ending at first alignment and 14 times with 12 pairs resampled through alignment. The [matched comparison](results/standardized/README.md) covers all three sources and both regions.

[All curves (PDF)](results/standardized/standardized.pdf) · [All 21 points and gains (CSV)](results/standardized/metrics.csv) · [Paired contrasts (CSV)](results/standardized/full_minus_approach.csv)

[Trial-level results, validation curves and per-seed scores](results/standardized/supplement/README.md)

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

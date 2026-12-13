# Results index

The [standardized evaluation](standardized/README.md) is the primary study. Its students train on 15-second demonstrations. A training context and a test prompt can follow different sampling rules.

| Study | Training or evaluation design | Results |
|---|---|---|
| Standardized full-episode training | State PPO checkpoint 631, single-camera PPO and direct script. Primary test reveals one full episode in 20 increments. | [Current release](standardized/README.md) |
| Run B nudge training | Same three demonstration sources, three seeds each. Training uses independent one-second clips. | [Complete results](maniskill-run-b/README.md) |
| Original standardized nudges | Earlier five-second state teacher and the archived camera and script controls | [Report](maniskill-fair-curve20/report/README.md) |
| Original continuous approaches | First-alignment sweep and historical student controls | [Interim release](maniskill-continuous-approach/README.md) |
| Historical full demonstrations | Different teacher and evaluation cohorts, including correct and wrong goals | [Context study](maniskill-context20/README.md) · [Matched study](maniskill-context20/matched-context-0-8/reports/results.md) |
| MuJoCo pilots | Separate environment, controllers and action spaces | [Direct control](mujoco-pusht/direct15/README.md) · [Experiment guide](../experiments/mujoco_push_t/README.md) |

The [snapshot](../snapshots/pusht-20261213/README.md) documents the earlier release. The [legacy guide](../docs/legacy.md) preserves the original command references. Report the teacher, training context, test cohort, evaluation scheme and seed set alongside any score.

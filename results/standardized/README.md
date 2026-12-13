# Standardized full-episode results

[Figures (PDF)](standardized.pdf) · [Measurements](metrics.csv) · [Full episode minus approach](full_minus_approach.csv) · [Target totals](targets.csv.gz) · [Model hashes](manifest.json)

## What is included

The primary comparison holds the training seed fixed across the three sources. The separate state-only analysis averages seeds 11, 29 and 47. These panels share the same state seed 11 observations. Do not pool them.

| Panel in the CSV | Training seeds | All targets per region | Aligned Q1–Q3 / Q4 | PDF pages |
|---|---|---:|---:|---:|
| `matched_11` | 11 for each source | 240 trials | 240 / 220 | 1–15 |
| `state_three_seeds` | 11, 29, 47 for state PPO | 720 trials | 720 / 660 | 16–27 |

The current release is interim. Camera and script seeds 29 and 47 are excluded. The three-seed state panel covers continuous demonstrations. The matched seed 11 panel also covers the independent nudge sweep.

## How much of a demonstration is useful?

The state PPO student trained on full episodes retained substantially more final success with the full 15-second prompt than with either prompt ending at first alignment. The table uses the **same eligible targets across every column**. Entries give successes at the deadline across the three state seeds.

| Region | Full episode | Growing prefix | Fixed 12 pairs |
|---|---:|---:|---:|
| Q1–Q3 | 328/720 (45.56%) | 2/720 (0.28%) | 14/720 (1.94%) |
| Q4 | 250/660 (37.88%) | 0/660 | 0/660 |

![Three-seed final success curves for the state PPO student on all assignments](state_three_seeds.png)

This figure includes **all** assignments. One Q4 target lacked an observable first alignment, so the matched table omits that target and the figure retains it. The two clocks also differ in sample placement and sometimes prompt length. These observations do not isolate holding behavior as the cause.

## Reading the files

- Filter `metrics.csv` to `sample=all` and `scheme=clock` for the primary result. Region `id` means Q1–Q3. The field `k` runs from 0 to 20. Repeated condition names share the exact same trials.
- Select `sample=aligned` for the paired comparison of `clock`, `prefix` and `fixed`. Independent one-second clips have `scheme=nudges`. Reach and finish are percentages. XY distance is in centimeters.
- Gains compare each point to its own zero-context baseline. In `full_minus_approach.csv` the reference is the indicated approach variant at the same fraction. Positive values favor the full episode. Rate differences use percentage points. Distance reductions use centimeters. Suffixes `_lo` and `_hi` mark pointwise 95% intervals.
- Each row in `targets.csv.gz` represents 20 queries for a unique student, seed, region, condition and target index. It stores counts of reaches and finishes and the sum of final XY distances in centimeters. The alignment flag describes the teacher. Exclude ineligible placeholders using the common mask before analyzing either approach. These totals preserve the target clusters used by the bootstrap.
- `manifest.json` records the release stage, SHA-256 of the compressed table, checkpoint hashes and row count. No private trajectories, teacher weights or robot images are required to rebuild the figures.

[Statistical protocol](../../docs/protocol.md) · [Reproduction instructions](../../docs/reproduction.md) · [Nudge-trained comparison](../maniskill-run-b/README.md)

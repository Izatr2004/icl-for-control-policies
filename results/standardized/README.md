# Standardized full-episode results

[Figures (PDF)](standardized.pdf) · [Measurements](metrics.csv) · [Full episode minus approach](full_minus_approach.csv) · [Target totals](targets.csv.gz) · [Model hashes](manifest.json)

[Trial records, per-seed scores, training histories and supplemental controls](supplement/README.md)

## What is included

All 15 pages of the report use the same nine checkpoints. The `three_seeds` panel combines seeds 11, 29 and 47 for each source. Each student sees 20 query starts per target. The primary full-episode evaluation and independent nudges cover 12 targets per region, giving 720 trials per source in each region. The paired analysis retains the 12 Q1–Q3 and 11 Q4 targets where every teacher reached a visible alignment.

## How much of a demonstration is useful?

The table gives successes at the 15-second deadline with 20/20 of each prompt. All columns use the **same eligible targets, starts and checkpoints** within each row.

| Source | Region | Full episode | Growing prefix | Fixed 12 pairs |
|---|---|---:|---:|---:|
| State PPO | Q1–Q3 | 328/720 (45.56%) | 2/720 (0.28%) | 14/720 (1.94%) |
| State PPO | Q4 | 250/660 (37.88%) | 0/660 | 0/660 |
| Single-camera PPO | Q1–Q3 | 18/720 (2.50%) | 0/720 | 2/720 (0.28%) |
| Single-camera PPO | Q4 | 0/660 | 0/660 | 0/660 |
| Direct script | Q1–Q3 | 0/720 | 0/720 | 0/720 |
| Direct script | Q4 | 0/660 | 1/660 (0.15%) | 0/660 |

![Three-seed final success curves for all three sources on all assignments](three_seeds.png)

This figure includes **all** assignments. For example, state PPO finished successfully on 277/720 Q4 trials overall and 250/660 on the matched subset. The two clocks also differ in sample placement and sometimes prompt length. These observations do not isolate holding behavior as the cause.

Earlier views of these same runs include [seed 11 across sources](matched_11.png) and [state PPO across seeds](state_three_seeds.png). They overlap the complete study and should not be counted as additional trials.

## Reading the files

- Filter `metrics.csv` to `sample=all` and `scheme=clock` for the primary result. Region `id` means Q1–Q3. The field `k` runs from 0 to 20. Repeated condition names share the exact same trials.
- Select `sample=aligned` for the paired comparison of `clock`, `prefix` and `fixed`. Independent one-second clips have `scheme=nudges`. Reach and finish are percentages. XY distance is in centimeters.
- Gains compare each point to its own zero-context baseline. In `full_minus_approach.csv` the reference is the indicated approach variant at the same fraction. Positive values favor the full episode. Rate differences use percentage points. Distance reductions use centimeters. Suffixes `_lo` and `_hi` mark pointwise 95% intervals.
- Each row in `targets.csv.gz` represents 20 queries for a unique student, seed, region, condition and target index. It stores counts of reaches and finishes and the sum of final XY distances in centimeters. The alignment flag describes the teacher. Exclude ineligible placeholders using the common mask before analyzing either approach. These totals preserve the target clusters used by the bootstrap.
- `manifest.json` records the release stage, SHA-256 of the compressed table, checkpoint hashes and row count. No private trajectories, teacher weights or robot images are required to rebuild the figures.

[Statistical protocol](../../docs/protocol.md) · [Reproduction instructions](../../docs/reproduction.md) · [Nudge-trained comparison](../maniskill-run-b/README.md)

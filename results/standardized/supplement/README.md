# Trial data and supplemental analyses

[Primary results](../README.md) · [Full report](push_t_continuous_and_nudges.pdf) · [Enlarged success plots](success_detail.pdf) · [Historical comparison](historical_cohort.pdf)

This archive records outcomes for the same nine full-episode-trained students as the primary benchmark. To reproduce the main study, select `cohort=local`. Other cohorts use a different design and should be analyzed separately.

| Cohort | Trial records | Design per region and training seed | Files by teacher |
|---|---:|---|---|
| `local` | 349,920 | 12 targets × 20 starts. One fixed demonstration per target, plus the independent nudge sweep and controls. | [State](local-jimmy-15s-b.csv.gz) · [Camera](local-camera.csv.gz) · [Script](local-script.csv.gz) |
| `single` | 210,816 | 24 targets × 8 starts. One demonstration selected per query from the historical support set. | [State](single-jimmy-15s-b.csv.gz) · [Camera](single-camera.csv.gz) · [Script](single-script.csv.gz) |
| `counts` | 141,696 | 24 targets × 8 starts. Between 0 and 20 complete demonstrations of the correct or a different goal. | [State](counts-jimmy-15s-b.csv.gz) · [Camera](counts-camera.csv.gz) · [Script](counts-script.csv.gz) |

## Working with the records

Each compressed CSV contains one row per evaluated condition and query. Pair rows within a cohort using region, goal index and query seed. The trial records include extra controls and repeated physical starts, so their total is not a sample size for a success rate. Target coordinates are provided for analysis only. The student did not receive them.

- For 20/20 of a single 15-second demonstration use `local` and `condition=original`. The [clock mapping](clock_mapping.csv) maps each of the 21 plotted points to a recorded condition. Each distinct prompt appears once per query.
- For first alignment use `common_eligible=1` throughout the comparison, including `zero` and `original`. Use `prefix-20` or `fixed-20` at the endpoint. The separate `complete` replay checks the growing approach prompt. Ineligible rows for the approach are placeholders.
- `matched-01` through `matched-20` are independent one-second nudges. In `counts`, `none-00` is the shared baseline for correct and wrong goals. Empty support or eligibility fields indicate a design without a single shared support episode or alignment filter.
- `first`, `hit`, `last` and their repeated variants are masked-action controls. `original_zero_actions` masks actions at the original 12 sample positions.
- `reached` and `finished` are binary. Positions are in meters. Initial and final distances are in centimeters. The [protocol](../../../docs/protocol.md) describes the estimators and intervals.

## Training and evaluation records

[Validation curves](validation.csv) give action MSE at every 1,000 updates. The selected checkpoint minimizes validation MSE per run. [Model configurations](models.json) include hashes of the weights and training input manifests. [Inference checks](inference_parity.csv) record the action discrepancies. [Trial hashes](trial_manifest.csv) refer to the original simulator outputs, which are stored separately from the public CSVs.

[Individual seeds](per_seed.csv) · [Pooled estimates](metrics.csv) · [Gains over zero](gains_vs_zero.csv) · [Paired contrasts](clock_vs_approach.csv)

From the repository root, run the following command with the [CPU analysis environment](../../../docs/reproduction.md) to compare the recorded trials with all per-seed scores and gains, the primary target totals, model identities and validation selections.

```bash
python experiments/maniskill_15s/standardized/audit_trials.py
```

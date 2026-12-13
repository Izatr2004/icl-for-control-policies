# Run B reference · Students trained on one-second nudges

For the primary study with full-episode training, see [standardized results](../standardized/README.md). This reference covers all nine nudge-trained students.

[Primary figure](full_episode.pdf) · [All figures](push_t_continuous_and_nudges.pdf) · [Endpoint tables](SUMMARY.md) · [All measurements](metrics.csv) · [Gains over zero](gains_vs_zero.csv)

**At the full prompt, 24 of 4,320 attempts reached 90% overlap at least once. None met that threshold at the deadline.** The state student moved the T closer on average in both regions. The remaining gap shows why a shorter center distance does not imply a successful finish.

![Full-episode context curves across all assigned demonstrations](full_episode.png)

## Main results at 20/20

The table uses all assigned demonstrations. Each row covers 12 targets × 20 independent physical starts × 3 frozen training seeds. Positive distance reductions indicate a smaller final XY gap than with zero context. Brackets give pointwise paired 95% bootstrap intervals.

| Region | Student | Reached | Finished | Final gap (cm) | Reduction vs zero (cm) |
|---|---|---:|---:|---:|---:|
| Q1–Q3 | State PPO · Run B | 13/720 | 0/720 | 10.75 | 4.67 [2.27, 6.91] |
| Q1–Q3 | Camera PPO | 5/720 | 0/720 | 15.39 | 0.92 [−3.28, 5.02] |
| Q1–Q3 | Direct script | 1/720 | 0/720 | 19.64 | 1.39 [0.11, 2.78] |
| Q4 | State PPO · Run B | 4/720 | 0/720 | 12.02 | 7.35 [5.39, 9.67] |
| Q4 | Camera PPO | 1/720 | 0/720 | 20.89 | −1.60 [−4.70, 1.40] |
| Q4 | Direct script | 0/720 | 0/720 | 20.49 | 3.08 [1.06, 4.74] |

## How the prompt grows

Each step k from 0 to 20 reveals another 0.75 seconds. The model sees only original pairs sampled at ticks strictly below 15k. Tick 299 enters at 20/20. The complete prompt includes behavior after the teacher first reaches the target, including any holding or subsequent motion. **20/20 means one full demonstration.** See the [tick mapping](clock_mapping.csv) for all 21 points.

The 21 time points yield 13 unique prompts. The sweep reuses the verified zero and complete one-demo controls. It simulates each of the 11 intermediate prompts once per source, seed and region. This adds 198 conditions and 47,520 rollouts. Repeated prompts reuse their measured outcomes.

## Training and comparison design

Each student trained for 24,000 updates on one-second nudges from one source. The state teacher was Jimmy’s 15-second Run B PPO checkpoint 631. The other sources were the frozen single-camera PPO and a direct OC-Bench-style script. Each source has separate GPT-2 models for seeds 11, 29 and 47. Students receive no explicit target coordinates or rendered goal marker. All trials use fixed weights for 300 steps at 20 Hz. Reach counts any step at 90% overlap or higher. Finish checks the last step. Q4 was held out from student training.

The [earlier student](../../snapshots/pusht-20261213/README.md) trained on complete demonstrations and used different test targets and starts. These results cannot isolate the effect of changing the training context. They describe how nudge-trained students respond to a full episode at evaluation time.

## Secondary comparisons

* The growing first-alignment prompt samples the reset and each successive fraction through the first visible aligned state. The fixed version resamples the same visible interval into 12 pairs. Both have empty context at zero.
* For [direct paired differences](clock_vs_approach.csv), the three teachers share the support reset and each source uses its own trajectory for both schemes. All students share the target, physical query and eligibility mask. One Run B demonstration at Q4 target index 4 lacked a visible first hit. This leaves 12 Q1–Q3 and 11 Q4 targets for every matched curve, including zero. The full-episode main analysis retains this target.
* The nudge sweep counts 0–20 independent one-second clips in far-to-near order. Its horizontal axis counts clips. Each continuous curve instead measures a fraction of one trajectory.
* In [metrics.csv](metrics.csv), filter for `scheme=clock` and `sample=all` to recover the main curve. Use `sample=aligned` for matched continuous comparisons. These cohorts overlap. Region `id` denotes Q1–Q3. The [per-seed table](per_seed.csv) includes gains for each model.

Intervals use 3,000 paired draws of model seeds and targets with replacement. Q1–Q3 draws preserve quadrant counts. Each target retains its physical starts. Pointwise intervals can understate uncertainty for rare outcomes, particularly with no observed finishes. The study used three seeds and one selected support per target.

## Verification and reproduction

All 18 independent approach endpoint checks matched on prompt hashes. GPU replays differed on 1 finish and 34 reach labels across 4,260 source-specific eligible attempts. The [FP32 action comparisons](inference_parity.csv) covered 224,640 restored first actions, with maximum absolute error 1.08 × 10⁻⁶ or less against a tolerance of 10⁻⁴. All 378 checks that replaced future inputs preserved the visible prompt hashes.

[Protocol](protocol.json) · [Run B instructions](../../snapshots/pusht-20261213/RUN_B.md) · [Evaluator](../../experiments/maniskill_15s/context_curve/clock_eval.py) · [Report generator](../../experiments/maniskill_15s/context_curve/clock_report.py)

The public files contain aggregate results and validation metrics. Reproducing the state branch requires the private teacher checkpoint. The original handoff commit in the protocol identifies the base implementation used for the experiment.

### Running the full-episode evaluation

After completing the baseline Run B pipeline, use the same environment with one or two assigned GPUs. Set `CUDA_VISIBLE_DEVICES` to their numeric IDs. The camera tests use Vulkan and the final PDF check uses Poppler.

```bash
bash run_clock.sh run
```

The launcher verifies the frozen models and the zero and complete controls before simulating missing intermediate prompts. Repeating the command resumes the sweep. Use `bash run_clock.sh checks` to check the prompt boundaries or `bash run_clock.sh report` to rebuild the report from completed trials on CPU. The launcher writes the combined report and figures to `runs/run-b-clock/PushT_RunB_all_evaluations.zip`.

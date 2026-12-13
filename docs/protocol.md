# Experimental protocol

## Task and students

Each rollout starts from a fixed robot and T pose and lasts 300 physics-control steps at 20 Hz. The model predicts seven joint deltas. The teacher sees the target. Students receive neither the target coordinates nor a visible target marker. The numerical students use 28 state fields. The single-camera student combines 21 robot fields with a 64 × 64 RGB image encoded by NatureCNN. The comparison changes both the demonstration source and, for the camera arm, the input representation.

The sources are Run B simulator-state PPO checkpoint 631, the single-camera PPO, and a direct OC-Bench-style scripted controller. Each source supplies 24 full episodes at each of 60 Q1–Q3 training goals. Nine other goals select the checkpoint with minimum validation action error. The [training implementation](../experiments/maniskill_15s/context_curve/model_training.py) samples 0–20 supports, 16 prompts per update and 16 independent query labels per prompt. Support and query episodes are disjoint. GPT-2 has 12 layers, width 256 and eight heads. Training uses 24,000 AdamW updates. Evaluation freezes the selected model.

## Test design

Q1–Q3 contain 12 new targets and Q4 contains 12 held-out targets. Each target has 20 independent physical query starts. The three sources share the target, support reset and query resets. Teachers follow their own trajectories. The support selection is inherited from the archived comparison. It is one assignment per target, so the reported uncertainty does not cover arbitrary new support choices.

| Scheme | What is visible at increment k > 0 | Endpoint |
|---|---|---|
| Full episode, primary | Original pairs with pre-action tick strictly below 15k | One complete 15-second demonstration |
| Growing approach | Reset pair plus pairs at successive fractions of the time to first alignment | 21 pairs up to the first visible aligned state |
| Fixed approach | 12 evenly resampled pairs from reset through the same cutoff | 12 pairs ending at first alignment |
| Independent nudges | First k one-second clips from a far-to-near waypoint curve | 20 separate clips |

All schemes start with empty context. The 12 full-episode ticks are 0, 27, 54, 82, 109, 136, 163, 190, 217, 245, 272 and 299. The 21 points therefore have 13 distinct prompts. For example, 2/20 and 3/20 both contain ticks 0 and 27. See the [mapping](../results/maniskill-run-b/clock_mapping.csv). The full episode retains behavior after alignment.

Overlap is recorded after each action. An alignment on zero-based action i first becomes visible at state i+1. For hit time h, the approach cutoff is floor(hk/20). The fixed variant rounds 12 evenly spaced indices in the visible interval. A hit after the final action lacks a recorded observation–action pair. Only targets with a visible hit for every teacher enter direct comparisons, including both baselines. In this release the mask keeps 12 Q1–Q3 and 11 Q4 targets. The primary analysis includes all 24 targets.

## Metrics and uncertainty

Reach counts at least one step with overlap ≥90%. Finish applies the same threshold at step 300. Final XY distance measures the gap between centers and does not encode orientation. Each model seed has equal weight. Gains subtract the baseline rate from the contextual rate. For distance, subtract contextual distance from baseline distance.

Intervals are percentiles 2.5 and 97.5 of 3,000 paired bootstrap draws. Resample targets with replacement within each training quadrant, or within Q4. Resample training seeds with replacement when multiple seeds are available. Keep all 20 starts together. The same draws apply to each condition in a contrast. With one training seed the intervals describe target variation only. These are pointwise intervals, and rare events can yield degenerate intervals. A zero observed count does not establish a zero probability.

[Analysis](../experiments/maniskill_15s/standardized/analysis.py) · [Prompt construction](../experiments/maniskill_15s/context_curve/approach_eval.py) · [Results](../results/standardized/README.md)

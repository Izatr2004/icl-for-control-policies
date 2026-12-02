# Faster MuJoCo Push-T scripted controller (Jimmy, 2026-12-02)

`scripted_fast.py` is Izat's `experiments/mujoco_push_t/scripted.py` (branch `izat/mujoco-push-t`) with three switches
added as class attributes; the defaults reproduce Izat's controller exactly. Best setting so far ("LowStall"):

```python
from scripted_fast import FeedbackPushT
class Fast(FeedbackPushT):   # best on the tuning seeds
    LOW_ROUTE, STALL_STEPS, COAST_GATE, NEAR = True, 9, 2.0, .05
```

- `LOW_ROUTE`: travel at push height instead of lifting over the T when the straight path clears it by 1.2 cm.
- `STALL_STEPS = 9`: replan after 9 steps without progress (Izat: 12).
- `COAST_GATE = 2.0`: never back off early on a predicted coast into the goal (Izat: back off when overlap > 0.65
  and the T is predicted to coast past 92.5%).
- `NEAR = .05`: aim straight at the final goal once within 5 cm (Izat: 2.4 cm).

Success-once / at-end:

| Episodes | Izat's controller | Fast |
|---|---|---|
| 5 s, tuning seeds 300001–600001 (400) | 80% / 77% | 89.5% / 85% |
| 5 s, Izat's reserved seeds 116401, 198701 (200, not used for tuning) | 76.5% / 69.5% | 82.5% / 75% |
| 15 s, tuning seeds (400) | 96% / 95% | 97% / 96% |
| 15 s, reserved seeds (200) | 95.5% / 95.5% (his README) | 94% / 93% |

Reading: on the held-out seeds the 5 s gain is about +6 points at end, and it comes from the first two switches
(LOW_ROUTE + STALL_STEPS alone: 81.5% / 75.5%). The coast and NEAR changes helped only on the tuning seeds, so they
are probably noise. At 15 s the controllers are equal within noise.

Tried and not kept: faster approach, harder pushes, starting pushes before the arm arrives (worse), stall 7, NEAR 1.5 cm (worse).

`feval.py MODULE:CLASS HORIZON SEED...` evaluates 25 episodes per quadrant per seed with the same seeds as `collect.py`
(needs Izat's `experiments/mujoco_push_t` on the path).

## Recommended setting: the two switches that generalize

```python
class LowStall(FeedbackPushT):
    LOW_ROUTE, STALL_STEPS = True, 9
```

Izat's reserved seeds 116401, 198701 (200 episodes, never used for tuning), success-once / at-end:

| | Izat's controller | LowStall | Fast (all four switches) | Fast for 5 s, then Izat's |
|---|---|---|---|---|
| 5 s | 76.5% / 69.5% | 81.5% / **75.5%** | 82.5% / 75% | same as Fast |
| 15 s | 95.5% / **95.5%** | 95% / 94.5% | 94% / 93% | 94% / 93% |

At 15 s, LowStall vs Izat's on the same episodes: Izat's controller alone succeeds on 3, LowStall alone on 1, so the
two are equal within noise. LowStall keeps the 5 s gain without giving up 15 s. The coast and NEAR switches help only
on the tuning seeds and cost a little at 15 s, so they are off in the recommended setting.

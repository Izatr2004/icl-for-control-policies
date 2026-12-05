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

## Round 2 (no further gain)

On the 400 tuning episodes at 5 s, LowStall = 325 successes at end. None of these beat it:
- planner time costs (`PlanarPushModel.W_APP`, `W_LEN`): approach cost ×2 → 305, ×0.5 → 317; stroke-length cost ×0.6 → 304, ×1.6 → 327
- skipping lift/travel/lower when the next contact is already under the stick (`SKIP_NEAR` 1.5 / 2.5 cm) → 325 / 321

Near misses (never reach 90%, peak 85–90%) average 11 plans and spend ~150 of 250 steps lifting, travelling and
lowering. Further 5 s gains need fewer, better plans (e.g. simulator lookahead), not parameter tuning.

## Izat's ManiSkill scripted controller for comparison

`experiments/scripted_push_t.py --motion hermite` in `PushTVarGoal-v1`, CPU physics, seeds 700001+:
5 s 0/12 success; 15 s 3/20 (15%). The MuJoCo feedback controller above is far stronger, so porting it to ManiSkill
is the way to get a non-RL teacher there.

## Round 3: 15 s (recommended: `Robust` at the bottom of `scripted_fast.py`)

Diagnosis of the 19 failures of LowStall on the 400 tuning episodes at 15 s:
- 11 reached (or nearly reached) the goal and then lost it: repositioning near the goal clips the 4 cm tall T
  (the stick comes down ~4 mm from a face, and sags to ~4.1 cm during travel), knocking overlap from ~0.9 to ~0.5.
- 4 livelocked near the goal, rotated 20–25°: the same unreachable contact (edge of the arm's workspace) was chosen
  ~30 times, because only stalled pushes were penalized.
- 4 never got going (T pushed out of reach).

Success at end, 15 s:

| Episodes | Izat's | LowStall | Robust |
|---|---|---|---|
| Tuning seeds 300001–600001 (400) | 380 | 381 | **392** |
| Fresh seeds 700001, 800001 (200, not used for tuning) | – | 193 | **196** |
| Izat's reserved seeds 116401, 198701 (200) | 191 | 189 | 191 (paired: 3 wins each way) |
| All 800 | – | 763 (95.4%) | **779 (97.4%)** |

Robust at 5 s on the reserved seeds: 78.5% / 73% (LowStall 81.5% / 75.5%), so use LowStall for 5 s and Robust for 15 s.

Tried and not kept at 15 s: stand-off 22 mm before lowering (351/400; the push phase stalls while closing the gap),
higher travel everywhere (374), finishing the sideways move before lowering everywhere (360), both (353). Applying the
careful motions only after the first success avoids those costs.

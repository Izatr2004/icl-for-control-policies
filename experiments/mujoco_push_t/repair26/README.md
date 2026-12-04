# MuJoCo contact-selection PPO

The state teacher observes block XY and yaw, robot tip XYZ and goal XY.
The camera teacher estimates block pose from overhead RGB, robot
proprioception and its previous commands. Both teachers receive goal XY.
When a push finishes or stalls, a quasi-static model proposes a contact and
subgoal for each of eight faces of the T. Each PPO actor learns a shared
linear score over eight features per face, including predicted cost and rank.
A fixed feedback controller lifts, moves to the selected contact, pushes, and
withdraws. It issues absolute XY and lift commands at 10 Hz. A finish requires
at least 90% block-to-goal overlap after 150 commands (15 seconds).

The categorical actor starts with equal logits and learns from simulator
rewards. The planner and motion controller supply substantial task knowledge.
Report the policy as hierarchical, model-assisted PPO. The paired benchmarks
include the fixed script and uniform face selection.

## Held-out performance

All four policies below saw the same 40 randomized starts, ten per goal
quadrant. The camera used the original 96×96 renderer. A reach counts any
instant with at least 90% overlap. A finish counts overlap at the deadline.

| Policy | Reached | Finished |
| --- | ---: | ---: |
| Original direct-action state PPO, validation-selected checkpoint | 0/40 | 0/40 |
| Fixed script with simulator state | 36/40 | 35/40 |
| Contact-selection state PPO | 36/40 | 36/40 |
| Independently trained contact-selection camera PPO and pose observer | 33/40 | 32/40 |

The state and camera teachers both finished 30 starts. State alone finished
six and camera alone finished two. Three of the eight camera misses ended
between 89.75% and 89.96% overlap. The camera teacher uses its own trained
weights and an image-corrected physics model at inference. In a separate
state audit, the learned selector chose the planner's top-ranked face in 123
of 136 decisions. For the direct-action PPO-versus-BC comparison, match the
action interface and observation processing for both learners.
[40-start comparison](../../../results/mujoco-pusht/shared-xy-15s/repair26/camera-final/paired.json) ·
[100-start state comparison](../../../results/mujoco-pusht/shared-xy-15s/repair26/state-metric/paired.json) ·
[Planner agreement](../../../results/mujoco-pusht/shared-xy-15s/repair26/state-metric/cost-rank-agreement.json).

The branch stores published checkpoints and evaluation records under
`results/`. Training writes to `runs/`. Paths beginning with `runs/` inside
the JSON records identify the original files. Published copies have the same
suffix under `results/`. The additional observer refinement under
`camera-observer-ppo/` completed 32 training episodes and was awaiting
validation at publication. The camera score above belongs to `camera-final/`.

## Train or replay the state teacher

To run the eight-feature state experiment from the ICL checkout with one CPU worker:

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MUJOCO_GL=glfw CUDA_VISIBLE_DEVICES=''
export PYTHONPATH=experiments/mujoco_push_t:experiments/mujoco_push_t/shared_xy:experiments/mujoco_push_t/repair26
nice -n 15 .local/mujoco-oc/venv/bin/python -u experiments/mujoco_push_t/repair26/train_strokes.py --use-metric --batch-size 16 --batches 8
```

The state training entry point writes each rollout batch and a
resumable optimizer checkpoint. PPO uses Monte Carlo returns discounted at
the 10 Hz control rate, a clipped likelihood ratio per contact choice, and a
learned value baseline. A pose-progress reward, time spent on target, and
the deadline success bonus score policy actions. Validation ranks deterministic
policies by finishes, reaches, then mean peak overlap. The eight-feature
checkpoint is evaluated on 100 held-out starts shared with both baselines.
The earlier six-feature run uses the command above without the three training
options and writes to `repair26/state/`.

For a deterministic rollout with the selected eight-feature state teacher from the checkout:

```python
import torch
from pathlib import Path
from control import SharedXY
from strokes import Selector, StrokeActor

selector = Selector(use_metric=True)
checkpoint = Path("results/mujoco-pusht/shared-xy-15s/repair26/state-metric/selected.pt")
selector.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
selector.eval()

env = SharedXY(True, "state")
try:
    seed = 70001
    env.reset(seed=seed)
    sim = env.unwrapped
    actor = StrokeActor(selector, *sim.block_pose, sim.tip, sim.goal_xy, seed=seed + 1)
    for step in range(150):
        action = actor.act(*sim.block_pose, sim.tip, sim.goal_xy)
        _, _, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            break
    print("deadline success", info["success"])
finally:
    env.close()
```

## Aligned one-push diagnostic

`aligned_policy.py` runs a separate positive control. PPO chooses forward
distance, lateral offset and lift in a frame defined by the block-to-goal
direction. The target stays fixed for the stroke. A constant policy context
tests whether a single learned stroke can work across these prealigned starts.
Training uses terminal overlap and success on MuJoCo rollouts. The evaluation
uses the ordinary 150-decision wrapper on new starts. This diagnostic applies
only to the aligned reset with the pusher already behind the T.

## Independent camera training

`bash experiments/mujoco_push_t/repair26/camera_run.sh --scratch` trains an
independently initialized contact selector. It receives pose estimates from
the overhead RGB image, tip position from proprioception, and the teacher's
goal coordinates. Simulated object state supplies the training reward and
evaluation metrics. Training and development use the same calibrated 96×96
camera with shadows, reflections and multisampling disabled for CPU speed.
The frozen-policy test uses the original renderer. The 40 test starts are
the first ten seeds in each quadrant of the existing 100-start test.
Checkpoints and per-episode results are under
`runs/mujoco-pusht/shared-xy-15s/repair26/camera-scratch/`.

The separate `camera_train.py` experiment warm-starts from state PPO and
updates its selector on camera rollouts. Its scores belong to a transfer
experiment. Report each initialization and its evaluation set when comparing
camera and state teachers.

The second state experiment adds two explicit descriptors to those six
components: the within-option standardized predicted geometric cost, and
its rank among the eight faces. Every action logit starts at zero here too.
This gives PPO access to the analytic planner's recommendation; a pure
planner is an important comparison for interpreting its score. Reproduce
with the same environment variables and `train_strokes.py --use-metric
--batch-size 16 --batches 8`. Its development cohorts use 40 starts per
checkpoint and its 100-seed final cohort is independent of the original
teacher benchmark. Load `repair26/state-metric/selected.pt` using
`Selector(use_metric=True)` for deployment.

The selected eight-feature state checkpoint reached and finished 98/100 original
randomized 15-second episodes on a fresh held-out cohort (25 starts per quadrant).
It was selected at batch 4 using development finishes, reach count and peak overlap.
The simpler six-feature state policy finished 65/100 on the original paired cohort.
These are separate cohorts. The fixed model and stroke controller are part of both
policies. Raw simulation state is not required by the stroke controller once the
observed pose, tip and goal are supplied.

The matched camera run uses `camera_run.sh --scratch-metric`. It initializes
independently and uses the same eight option features as the 98/100 state
checkpoint. It selects on 12 development starts and evaluates 10 fresh starts
per quadrant from the state metric cohort with the stock renderer. The
checkpoint and report live under `repair26/camera-metric/`. To replay either
camera checkpoint, use the project EGL setup and run `camera_eval.py` with
`--checkpoint PATH --output NEW_REPORT.json --base BASE --per-quadrant N`.
The evaluator chooses the appropriate feature count from the checkpoint.

The independent state test included 95/100 finishes for the fixed planner,
2/100 for uniform face selection, and 98/100 for the trained selector. In a
separate 16-episode inspection the selector chose the minimum predicted cost
in 123 of its 136 decisions. These policies share the same stroke proposals
and low-level feedback; the comparison tests contact selection.

## Deploy the independently trained camera teacher

The final selection compares camera-only PPO checkpoints on paired development
starts. The candidate camera observers include a CAD silhouette tracker and an
observer that predicts occluded motion in a private MuJoCo copy. The copy
starts with an unrelated fixed seed and is initialized from the image and
measured robot joints. Its predictions use the applied controls. The real
object pose and velocity are unavailable to the policy. One optional reset
maneuver clears the view if the initial silhouette is too small.

To replay one start per quadrant on Clifford with CPU rendering, run the
following from the ICL checkout. Each row records success and final overlap.

```bash
export PYTHONPATH=experiments/mujoco_push_t:experiments/mujoco_push_t/shared_xy:experiments/mujoco_push_t/repair26
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBGL_ALWAYS_SOFTWARE=1 CUDA_VISIBLE_DEVICES=''
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=1
py=.local/mujoco-oc/venv/bin/python
export MUJOCO_EGL_DEVICE_ID=$("$py" experiments/mujoco_push_t/paired15/egl_device.py software)
nice -n 15 "$py" experiments/mujoco_push_t/repair26/camera_eval.py \
  --deployment results/mujoco-pusht/shared-xy-15s/repair26/camera-final \
  --output /tmp/my-rollout.json --base 270000000 --per-quadrant 1
```

The deployment loader returns the saved actor and its chosen tracker. Create
a fresh controller at every episode reset and close its private simulator at
the end of the rollout. The main blind evaluation uses base 101,300,000,
10 starts per quadrant, the original RGB renderer, and 150 actions. Its
selection manifest records the source policy and checkpoint digest. After
selection, candidate evaluation slots can help score unique locked seeds,
then resume the candidate-specific reports. When the host is busy, the
software-rendered final comparison yields all but one such worker.

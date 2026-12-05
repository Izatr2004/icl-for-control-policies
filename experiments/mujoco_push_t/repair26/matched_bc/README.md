# Matched contact-selection BC teachers

This experiment fits independent state and camera BC policies to the contact
faces executed by the existing state-feedback script. Each corresponds to
one released model-assisted PPO teacher. Both members of a pair give the
same eight normalized features per candidate face to a shared linear
eight-parameter actor. Both run the same contact planner, retry logic and
low-level XY/lift feedback at inference. The camera pair uses the frozen
RGB, proprioception, goal and issued-command physics observer. Actor training
receives no PPO weights or action labels. The value head in the shared
checkpoint format is unused by BC.

The 64 training trajectories provided 230 simultaneous, labeled decisions
from 451 script choices. The 16 development trajectories provided 53 from
113. On those 53 held-out decisions the selected state clone reproduced 53
script faces and the selected visual clone reproduced 46. The state PPO and
state BC teachers each reached the goal in 40/40 and finished in 39/40 fresh
physical tests. They missed different starts.

| Teacher on the same 40 starts | Reached | Finished at 15 seconds |
| --- | ---: | ---: |
| State PPO | 40 | 39 |
| State BC | 40 | 39 |
| Camera PPO with published tracker | 36 | 33 |
| Camera BC with published tracker | 37 | 37 |
| Camera PPO with corrected tracker | 37 | 34 |
| Camera BC with corrected tracker | 38 | 38 |
| Fixed minimum-cost selector with corrected tracker | 38 | 38 |

With the corrected tracker, camera BC finished all 34 starts that camera
PPO finished and four additional starts. BC chose the same face as the
fixed minimum-cost visual controller at every encountered decision on
all 40 episodes. This makes the resulting command trajectories identical.
The artifact `paired.json` contains the original evaluation and
`camera-crop-guard/paired.json` contains the corrected evaluation.

The published camera PPO trained with an earlier passive visual tracker
before its stronger observer was selected on development trials. BC replays
demonstrations through the selected deployment observer. Both students
therefore receive trajectories from the same inference architecture, while
camera teacher training histories differ. The primary downstream comparison
is correct-goal, wrong-goal and empty context within each frozen student.

The dataset contains 64 randomized script rollouts for training and 16
disjoint rollouts for development. Every attempted episode is retained.
The script acts on state and drives the real robot in each demonstration.
Both BC models fit exactly the same expert faces on exactly the same ticks.
The collector checks at every tick that replaying the recorded face through
the state controller reproduces the script's motor command and decision
timing. The camera controller runs as a spectator. Its private simulator
receives the command that actually drove the real robot. When its replanning
clock differs from the script's clock, it executes the most recently
demonstrated face internally. A training label is emitted only on a tick
where both controllers request a fresh face and the script records an
executed choice. This excludes time-shifted labels. The active camera's
initial visibility maneuver, tracking error and timing differences can
exclude some script decisions. The saved trajectories retain the command
sequence and all expert, camera and matched decision ticks. The summary
reports this coverage by quadrant. Training renders images with the PPO
training renderer. Evaluation uses the original overhead renderer.

Each modality fits a multinomial cross-entropy actor with three fixed L2
penalties. Development log loss selects the checkpoint, which is frozen
before closed-loop testing. The test uses seed base 319,000,000, ten fresh
starts in each quadrant and the same 15-second deadline for every controller.
Run from the ICL checkout with
`bash experiments/mujoco_push_t/repair26/matched_bc/run.sh`. The launcher uses
one low-priority CPU worker, acquires the shared software rendering slot per
episode when host load exceeds 75% of the available CPU count, and resumes completed work. Data and reports are under
`runs/mujoco-pusht/shared-xy-15s/repair26/matched-bc/`.

On Clifford, set `ICL_GUARDED_RENDER=1` to let a second worker evaluate a
disjoint block of seeds during short turns on the existing idle-GPU vision
lock. One matched seed group uses one renderer for all three camera
controllers. Results are merged by seed after both workers finish. An
interrupted hardware group waits for the same device before resuming.

The model-assisted planner supplies its explicit cost and rank to PPO and BC.
State BC can therefore closely imitate the script by learning the ordering
already present in its input. A fixed camera policy always selecting the
minimum supplied rank is scored on the same held-out starts. The benchmark
measures teacher competence conditional on the common controller. The
downstream experiment freezes the teachers and compares students using
teacher-specific demonstrations. To use a BC source, load
`state/selected.pt` with `Selector(use_metric=True)` and `StrokeActor`, or
pass `camera/` to `camera_eval.load_deployment`.

## Camera numerical regression and reporting

The original published visual tracker raised a negative crop-size error
before the first action on fresh test seed 319010000. An unconstrained
silhouette fit had placed its entire candidate outside the image. The
corrected tracker rejects that candidate and uses the highest-scoring
coarse image location if all refinements leave the image. On the other
three first-quadrant-group frames checked, both tracker versions returned
bit-identical poses. A focused regression test exercises the case where
all three refined poses fall outside the image.

`test/` and `paired.json` score the original controller, including such
exceptions as failures. `camera-crop-guard/` independently reports the
corrected controller on every one of the same 40 seeds. The guard records
the first frame where the original code would throw and counts rejected
crops. In the absence of a guard hit, the executed arithmetic and selected
commands match the original path. When a hit occurs, the original score
counts only reaches before that frame. Per-episode rows identify cases
where a second greedy policy chose the identical face at every decision
on an already executed trajectory. These policies then issue identical
commands from that seed. Different action traces receive separate physical
rollouts. Artifacts record both frontend digests and the original regression.

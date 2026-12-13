# Direct motor teachers for randomized MuJoCo Push-T

Each actor chooses the horizontal tip displacement (up to 2 cm per axis) and
whether to lift or lower the pusher. It receives 150 decisions at 10 Hz. The
robot's ordinary inverse kinematics converts each commanded tip target to
joint controls. Decisions about contact, push direction, and when to change
direction belong to the learned policy. The original reset randomizes the
arm, T position, T yaw and target across four quadrants.

Both teachers in each modality observe the goal. The numerical actors use
simulator measurements. The visual actors use one overhead 96 × 96 RGB
camera, 16 proprioceptive measurements and two goal coordinates. The target
outline is hidden in the image. Camera training uses lighter graphics for
the initial runs. Evaluation uses the original graphics. The learning
architectures and budgets are recorded per arm.

| Arm | Training data and objective |
|---|---|
| State PPO and camera PPO | Separate randomly initialized policies learn from their own rollouts. The scalar training reward measures reduction of the tip-to-object gap, improvement in T pose and overlap, and staying on target through the deadline. |
| State BC and camera BC | Separate actors imitate the per-tick motor commands executed by the script. Demonstrations with the same episode IDs provide the state and visual training sets at each paired cohort size. |

Development uses 12 randomized starts, three per quadrant, with seeds
`1320000000 + 10000 * quadrant + index`. A checkpoint with at least
9 finishes can enter a separate one-time test on 40 starts, ten per
quadrant, with seed base 1330000000. The working target for a strong
teacher is 32/40 finishes. Reaching counts at any point. Finishing
requires at least 90% overlap at the 15-second deadline. Reserve
transformer training for separately qualified sources.

### Direct PPO repair

The current state and camera runs continue their own reward-trained checkpoints
with a curriculum of training starts. Launch or resume them with
`bash experiments/mujoco_push_t/direct15/run_motor_ppo.sh state curriculum`
and `bash experiments/mujoco_push_t/direct15/run_motor_ppo.sh camera curriculum`.
The launchers let each previous worker save its active batch and reuse its
resource slot. Each new run keeps an immutable copy of its parent and the
parent's optimizer. It uses four epochs per batch of 2,400 new decisions.
At the frozen 1,910,400-decision state checkpoint,
`compare_motor_epochs.py` compared caps of four and eight epochs on three
identical pairs of fresh rollouts. PPO's KL safeguard stopped each pair
after the same 10, 3 and 4 optimizer minibatches, respectively. The paired
actors produced identical evaluation outcomes, with zero finishes in 24
fully randomized episodes and one in 24 offset-pusher episodes per cap.
With `--learning-rate 0.0001`, eight epochs allowed 54–70 optimizer
minibatches and four epochs allowed 48. Both settings finished zero of
24 randomized starts and zero of 24 offset starts in this one-update test.
A separate equal-data pilot compared two 2,400-decision updates with one
4,800-decision update. After 4,800 fresh decisions per actor in each of
two matched trials, each schedule finished zero of 16 new fully randomized
starts and zero of 16 offset starts. Per-seed scores are in
`diagnostics/paired-rollout-size.json` in the state run.

At the first level the T begins aligned, 4–5 cm from the goal, with the pusher
behind it. Later levels vary the pusher position, approach direction, T yaw
and goal distance. The goal location is randomized across all quadrants at
every level. During the intermediate levels, 15% of reset draws explicitly
use the full task. The final level uses the original reset on every draw.
The warm-up is capped at 600,000 additional decisions, one quarter of the
run budget. A teacher that stalls on an artificial lesson still receives
the remaining 1.8 million decisions on the original randomized task if
needed. A teacher that clears its lessons or the native development gate
can start this phase sooner. Three consecutive zero-finish native checks
also trigger full-randomization training after 230,400 decisions on one
lesson, at least 96,000 on both push directions and at least 48,000 with
the deadline-aware critic if one has been enabled.
The state teacher entered fully randomized training at 2,054,400 decisions.
On the same 48 additional original starts, its 1,574,400-decision parent
and the handoff checkpoint each contacted the T in 28 episodes and finished
zero. Mean final overlap was 17.1% and 14.1% respectively. Per-seed data
are in the state run's `diagnostics/native-transfer-48-*.json` files. After
24,000 decisions on original resets, the same 48 starts produced 27
contacts, zero finishes and 14.3% mean final overlap.
The actor chooses XY and lift for all 150 ticks in every episode.
The goal-conditioned camera actor still observes overhead RGB, proprioception
and the two goal coordinates. Both teachers use the scalar reward from the
simulator and zero demonstrations.

If a teacher spends 96,000 decisions at one intermediate level, up to 20%
of its non-native starts can revisit a near-goal state encountered by that
same PPO policy during training. On the first camera level this can begin
after 24,000 decisions if the last 96 episodes reached the goal at least
four times, finished zero times and supplied four on-goal states in at
least two quadrants. The saved state includes the actual arm
and object velocities. The actor receives its usual observation and takes
all 150 new actions. Ordinary starts stay in the mix. Lesson checks, native
development, final fully randomized training and qualification all disable
these restarts. Deployment checkpoints contain only the policy and its usual
SB3 training metadata. The optional state reservoir is saved in the resumable
training checkpoint.

The curriculum also ports ManiSkill's normalized PushT reward for T-center
distance, yaw alignment and tip-to-T distance. It gives the policy feedback
for maintaining a useful pose across successive ticks. We add that scalar
to the existing placement and deadline reward, centering it on its value at
the episode start. At a fixed 150 ticks this subtracts the same discounted
constant for every trajectory from that start. The state schedule adds the
term after 192,000 new decisions and the camera schedule after 4,800.
Each run saves its pre-change weights, actual handoff step and digest.

An eight-seed transfer check exposed a directional gap. With the pusher
already behind the T, the same frozen state policy finished four forward
pushes and zero reverse pushes. A motor calibration finished all eight
in each direction. After 312,000 additional state decisions or 19,200
additional camera decisions, ordinary curriculum resets sample both axial
directions with equal probability. The pusher starts at the same clearance
from the crossbar or the tip of the stem for the aligned level. The actor
still chooses every action. The original lesson and full-task seed cohorts
retain their reset definitions so their scores remain comparable.

In 48 new state-PPO episodes, adding the time remaining to a regression
on the frozen critic's features reduced held-out return RMSE from 39.3 to
35.1 reward units across four episode-level folds. If two consecutive full
development checks still finish at most one of 12, the trainer can give
only the critic this clock. The first eligible checks are at 432,000
additional state decisions and 144,000 additional camera decisions. A
zero-initialized value correction preserves the current actor, critic and
optimizer at handoff. A deployed actor needs the original observations.

Software camera training uses stock graphics on one episode in four. On the
other three, it uses the lighter lighting and a lower-detail copy of the
robot's display meshes. The native collision model runs every physics tick.
All scored camera episodes use stock rendering. On eight paired frames with
the pusher close to the T, the lighter frames took 37 ms with the smaller
meshes and 97 ms with the original meshes. Their visible T masks had 99.9%
mean intersection-over-union. The frozen camera policy chose the same lift
on all eight pairs.
Development or lesson checks can use an idle reserved GPU for a complete
stock-rendered cohort. The per-seed file records the renderer. The independent
40-start qualification uses the stock software renderer throughout.

The eight-start lesson checks control promotion at six finishes. Native
development uses the original 12 seeds. An additional camera check at
31,200 new decisions measures early transfer without selecting a checkpoint.
At 187,200 total camera decisions this check recorded five contacts, no
90% placements and no finishes in 12 stock-rendered episodes.
Selection requires 9/12 finishes
after at least 24,000 decisions of fully randomized training. The frozen
checkpoint then gets one independent 40-start test, with 32/40 finishes
required for a strong teacher. See `ppo-repair/state-curriculum/` and
`ppo-repair/camera-curriculum/` under the direct run directory for
`protocol.json`, `promotions.json`, per-seed evaluations and optimizer checkpoints.

The preceding full-reset teachers used
`bash experiments/mujoco_push_t/direct15/run_motor_ppo.sh state contact`
and `bash experiments/mujoco_push_t/direct15/run_motor_ppo.sh camera contact`.
The launcher builds the required parent checkpoints on a fresh run. The
first pilot is available by omitting `contact`. Its workers checkpoint every 600 native decisions under
`runs/mujoco-pusht/direct15/ppo-repair/<modality>/`. Continuations checkpoint
every 2,400 decisions. The workers reuse the
original state and camera resource locks. Camera qualification uses stock Mesa EGL.

Both policies train from independent random weights on their own on-policy
rollouts and the full native reset distribution. PPO samples a bounded
continuous XY displacement and a binary lift. Both distributions condition
on the last issued command. The camera actor receives pixels, proprioception
and the teacher goal. Its CNN also has access to red-pixel moments computed
from the same frame. The scalar training reward measures actual T placement
and the pusher's distance to surfaces where contact could improve placement.
It continues to credit repositioning after contact. Only the actor issues
motor commands. The same 12-start development and 40-start qualification
rules above apply to both policies.

Pass `relative` as the second argument to continue either modality from its
own 9,600-decision checkpoint. This stage collects 16 full episodes per PPO
update. The actor can express XY motion in a frame defined by the observed
tip-to-T and T-to-goal offsets. The coefficients are learned from reward and
start at zero, preserving the parent's action distribution at handoff. The
RGB actor obtains its offsets from visible pixels and robot proprioception.
Development uses one stock rendering backend per checkpoint and records it
in the per-seed results. Reports and checkpoints for this stage are under
`ppo-repair/state-relative/` and `ppo-repair/camera-relative/`.

The `contact` continuation in the same launcher starts at the corresponding
24,000-decision relative checkpoint. The original state actor kept its initial
lift choice through every tick on all 12 development starts at that checkpoint.
This continuation learns lift from the observed physical scene, resets its
initial exploration odds to two lower commands per lift in expectation, and
retains the XY actor and critic. Up to 96,000 decisions, first contact and
each new best combined T placement pay once per episode. On the 48,000-step
state checkpoint this reward favored 12 unsuccessful rollouts that pushed the
T an average of 26.8 cm farther away. From 96,000 decisions onward, the
surface and contact bonuses give temporary feedback whose discounted sum is
zero by the deadline. Lasting reward comes from achieved T placement, center
distance and success. The native task, control rate and qualification
criterion apply throughout. Results are in `ppo-repair/state-contact/` and
`ppo-repair/camera-contact/`. The state folder contains the identical-trajectory
comparison in `reward-settlement-replay-48000.json`.

At 288,000 decisions, PPO can learn separate XY means and exploration
scales for raising and lowering the tool. The transfer preserves the previous
action probabilities, value estimates and optimizer moments. Each subsequent
XY command and lift choice is sampled from the joint learned policy.

From 432,000 decisions onward, the minibatch schedule includes all transitions
from the current rollout and retains PPO's existing KL early stop. Up to 12.5%
additional rows come from that same rollout
when the T actually reached at least 50% overlap. The highest-overlap rows
receive the largest allowance. GAE uses λ = 0.985 to carry more of the
deadline outcome back to earlier motor decisions. Every training episode
continues to use the original randomized reset and 150 decisions.

From 504,000 decisions, each gain or loss in measured placement earns its
discounted value on the tick when it occurs. This preserves the total
discounted reward of every trajectory, including its success bonuses. On the
451,200-decision state policy's 12 native development episodes, 46 of 406
ticks that worsened placement earned positive immediate reward under the
previous timing. The new timing reduced that count to one on the same
actions. The largest change in any episode's total discounted return was
less than 1e-12. The paired report is in the state run's
`diagnostics/placement-credit-384000-451200.json`.

On software-rendered training batches after 96,000 steps, one episode in four
uses stock lighting and three disable shadows and reflections. All four retain
the original camera, occlusion geometry and antialiasing. Hardware training
and every evaluation use stock graphics. On 36 paired frames the lighter
setting preserved 99.3% intersection-over-union of the visible red masks.
The paired physical trajectories matched exactly.

For current scores only, run `python3 experiments/mujoco_push_t/direct15/status.py --ppo`.

The sim-state precision experiments both start from the 3,638,400-decision
native PPO checkpoint. `bash experiments/mujoco_push_t/direct15/run_motor_ppo.sh state precision`
trains small placement corrections with mixed training starts. The `state rotation`
variant freezes that parent actor and trains a local motor correction using
the measured positions of three T landmarks and their target positions.
During turn practice, its reward allows the center to move up to 6 cm while
the T rotates. Each variant trains exclusively on its own new PPO rollouts.
The status table reports additional training decisions for these variants.
All reported full-task evaluations use the original random starts, motor
limits and 90% final overlap at 15 seconds. The `lessons-*.json` reports are
separate diagnostics on small pose corrections.

`state rotation-restarts <rotation-checkpoint>` continues a scored rotation
checkpoint with its optimizer. During practice it can reset MuJoCo to an
unsolved state that this PPO visited shortly before a placement or a small
angular error. The reset buffer stores simulator states. PPO collects fresh
actions and rewards after each restart. The final training phase uses the
original random starts, and the evaluation checkpoints contain only the
learner and its optimizer. Per-batch logs count restored starts separately.

At 96,000 additional decisions this continuation finished 3/12 standard
development starts. Its 144,000-decision rotation parent finished 1/12.
On 48 fresh original starts paired across the same checkpoints, both
finished 2/48. The candidate reached 90% overlap in 4/48 and the parent
in 3/48. Registration and individual episodes are under
`state-rotation-restarts/diagnostics/native-replication-candidate-96000/` in
the PPO run directory. These 48 seeds are separate from the 40 qualification seeds.

The `state achieved-motion <checkpoint>` continuation uses a catalog from
64 original training-only rollouts of that PPO. The catalog contains the
T's observed translation, change in orientation, and initial pusher pose.
Each practice reset pairs one such movement with a newly sampled native
goal and places a stationary T at the corresponding starting pose. PPO
chooses every subsequent action. Training gradually randomizes the arm and
returns to entirely native resets. Once all starts are native, PPO can update
the entire motor policy at a learning rate of 0.00005. To build and check the catalog, run
`achieved_motion_starts.py <checkpoint>` with the same Python environment
and module paths as the state launcher.

The motion curriculum finished 3/12 development starts after 48,000
additional decisions. Its parent finished the same three. The final 96,000
decisions used 640 entirely original training episodes. At 384,000 decisions
the final checkpoint finished 0/12 on development. On the 48 original
comparison starts fixed before the final evaluation, it contacted the T in
44/48, reached 90% overlap in 3/48 and finished 2/48. Its parent contacted
37/48, reached 4/48 and finished 2/48. The two policies finished different
episodes. Mean final overlap was 35.9% and 38.6%, respectively. The final
checkpoint also corrected zero of eight small turns. The 40 qualification
starts remain unused for these runs. Per-episode scores and checkpoint hashes
are in `state-achieved-motion/diagnostics/native-replication-candidate-384000/`.

`revisit_native_ppo.py` tests whether PPO can master one original reset
where its own stochastic policy has already finished twice and its
deterministic policy fails. It screens disjoint training seeds and records
the first eligible one. Each 150-decision episode starts from that same
native state. PPO receives a scalar reward of 10 for a finish at the
deadline and zero otherwise. The `--learn-lift` variant updates two
coefficients on the learned probability of raising the pusher and keeps
the two conditional XY distributions fixed. Both variants start from the
same PPO and use the same episode and optimizer budgets.

`--nearby-transfer` selects the 16 most similar native resets out of 512
new starts in the same quadrant, using only their initial geometry.
`--native-transfer` scores each stopping checkpoint on the same 48
four-quadrant comparison starts as its parent. Both use deterministic
actions. `--action-sampling` isolates the effect of sampling the lift or
the XY command on the single training start. The per-seed scores are under
`state-native-revisit/`.

The selected Q3 training start had a 13.6 cm center error and a 66.8°
yaw error. The parent kept the pusher raised for all 150 deterministic
decisions and finished 4/32 stochastic trials. After 96,000 decisions of
all-weight PPO on this start, sampling finished 10/32 matched trials.
The deterministic policy still kept the pusher raised. It finished 1/16
nearby starts, 1/12 standard development starts and 2/48 standard comparison
starts. The lift-only PPO finished 4/32 stochastic trials on the training
start, 0/16 nearby, 0/12 on development and 3/48 on the same comparison
starts. All three comparison finishes were in Q4. It retained one of its
parent's two finishes. Both fixed-start experiments kept the original 40
qualification seeds unused.

From the ICL checkout, run `python3 experiments/mujoco_push_t/direct15/status.py`
for completed, seed-checked scores and training progress. Output files are
under `runs/mujoco-pusht/direct15/`, including the per-seed
`controls-development.json`. The stationary pusher, random commands held for
12 ticks, and script are controls on the same development starts. The
state-only nearest-neighbor motor clone in `memory-bc/` retrieves short
sequences of actual demonstrated commands. Its optional classifier learns the
last lifted segment from the demonstration actions. The registered candidate
uses 256 successful demonstrations per quadrant and chooses three commands
per query. Its independent 40-start test uses base 1340000000 and the same
development and finish criteria. Its report records the hashes of the policy
code and every training trajectory. The neural BC candidates retain their
original held-out cohort.

A second state retrieval clone can continue a demonstrated motor sequence
when the current observation still matches that demonstration. After the
12-start development check, the five designs are compared on 20 additional
development starts with base 1325000000. The first design in the registered
order to meet 9/12 and 15/20 is frozen for 40 new starts with base
1341000000. These separate 40-start scores validate individual teacher
variants. Comparisons between methods should use the same test starts.

Exploratory state BC runs in `target-bc/` and `intent-bc/` learn from the
same clean motor recordings. The former also uses the per-tick commanded
tip position as an imitation target. The latter infers a latent segment from
the demonstrated lift and lower commands and retrieves motor commands with
that conditioning. In `recovery-bc/` a previously fitted state clone first
acts on a new natural reset, then the script attempts to recover on the same
episode clock. Additional imitation labels include only the script commands
after the switch in successful recoveries that began below the goal
threshold. This study uses a different training distribution from clean BC.

The frozen 1,024-demo state lift-cycle BC reached 35/40 and finished 32/40
on its independent cohort, with ten fresh starts per quadrant and base
1346000000. On the identical starts the source script reached 36/40 and
finished 35/40. The BC development results were 10/12 and 15/20 finishes.
The identical frozen actor finished 28/40 on a second unused cohort, where
the script finished 32/40. Across the 80 starts the actor finished 60 and
the script finished 67. The 2,048-demo clone also finished 28/40 on that
second cohort.
Its stored demonstration segments and coordinate features are hand-designed
aspects of this non-neural behavior clone. At deployment the selected
demonstration guides the choice of motor labels at subsequent observations.
The policy computes each XY/lift command from those labels and its measured
state. No script, model-predicted contact, or simulated future is used.
The 2,048- and 4,096-demo versions retain the same policy design and each uses
a separate fixed 40-start cohort. To load the validated 1,024-demo teacher,
call `validate_intent.load_frozen("runs/mujoco-pusht/direct15/intent-bc/frozen-1024.json")`
from the checkout root, call `reset()` for each episode, and pass the teacher's state
observation to `act(obs)`. The archive `intent-bc/state-bc-1024.zip` bundles
its recorded parameters and verified scores for extraction at the checkout
root.

The first direct state ICL dataset uses only this frozen 1,024-demo BC
teacher. Its nine student-observable features omit the goal; labels are the
three motor commands actually sent each tick. Recorded commands reproduced
all 150 physics states and overlaps on the replay check. The true-goal teacher
finished 8/12 of the exact in-distribution transformer query starts and 6/12
of the Q4 query starts. The student pilot compares correct, wrong-goal and
empty demonstrations on these same starts. Its collector and training runner
write to `runs/mujoco-pusht/direct15/teacher-icl/`.
The two-layer pilot completed 1,000 updates. In each prompt condition it
reached and finished 0/12 in-distribution queries and 0/12 Q4 queries.
These rates describe the student; the teacher ceilings above were measured
on the identical query starts.

### Diagnosing and retraining the goal-hidden BC student

The original student kept the pusher raised for all 1,800 actions on 12
development starts. The frozen teacher lowered it on every start. In its
216 original training rollouts, 1,376 of 32,400 commands switched from
raised to lowered. The controlled GPT comparison in `icl_transition.py`
gives transitions more weight and sometimes masks previous query commands
during training.

The second student in `icl_chunk_policy.py` learns a destination from two
demonstrations and a motor sequence from recent measured tip and T states.
Its destination estimate uses the observed final T centers in the
demonstrations, with weights and offsets predicted by a transformer. The
motor transformer learns six future commands. The primary evaluation
observes the simulated scene and issues one direct command every tick.
A secondary evaluation executes three predicted commands before replanning.
Four collection rounds add 864 rollouts of the same teacher at the original
72 training goals, bringing the clean training set to 1,080 episodes.
The teacher was trained across all four quadrants. Each student's training
goals are exclusively in Q1–Q3. Its Q4 demonstrations are presented at
evaluation time.
The recovery study uses a separate set of training resets. The student
begins each episode and its frozen teacher takes over once. Only commands
the teacher executes after the handoff can be targets. Support episodes
always come from the clean training set.

The first trained demonstration encoder estimated the 12 development targets
with 0.47 cm mean error under correct demonstrations. With that encoder and
a separately fitted retrieval motor, the hybrid finished 3/12 original
in-distribution tests and 4/12 Q4 tests. Wrong prompts gave 1/12 and 0/12,
and empty prompts gave 0/12 on both sets. At 600 updates the fully neural
motor finished 0/12 on both sets. The motor-only refinement freezes this
encoder, uses all 162,000 clean motor labels, and puts additional imitation
weight on the command issued immediately. Both its context encoder and motor
transformer run online during evaluation.

A small parametric readout also learns the commanded tip position in the T's
coordinate frame from the 64,876 teacher press commands in the clean set.
During a predicted press the student combines its direct displacement with
the displacement to its predicted tip position. The readout stores 2,010
mode-specific coefficients. Its deployment inputs are the transformer's
hidden state and current physical measurements. On the original paired
test it finished 2/12 in-distribution and 0/12 in Q4 with the correct demos.
Wrong and empty demos gave zero finishes in both splits.

On another 48 goals, the frozen encoder and retrieval motor finished 7/24
in Q1–Q3 and 5/24 in Q4, with zero finishes in each split under both wrong
and empty demonstrations. Its true-goal teacher finished 16/24 and 15/24
on the identical physical resets. These are secondary hybrid results. The
neural candidates have their own checkpoint selections and report files.

These runs share the existing project training lock. From the repository
root, run `bash experiments/mujoco_push_t/direct15/run_icl_repair.sh chunks`
for the clean motor transformer. The same runner accepts `transition` for
the original GPT, `motor` for the motor-only refinement, and `recovery` for
the corrective fine-tune. Each writes to a
separate folder under `teacher-icl/student/direct-state-bc-1024/`.
The status command above shows optimizer progress and completed rollout
scores. Final checkpoint selection uses development performance. A further
confirmation allocates 24 new goals in Q1–Q3 and 24 in Q4, with the same
reset per goal for correct, wrong-goal, empty and true-goal teacher trials.
Finishing means at least 90% overlap at tick 150.

The completed primary comparison selected the 6,000-update one-action
transformer, which had trained on 648 clean teacher trajectories and finished
4/12 validation starts. It finished 4/24 new Q1–Q3 goals and 4/24 new Q4
goals with correct demonstrations. On the identical starts it finished zero
in either split with wrong or empty demonstrations. The original GPT pilot
also finished zero on those 48 starts. The larger clean training stage and
the corrective fine-tune each produced fewer validation finishes. The
per-seed comparisons and verified replay are indexed in
`teacher-icl/student/direct-state-bc-1024/repair-results.md` under the run
directory.

The sustained-reward state PPO continues from the 96,000-decision state PPO
checkpoint. Its additional scalar reward measures the object's achieved
placement relative to the start of the episode. Its decision count includes
the original training.
From 144,000 decisions onward a trainable projection adds every component
of the 50-value observation to the state encoder. Its weights start at zero
to preserve the pre-transfer policy.

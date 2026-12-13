INTERIM RESULTS    /    Earlier state PPO student and matched preview

The earlier model is the transformer trained on complete demonstrations
from Jimmy’s original PPO teacher. Q1–Q3 use seeds [11, 29, 47].
Q4 uses seeds [11, 29]. Pages 1–4 include only complete 0–20 sweeps.
The full package will replace this archive at the same download path
after every remaining job finishes.

Page 5 and matched_preview.csv show the separate one-seed preview for the
three matched students. The CSV includes only conditions available for all
three students in both regions at seed 11. The condition named complete
is the independent full-approach control. No missing points were estimated.
The rest of the files in this interim archive cover the earlier student.

Open interim_continuous_demo.pdf. All rates are percentages of independent
15-second attempts by a frozen ICL student. The model sees the demonstrated T
pose, with the target coordinates removed. A near-goal pose can reveal where
the goal is. A finish requires at least 90% overlap at step 300. A reach
requires at least one such step. Center distance is measured in cm.
The clock series includes all assigned demos. The approach series includes
only those with a recorded first alignment. All contrasts are paired within
each region and subset. The shaded 95% intervals resample targets and model
seeds 3,000 times. There are few seeds and the intervals are pointwise.
For rare successes these intervals can understate uncertainty.

The two definitions of a complete demo
--------------------------------------
* The approach ends at the first 90% alignment, usually a few seconds in.
  Step k of 20 exposes floor(k * first_hit / 20) ticks. Prefix k includes the
  reset and the k cumulative observation/action samples. At k=20 this is 21
  samples from ONE trajectory. The fixed version samples 12 pairs evenly
  through the same time cutoff each time. It can revisit frames, especially
  when very little of the demonstration has been revealed. At zero both
  schemes use no teacher information. The query starts independently each time.
* The original full episode covers all 15 seconds, sampled at 12 pre-action
  frames with indices [0, 27, 54, 82, 109, 136, 163, 190, 217, 245, 272, 299]. To reproduce the earlier result,
  the clock series reveals original pairs before tick 15*k. Adjacent steps
  can reuse the same prompt and outcome. Step 20 is the original one-demo
  trial, including behavior after the first alignment. The full set of
  assignments is plotted on page 2. Both cohorts are provided in metrics.csv.
* We separately checked the original student's first action on identical
  reset states at all three seeds and both regions. The CPU float32 check
  feeds the same samples either incrementally using the transformer's cache
  or packed all at once. It tests both the full 15 s and first-alignment
  definitions. The maximum absolute action difference was 5.96e-07 in
  2,265 comparisons. This check is independent of the simulator rollouts.
* A "hit" observation is the state immediately after the first successful
  action. "last" is the final observation paired with an action, at 14.95 s.
  Single and repeated observation controls use zero action placeholders.
  Original_zero_actions retains all 12 different original observations and
  replaces each teacher action with zeros. A repeated observation tests
  whether the pose is informative at a familiar sequence length. It does
  not isolate attention, position, or the contribution of the robot state.

Matched evaluation and limitations
-----------------------------------
* Historical means the earlier state-PPO student. It uses the archived
  permutation's first demo and the same queries as the 0/1/2/4/8 sweep,
  with 24 goals and 8 starts in each region. In Q1–Q3 the last visible T
  center was within 1 cm in 186/192 assignments. The median number
  of originally sampled aligned poses was 10 of 12. Timing follows
  post-action overlap, so observation t>0 uses the overlap from action t-1.
* The matched students are the three original 24,000-update transformers.
  Each trained with a single source, 60 targets, 1,440 query trajectories
  and 2,400 one-second clips. Each camera input uses robot state and hidden-
  goal RGB. The other inputs use simulator state without the goal. These
  frozen students trained on separate nudges. Continuous support is a change
  in context distribution. No student was retrained on the present test.
* The state teacher is Jimmy's earlier 5 s PPO. The camera teacher is the
  single-camera Clifford checkpoint fifteen-cycle-13-scale-0.25.pt. The
  direct demonstrations come from the synthetic OC-Bench-style controller.
  Teacher histories differ. None of the student scores measures teacher skill.
* For each of 12 targets per region, all three teachers start from one shared
  native reset and follow their own trajectories, with different first-hit
  times. Each target has 20 independent physical query starts common across
  students, fractions and seeds. Each of the 24 targets used the first start
  in deterministic seed order at which all three teachers reached alignment
  before the last control step. We tried 12 candidates per goal and 60 extra
  candidates for the one goal with no common success. Only demonstrated
  success is selected. We never screen student queries for success.
* The earlier cohort includes teacher failures in the "all" controls.
  The "aligned" subset excludes any demo without a visible first-hit frame.
  Within each subset every contrast uses paired starts. Both subsets coincide
  for the three matched students. Do not add them together.
* All 5 prompt digests for the independently reconstructed full approach
  equal their corresponding 20/20 prompt digests. In 2 of 929 valid paired
  trials, the two separate simulations disagreed on the final success label.
  Fixed seeds and identical recorded starting states do not guarantee
  bit-identical batched GPU physics or policy inputs after restoration.

Files
-----
metrics.csv             Rates, trial counts, distances and pointwise 95% limits
per_seed.csv            The same means separately for each model seed
paired_effects.csv      Condition A minus B on matched starts
original_exposure.csv   How many archived teacher poses were aligned by slot
first_action_parity.csv First action with incremental and whole-demo input
replay_checks.csv       Prompt, model and reset hashes with replay disagreements
paired_outcomes.npz     Compact paired outcomes and query / demo identifiers

Student IDs are historical, jimmy (matched state PPO), camera and script.
id denotes new goals in Q1–Q3. q4 denotes the unseen quadrant. Fraction k
ranges from 0 to 20. A rate difference is in percentage points. Distance
differences are in cm, so a negative change is closer. Each *_outcomes
array is indexed by condition (*_keys), training seed (*_seeds), metric
[finish in percent, reach in percent, distance in cm], and physical query
start. Invalid first-hit trials are NaN. *_hit is in control ticks. Use
*_aligned to select the common subset. Coordinates in *_goal_xy are meters.
The historical *_sample_aligned and *_sample_distance_cm data are indexed
by physical query start and original prompt slot. * denotes student_region.

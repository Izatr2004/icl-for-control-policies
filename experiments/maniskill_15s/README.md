# ManiSkill 15-second Push-T teachers

**[Primary standardized results](../../results/maniskill-run-b/README.md)** cover one 15-second demonstration revealed in 5% increments. The students trained on one-second nudges. See [Run B instructions](../../snapshots/pusht-20261213/RUN_B.md) for reproduction and the [archived comparison](../../snapshots/pusht-20261213/README.md) for the original five-second teacher.

Two PPO teachers train from scratch on the Panda variable-goal task. Both see
the goal, use the same seven joint-delta actions and dense reward, and sample
randomized robot starts, T poses, and targets across Q1–Q4. Each episode
runs for 300 control steps at 20 Hz, including after the first success.

| Teacher | Policy inputs |
| --- | --- |
| State PPO | 31 state values, including robot state, explicit goal and movable T pose |
| Camera PPO | A 64×64 RGB frame, joint positions and velocities, TCP pose, and goal XY |

The camera encoder is the ManiSkill PPO baseline CNN. The goal marker is
removed from the camera scene at construction. The movable T remains in
the image. Camera actions are learned directly from PPO rewards.

From the repository root on Clifford, run:

```bash
bash experiments/maniskill_15s/run.sh
```

The launcher uses the local ManiSkill checkout and variable-goal task under
`.local/vargoal/state_rl`. It alternates modalities under the shared teacher
GPU lock. Each block selects one idle GPU. There are 1,953 PPO updates
per teacher, each with 256 environments and 100 rollout steps (49,996,800
transitions). The optimizer and policy carry between blocks. Completed
blocks can be skipped on restart. Block 0 begins from random initialization.
Training seeds start at 21 and advance by one at each block.

Logs and checkpoints are under `runs/maniskill-15s/{state,camera}/block-*`.
The paired launcher writes stage transitions to `pipeline.log` when redirected
there. At completion, each teacher's `evaluation.json` records its selected
checkpoint and 15-second reach and finish metrics. Selection ranks the last
block's candidates by 15-second finish rate, then reach rate, on 50 validation
starts per quadrant. The selected weights are scored on 100 separate starts
per quadrant, with the same reset seeds for both observation modalities.

## OCBench-style scripted demonstrations

The Panda script uses the MuJoCo feedback teacher's contact planner, OCBench
Hermite primitive, and observed T motion to choose and correct each push.
The script reads the teacher goal and the current T and tip poses. A translation
of the table origin puts these poses in the planner's workspace. Panda inverse
kinematics tracks each waypoint with the same seven normalized joint-delta
actions available to PPO. The circular stick stays vertical while the script
varies approach curvature, push height and speed by episode seed. Only the
command sent to ManiSkill advances PhysX.

From the ICL root, run a new four-quadrant collection:

```bash
bash experiments/maniskill_15s/run_ocbench_script.sh \
  --out runs/maniskill-15s/ocbench-script/my-collection --seed 4500000 --per-quadrant 5
```

The launcher uses the existing ManiSkill and OCBench installations. State
rollouts take one low-priority CPU slot. Adding `--rgb` requests an idle GPU
for ManiSkill's native goal-hidden 64×64 camera and records frames alongside
the same simulator states. The headless state collector skips the table's
white paint pass because SAPIEN creates no render shapes in that mode.

Each default archive contains one full episode with 300 pre-action states and joint
commands, the phase per command, the native overlap after every step and the
final state. The summary includes every attempted seed, first arrival at ≥90%
overlap, and overlap at the deadline. Seeds equal the base plus 10,000 times
the goal quadrant plus the zero-based trial index. Use disjoint seed ranges
for training and evaluation. The existing `experiments/pack_scripted_bc.py`
can pack the state demonstrations with `--selection success_end`.
Rerunning the same collection resumes from its saved episode archives and
summary.

The first frozen port reached 90% overlap and finished there on 87 of 100
held-out starts (base seed 4320000). Finishes in Q1–Q4 were 22/25, 21/25,
21/25 and 23/25. Successful trials first reached the goal at a median of
6.2 seconds. The per-seed results and all attempts are under
`runs/maniskill-15s/ocbench-script/heldout-4320000/`. A separate collection
(base seed 4700000) produced 27 successful state demonstrations from 32
attempts. Its 8,100 state-action pairs are in `train-state-demos.npz` under
`runs/maniskill-15s/ocbench-script/`.

### Five-second scripted teacher

Use `--seconds 5` to collect 100 decisions per episode at 20 Hz.

```bash
bash experiments/maniskill_15s/run_ocbench_script.sh \
  --seconds 5 --out runs/maniskill-5s/ocbench-script/heldout-4320000 \
  --seed 4320000 --per-quadrant 25
```

This version takes a low Hermite approach when the stick's straight path to the
contact clears the T. It lifts for obstructed paths. A bounded inverse-kinematics
solver tracks the tip position and tilt and lets the round stick rotate about its
axis. The contact controller can request a longer push on each step. The Panda
receives the same seven normalized joint-delta commands and the simulator ends
the episode at step 100. Both reach and finish use the native 90% overlap threshold.

The five-second script finished 58/100 trials on the original 100 matched starts.
The original script finished 29/100 at the same deadline, and Jimmy's frozen PPO
finished 81/100. On another 100 paired starts (seed base 6810000), the five-second
script finished 67/100 and the original finished 36/100. Each cohort has 25 targets
per quadrant. [Matched results](../../runs/maniskill-5s/ocbench-script/matched-results.json) ·
[Independent results](../../runs/maniskill-5s/ocbench-script/independent-6810000.json) ·
[Five-second side-by-side example](../../runs/maniskill-5s/ocbench-script/five-second-comparison.mp4)

Run `bash experiments/maniskill_15s/run_ocbench_script.sh compare-state-ppo --teacher local-seed21`
to evaluate the original local PPO used for the PPO-only ICL data. The table
lists the other checkpoint options. Omitting `--teacher` selects `state-15s`.
All checkpoints use their deterministic mean action on the script's 100 held-out
starts, 25 per quadrant. The evaluator matches all 31 initial observation values
and runs every controller for 300 steps on the same CPU PhysX task. Reaching
requires at least 90% T overlap with the target on any step. Finishing requires
the same overlap on the last step.

| Controller | Training episode | Reached by 15 s | At goal at 15 s |
| --- | ---: | ---: | ---: |
| OCBench-style script | Scripted | 87/100 | 87/100 |
| Local PPO `local-seed21`, original ICL teacher | 5 s | 100/100 | 50/100 |
| Local PPO `local-branch`, seed 1 | 5 s | 99/100 | 44/100 |
| Jimmy's frozen PPO `jimmy-reference` | 5 s | 96/100 | 84/100 |
| Local PPO `state-15s`, later retrain | 15 s | 7/100 | 5/100 |

The [matched comparison](../../runs/maniskill-15s/ocbench-script/state-ppo-comparison/teacher-review/comparison.md)
includes checkpoint provenance, earlier 400-start evaluations, per-seed results
and five four-way replays.

### Finding earlier state-PPO checkpoints

Run `bash experiments/maniskill_15s/run_ocbench_script.sh find-state-checkpoints`
to search saved policies under the same 15-second deadline. This uses one
low-priority CPU slot. The search screens all 82 distinct actors from the
15-second training run on eight common starts, two per quadrant. It takes
the leading screen candidates, the best checkpoints from the training logs
and the previous selection to a separate 32-start validation. It tests the
top two by final placement, the leader by reach, and the highest-ranked
candidate from before the last training block. A policy selected by more
than one rule is tested once.

For each of the two five-second training runs, the search tests the three
best logged checkpoints by finish rate and the leader from the archived
validation by the same metric. It selects one per run on the same 32
validation starts. Final scores use the script's original 100 starts.
The search saves the inventory, checkpoint paths, hashes and per-episode
results under `runs/maniskill-15s/state/checkpoint-search/`.

To record all 100 trajectories for a particular checkpoint, run
`bash experiments/maniskill_15s/run_ocbench_script.sh compare-state-ppo --checkpoint PATH`.
Each weight file gets its own SHA-256 directory under
`runs/maniskill-15s/ocbench-script/state-ppo-comparison/by-checkpoint/`.

Each pair below gives the initial search result and a second, fully recorded
pass on the same 100 starts. Reaching requires 90% overlap on any step.
Finishing requires 90% overlap at the 15-second deadline.

| Local state PPO | Trained with | Reached in each pass | Finished in each pass |
| --- | ---: | ---: | ---: |
| Block 10, [ckpt_76.pt](../../runs/maniskill-15s/state/block-10/ckpt_76.pt) | 15 s | 20 / 20 | 10 / 8 |
| Seed 1, [ckpt_251.pt](../../runs/maniskill-branch-ppo/state/stage-0/from-0000-try-000/ckpt_251.pt) | 5 s | 83 / 85 | 81 / 77 |
| Seed 21, [ckpt_1426.pt](../../runs/variable-goal-ppo-seed21/ckpt_1426.pt) | 5 s | 94 / 92 | 77 / 75 |

For the 15-second training run, block 10 checkpoint 1 led on 32 validation
starts. Checkpoint 76 was the validation runner-up and finished most often
among the three finalists on the held-out set. The [checkpoint scores](../../runs/maniskill-15s/state/checkpoint-search/checkpoint-scores.csv)
include the earlier baselines and the number of starts whose finish status
changed on a repeat. The [recorded replay](../../runs/maniskill-15s/state/checkpoint-search/videos/matched-15s-checkpoints.mp4)
shows the lowest-numbered held-out seed where checkpoint 76 finished on target
in the recorded pass.

### From-scratch 15-second state PPO

Run `bash experiments/maniskill_15s/run_state_ppo_15s.sh` to start or resume
this run. The [pipeline log](../../runs/maniskill-state-ppo-15s-scratch/pipeline.log)
records admissions, updates and validation. The PPO starts with random weights
and trains on the original variable-goal task in all four quadrants. Each
episode lasts 300 control steps at 20 Hz and continues after first success.
The actor receives 31 simulator state values and produces seven joint-delta
commands. The simulator supplies its native normalized dense reward.

The run uses Jimmy’s 1,024 parallel environments, 100-step PPO rollout
buffers, 32 minibatches, eight epochs and a learning rate of 0.0003.
Three buffers span each episode. The 489 updates total 50,073,600 transitions.
The launcher saves weights and Adam state every 15 updates and at each block
end. Each block validates its trained snapshots on 200 shared 15-second
starts. Final placement ranks first, then reach. The selected checkpoint
receives a separate 400-episode test.

On Clifford, each turn takes one idle GPU and a two-CPU affinity mask at low
priority. The launcher uses the shared training slot or the existing secondary
slot for bounded turns and yields the primary slot between active camera
stages. It requires at least three idle GPUs at admission,
checks host pressure and device occupancy during each turn, and yields its GPU
if another compute process arrives or the host comes under pressure. The
completed-phase markers let a later invocation resume this run.

The [script and Jimmy side-by-side video](../../runs/maniskill-15s/ocbench-script/state-ppo-comparison/jimmy-reference/script-vs-jimmy.mp4)
shows four 15-second held-out starts, one for each combination of the two
teachers' final outcomes. The [download bundle](../../runs/maniskill-15s/ocbench-script/state-ppo-comparison/jimmy-reference/script-vs-jimmy.zip)
includes the four individual clips, their seeds and all 100 paired results.

## Branch comparison

Run `bash experiments/maniskill_15s/run_branch_ppo.sh` from the ICL checkout.
This separate workflow writes to `runs/maniskill-branch-ppo/` and acquires the
shared ManiSkill GPU slot for each stage. A restart of the launcher can resume
training from paired weight and Adam checkpoints.

Both teachers train on Jimmy's randomized 100-step task, with 1,024 parallel
environments, 100-step rollouts, 32 minibatches, eight epochs and discount 0.99.
The state policy uses seed 1 and a constant learning rate of 0.0003 for 488
updates. The camera policy uses seed 2, the original 128×128 image with the
goal visible, and 24 numerical inputs including the explicit goal position.
Its schedule approximates Neil's variable-goal continuations: 1,723 updates
at 0.0001 with resets on success, 130 more at 0.00003, then 175 at 0.00003
with resets on success disabled. The first camera checkpoint milestone is
488 updates. Each update represents 102,400 transitions.

The launcher first evaluates Jimmy's frozen GitHub weights as a reference.
Each new teacher is selected on five-second validation episodes. State
selection prioritizes the worst quadrant's reach rate; camera selection
prioritizes overall finish rate. Held-out testing uses 100 fresh starts per
quadrant and records both reach and finish at steps 100 and 300 of each
trajectory. The 15-second score therefore measures how well a branch-trained
teacher keeps working beyond its training horizon.

## Neil's variable-goal camera PPO at 15 seconds

Run `bash experiments/maniskill_15s/run_neil_camera_15s.sh` from the ICL root.
This trains a fresh camera teacher on randomized arm, T and goal positions
across Q1–Q4. The policy sees one 128×128 RGB frame with the goal marker,
robot joint positions and velocities, the stick-tip pose and explicit goal
coordinates. It outputs seven Panda joint deltas. Preflight checks the start
library against Neil's checksum, measures whether the goal appears in the
actual camera and verifies a native timeout exactly at step 300 at 20 Hz.

The PPO batch contains 100 steps from each of 1,024 environments, so a full
episode can span three PPO batches. Training uses seed 2, 32 minibatches,
eight optimization epochs, discount 0.99 and target KL 0.2. The seven stage
lengths and Adam settings follow Neil's path through continuation 6. The
budget is 207,667,200 transitions. The effective initial learning rate is
0.0003 through 146,534,400 transitions. It drops to 0.0001 and then to
0.00003 at 176,435,200 transitions. As in Neil's run, reaching the goal can
reset an early training episode. From 189,747,200 transitions onward, every
training episode runs the full 15 seconds, including after first success.
[Original training notebook](https://github.com/Izatr2004/icl-for-control-policies/blob/d9d8a0677666aab02917183906cd10d0ab618f6d/Train_PushT_RGB_VarGoal_PPO_Long.ipynb) · [Continuation notebook](https://github.com/Izatr2004/icl-for-control-policies/blob/d9d8a0677666aab02917183906cd10d0ab618f6d/Train_PushT_RGB_VarGoal_PPO_Resume.ipynb)

All evaluations run for the full 300 steps. The final comparison scores the
same three training offsets Neil compared, selects by 15-second finish rate
with reach rate as the tiebreaker, and tests the selected weights on 400
separate starts (100 per quadrant). It also reports success at five seconds
on those same trajectories. The launcher writes the selected checkpoint and
scores to `runs/maniskill-neil-camera-15s/evaluation.json`.

The launcher reads the requested GPU count from
`runs/maniskill-neil-camera-15s/parallel-gpus` at each stage. A value of
`4` allows one camera policy to train on four idle GPUs with 256
environments per GPU. The workers average their gradients before each Adam
step. Together they still collect 102,400 transitions per update and use
32 minibatches per epoch. The launcher can use two GPUs or one when fewer
are free. With no preference file, it uses one. Each reserved GPU has its
own lock, and the training team holds the shared teacher lock.

A resumed stage restores the latest complete weights and Adam state and
starts fresh simulator trajectories. The active stage and reserved GPUs
appear in `runs/maniskill-neil-camera-15s/pipeline.log`. Each distributed
attempt also writes its cumulative transitions and measured throughput to
`progress.json` alongside its checkpoints.

### Camera PPO deadline repair

The repair starts with a five-second camera PPO trained on Clifford using Neil's setup.
It ranks twelve local checkpoints on balanced starts and confirms the two finalists on
a separate 256 episodes. The selected parent sees the native 128×128 RGB image, Panda
joint state, tool pose and target position. The corrected actor adds a continuous term
trained by PPO, using the parent's action, the numeric observation and ten shape
measurements of the red T in the same image. Both components act on every 20 Hz step.
During training the reward emphasizes improvements in native overlap and correct final
placement. The deadline score uses the original 90% overlap condition.

Run the two profiles together. Each reserves one idle GPU, caps CPU affinity
at two cores, and checkpoints after every 153,600 transitions.

```bash
bash experiments/maniskill_15s/run_neil_camera_repair.sh both
```

The first profile trains for 300 steps per episode. The second trains for 100 steps per
episode throughout, matching Jimmy’s five-second training horizon. Both are validated at 100 and 300
steps on 128 episodes. A separate 400-episode validation chooses the frozen checkpoint
across profiles. The final test uses 400 fresh starts, 100 per quadrant, and also scores
both camera profiles, the original camera actor and Jimmy's state PPO. On the 400 held-out starts the original five-second camera parent finished 128
episodes at 15 seconds. The five-second PPO correction finished 127 and the
15-second PPO correction finished 139. Jimmy’s state PPO finished 364. The
largest absolute difference between the initial robot, object and goal states across
observation modes was zero. [Held-out scores](../../runs/maniskill-neil-camera-repair/evaluation.json)

### Neil’s native five-second training recipe

Neil’s best published unassisted 15-second validation was 254/400 with
`rgb_vargoal_goalobs_100step_50m_cont6_lr3e-5_noreset/ckpt_171.pt`.
His notebook references the original weights in his Colab Drive.
[Neil’s checkpoint evaluation](https://github.com/Izatr2004/icl-for-control-policies/blob/e2dc3a3a89be82be1655b4a4a77762b8924c28ad/ICL_PushT_CameraTeacher.ipynb)

`bash experiments/maniskill_15s/run_neil_five_second.sh` runs a separate
49,971,200-transition experiment from the saved random initialization. Its Adam
state is checked for zero prior updates. It uses Neil’s native camera network,
the original ManiSkill reward, a learning rate of 0.0003, 1,024 environments,
100-step rollouts, 32 minibatches and eight PPO epochs. Training uses the
published early-reset-on-success setting.

The deterministic actor is evaluated through all 300 steps on fresh randomized
starts every 5.12 million transitions. Each evaluation records reach and final
placement at five and 15 seconds. The top three checkpoints and the latest checkpoint
are compared on a separate 400 validation episodes before a 400-episode test. Jimmy’s state
PPO and the frozen local camera references are scored on those same test starts. Progress,
weights and scores are under `runs/maniskill-neil-camera-5s-native/`. The
launcher can resume from saved model and optimizer pairs and releases its
reserved devices when the host crosses the existing CPU or memory thresholds.
The 49,971,200-transition run finished. Validation selected the 46.08-million-transition
checkpoint. It finished 1/400 fresh trials at both deadlines. Jimmy’s state policy
finished 368/400 at five seconds and 365/400 at 15 seconds on the same starts.
Across both independent 400-trial cohorts, the validation-selected camera correction
finished 278/800 at 15 seconds and the original local parent finished 266/800.
[Native run and paired trials](../../runs/maniskill-neil-camera-5s-native/evaluation.json)

The job-specific reboot watchdog is enabled with
`python3 experiments/maniskill_15s/neil_five_second.py enable-watchdog` and
removes its crontab entry after the held-out test.

### Automatic recovery on Clifford

From the repository root, enable the watchdog with
`/usr/bin/python3 experiments/maniskill_15s/neil_camera_watchdog.py enable`.
Clifford's user cron checks the run every minute, including after a reboot.
It adopts an active trainer and waits when the launcher is already queued
for GPUs. If the pipeline exits before the final evaluation, it starts the
usual launcher in a detached tmux session. Recovery restores the latest
complete policy and Adam checkpoint. A hard stop can repeat up to five PPO
updates (512,000 transitions).

The watchdog allows 15 minutes without a training update or checkpoint and
30 minutes without output during preflight or scoring. After a stall it
stops the affected workers. Repeated launch failures back off to a maximum
of 15 minutes between attempts. The watchdog removes its own cron entry when
the launcher writes `evaluation.json`.

Read `runs/maniskill-neil-camera-15s/watchdog.json` for the current phase
and last check. `watchdog.log` in the same directory records recovery events.
To turn off automatic recovery for a deliberate stop, run
`/usr/bin/python3 experiments/maniskill_15s/neil_camera_watchdog.py disable`.

The watchdog samples host CPU time, one-minute load, Linux pressure stall
information and available RAM every minute. All PPO ranks and helper threads
share a single CPU affinity mask. Each stage sets its mask before loading
the simulator, and the watchdog reapplies it to live threads. On Clifford,
the ordinary limit is eight of the 80 logical CPUs. The launcher keeps its
existing low scheduling priority.

| Mode | Host conditions (any one suffices) | Action for this teacher |
| --- | --- | --- |
| Throttle | One-minute load ≥50 on Clifford, idle CPU <20%, CPU pressure ≥10%, available RAM <10%, or full memory pressure ≥0.5% | Reduce the aggregate cap to two logical CPUs and defer new stages. |
| Hold | One-minute load ≥72 on Clifford, idle CPU ≤5%, CPU pressure ≥25%, available RAM ≤5%, or full memory pressure ≥2% | Stop the teacher, release its GPUs and RAM, and defer restarts. |

The load thresholds scale with the host's logical CPU count. Pressure uses
the kernel's 10-second average. After three consecutive healthy minute
checks, the watchdog restores the ordinary cap or resumes the last complete
checkpoint. The latest sample is in `runs/maniskill-neil-camera-15s/resources.json`
and earlier samples are in `resource-history.jsonl` in the same directory.

## Distance to the hidden goal with 0–20 demonstrations

The context experiment freezes separate ICL students for Jimmy’s numerical PPO,
the newest OCBench-style ManiSkill script, a numerical BC teacher fitted to that
script, and Neil’s original camera PPO when its checkpoint is available. Each
source has three transformer initializations (11, 29 and 47). All controllers
have 300 decisions at 20 Hz with the native seven joint-delta actions. The
script uses its newer bounded IK and low-approach controller for all 15 seconds.
These are synthetic demonstrations.

There are 60 training and nine validation goals in Q1–Q3. Each goal has 24
distinct source episodes. For each prompt the learner samples up to 20 episodes
without replacement and labels queries from other episodes. Each demonstration
contributes 12 state-action pairs spread across the entire episode, including
the first and last commands. Twenty demonstrations occupy 481 tokens including
the query. All attempted trajectories are eligible for ICL prompts. Models use
the project’s 12-layer, 256-wide, eight-head causal transformer. Each training
step shares a demonstration prefix across 16 independent query tokens per
prompt. A mask prevents interaction between queries and each has the same
position. Checkpoints are selected on validation action error.

Jimmy’s and the two scripted-source students observe the native 28 goal-blind
numerical fields. Neil’s student receives the robot’s 21 proprioceptive fields
and a NatureCNN embedding of the goal-hidden RGB frame pooled to 64×64. The camera teacher still gets
its original 128×128 image and explicit goal. The script-trained BC sees its
goal and four causal state frames. Its training uses successful scripted
episodes across four quadrants, with Q4 teacher-training goals distinct from
the Q4 ICL test goals. Validation uses closed-loop finish count with mean final
distance as the tiebreaker. Its student learns from the frozen BC’s own rollouts.

The independent test has 12 unseen Q1–Q3 goals and 12 Q4 goals, each with
16 fresh starts and a separate 24-episode support bank. Every correct- and
wrong-goal context size uses the same 384 starts and the same per-start demo
ordering. The wrong goal is a distinct target in the same quadrant. Full
native initial poses and velocities are saved once and restored across
conditions. The reference script executes CPU PhysX with its native Panda
Jacobian. The learned teachers and every closed-loop student use GPU PhysX.
Distance is the planar distance between the movable T and target in centimeters.

For each size (k), the report gives start distance, final distance, progress
from start to finish, and progress divided by (k) for positive counts. It
also gives additional progress over zero context per demo and the paired
improvement from adding demo (k) to the first (k-1). Positive values mean
closer placement. Reported intervals resample complete goals and training
seeds. Reports include final overlap, success ever, success at the deadline,
teacher ceiling and teacher-forced action error. Numerical sources additionally
evaluate a Q1–Q3 goal-conditioned BC baseline given the median demonstrated
endpoint at 1, 4, 8, 12, 16 and 20 demos.

Run or resume from the repository root with
`bash experiments/maniskill_15s/context_curve/worker.sh schedule`. Its
per-stage logs, status, checkpoints, per-start outcomes and CSV curves are
under [the experiment directory](../../runs/maniskill-context20/). The
scheduler reserves idle GPUs, caps aggregate CPU affinity to eight logical
cores and releases devices on host pressure. When only Neil’s input is
outstanding it waits without a GPU. Place his original
`rgb_vargoal_goalobs_100step_50m_cont6_lr3e-5_noreset/ckpt_171.pt` beneath
`runs/maniskill-context20/inputs/` to start that source.

### Direct-script student repair

The repaired numerical student learns from the script's own observations and seven joint commands. A transformer pools observed demonstration endpoints and motion into a target estimate. A second transformer reads four recent query states and predicts future stick motion and joint commands. Training samples moving commands more often. For each of three seeds, 72 closed-loop validation starts select the checkpoint and the action readout. The learned inverse readout maps desired stick motion and measured robot state to seven joint deltas. The one-step variants take a fresh observation after every executed action.

The CPU-data and GPU-data repairs use the same 1,440 training starts and the same training budget. Both run on native GPU PhysX at evaluation. Each uses the original benchmark's scripts as support for the matched 0–20 demonstration curves. A separate confirmation uses 24 newly sampled goals, 20 fresh GPU-script support trajectories and eight separate query starts per goal. It tests empty, correct and same-quadrant wrong prompts. The validation-selected training recipe is frozen before the confirmation. [Protocol and seeds](../../runs/maniskill-context20/direct-script-repair/confirmation/protocol.json) · [Results](../../runs/maniskill-context20/direct-script-repair/reports/results.md)

From the ICL root, run each command after the preceding one completes. The final scheduler uses the shared GPU locks, keeps at most four evaluation GPUs active and resumes from completed trial files.

```bash
entry=experiments/maniskill_15s/context_curve/worker.sh
bash "$entry" repair_schedule diagnose
bash "$entry" repair_schedule feedback
bash "$entry" repair_schedule train
bash "$entry" repair_schedule collect --variant native
bash "$entry" repair_schedule train --variant native
bash "$entry" repair_schedule fresh-collect
bash "$entry" repair_schedule finish
```

### Motor retraining on direct scripted demonstrations

The second motor training run warm-starts the three validation-selected numerical students and freezes their demonstration encoders. It fine-tunes the motor transformer using stick contact locations estimated from observed motion. A learned withdrawal head predicts when to retract using the inferred target and the observed T pose. Training uses the original 1,440 scripted trajectories, then adds 1,440 complete script trajectories on 120 new Q1–Q3 goals. Both the previous and retrained weights are evaluated on identical starts, support episodes and native joint controls at 48 new target locations. [Registered experiment](../../runs/maniskill-context20/direct-script-refit/protocol.json) · [Paired results](../../runs/maniskill-context20/direct-script-refit/reports/results.md)

Run or resume the data collection, training, validation and comparison from the ICL root with `bash experiments/maniskill_15s/context_curve/worker.sh refit_run schedule`. All stages share the four-GPU admission limit and host-pressure guard.

### Matched evaluation at 0, 1, 2, 4 and 8 demonstrations

The frozen Jimmy PPO–trained and direct-script students share 48 held-out goals and 384 physical query starts. Their own teachers generate demonstrations from identical support starts. Every positive context size uses correct-goal and same-quadrant wrong-goal prompts. A separate repeat evaluates the PPO-trained students on their original 24 goals. All rollouts run for 15 seconds and use the native overlap criterion.

Run `bash experiments/maniskill_15s/context_curve/worker.sh matched_context schedule` from the ICL root with the archived checkpoints and episode banks in place. The guarded scheduler writes a separate run directory and resumes completed conditions after an interruption. [Frozen inputs and test design](../../runs/maniskill-context20/matched-context-0-8/protocol.json) · [Rollout results](../../runs/maniskill-context20/matched-context-0-8/reports/results.md)

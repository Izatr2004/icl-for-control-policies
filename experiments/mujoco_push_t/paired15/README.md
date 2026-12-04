# Four MuJoCo Push-T teachers at 15 seconds

All four policies target the UR5e Push-T task in the parent directory. Each
receives the two goal coordinates and emits the same seven joint and
gripper commands at 50 Hz. State policies receive 41 simulator values.
Camera policies receive 96×96 target-hidden overhead RGB and 16 proprioceptive
values. The deadline is 750 steps and success requires 90% footprint overlap.

Run `bash experiments/mujoco_push_t/paired15/run.sh` from the ICL checkout
after installing the parent environment. The output directory is
`runs/mujoco-pusht/four-teachers-15s`. CPU workers use one math-library
thread each with nice level 15. Camera PPO and scripted RGB collection can
share one idle GPU under the project lock. To let MuJoCo vision run alongside
ManiSkill on a second GPU, set `ICL_SECOND_GPU=1` when starting the launcher.
Both 15-second launchers lock their selected device and check for 0% GPU
utilization and less than 128 MiB allocated before each block. Camera learning
uses CPU PyTorch and the GPU renders observations. The command resumes completed PPO blocks,
scripted episodes and BC stages. A clean launch needs a working Mesa software
EGL display or access to the shared GPU. When Mesa enumerates more than ten
EGL devices, the isolated env's dm_control and MuJoCo EGL query limits must
include the software device for the optional CPU camera pilot.

## PPO

Both continuous-action PPO policies start from random weights, use the
same progress/overlap reward and a budget of 2,097,152 steps each. The
training-only reset curriculum starts up to 80% of episodes with the stick
behind a near-aligned T. That fraction falls linearly to zero over the first
55% of steps. The policies learn exclusively from environment rewards.
GPU acquisition and process restarts can split rollouts into training blocks.

## Scripted BC

Training collects the first 100 successful demonstrations per quadrant,
and validation collects 12 more per quadrant on separate seeds. Camera
frames come from deterministic replay of the saved actions. The collector
checks the recorded states and overlap, and both policies train on the
same selected actions. Each trajectory supplies up to 144 uniformly sampled
steps through first success and up to 48 afterward. An eight-episode pilot
checks the pipeline. The full fit restarts from scratch and trains for 30
epochs. The training and validation base seeds are 711000 and 811000, with
a quadrant offset of 10000 and an episode index.

## Evaluation

Each model family validates candidate checkpoints on four new starts per
quadrant (base seed 1011000), ranked by finish count, reach count and mean
final overlap. Each selected checkpoint then runs on 25 separate starts
per quadrant (base seed 1111000). Every policy gets the same natural resets
and 15-second deadline. Per-seed rows and the selected checkpoint are
written to each model's `evaluation.json`. The earlier 200-rollout scripted
benchmark and five-video review sample are held out from training.

The matched temporal BC candidate uses the current observation, numeric history
at 80 and 240 ms, and an eight-command supervised target. It executes four
commands before predicting again. The state model also computes tip-to-block
and goal-to-block displacements from simulator information. Camera BC uses
RGB at the current timestep, proprioception, and goal information. Both
candidates see the same demonstration episodes and action anchors as the
single-step fit. Each family's checkpoints are chosen on rollout validation.
The four-track summary in `results.json` picks the BC family using validation
finish count, reach count and mean final overlap; the test episodes are then
reported for that selected model. Rendering falls back to bounded CPU workers
while the common GPU slot is occupied.

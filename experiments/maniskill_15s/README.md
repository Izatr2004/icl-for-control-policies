# ManiSkill 15-second Push-T teachers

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

## Matched ICL evaluation at 0, 1, 2, 4 and 8 demonstrations

The frozen Jimmy PPO–trained and direct-script ICL students share 48 held-out goals and 384 physical query starts. Their teachers generate demonstrations from identical support starts. Each positive context size has correct-goal and same-quadrant wrong-goal trials. A separate repeat evaluates Jimmy’s student on its original 24 goals. All trials use the native overlap criterion at the 15-second deadline. [Results](../../results/maniskill-context20/matched-context-0-8/reports/results.md) · [Reproduction instructions](../../results/maniskill-context20/README.md#matched-evaluation)

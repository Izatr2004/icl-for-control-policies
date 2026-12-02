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
checkpoint and 5-second and 15-second metrics. Selection ranks the last
block's candidates by 15-second finish rate, then reach rate, on 50 validation
starts per quadrant. The selected weights are scored on 100 separate starts
per quadrant, with the same reset seeds for both observation modalities.

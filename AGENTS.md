# Izat’s ManiSkill Push-T experiments

Izat’s active branch is `izat/maniskill-push-t`. The current study compares
separate ICL transformers trained on state PPO, single-camera PPO and
synthetic scripted demonstrations. The MuJoCo experiments are historical.

Start with `snapshots/pusht-20261213/README.md` for the preserved comparison
and cluster restart instructions. If this checkout lacks the handoff, read
it with `git show izat-pusht-20261213:snapshots/pusht-20261213/README.md`.
Check the current branch and local changes before switching worktrees.

Keep the two evaluation protocols separate. The standardized sweep counts
independent one-second nudges. The continuous sweep reveals 0–100% of one
approach to first alignment in 5% increments. Check the saved trials for
current progress before resuming.

# Izat’s ManiSkill Push-T experiments

Izat’s active branch is `izat/maniskill-push-t`. The current study compares
separate ICL transformers trained on state PPO, single-camera PPO and
synthetic scripted demonstrations. The MuJoCo experiments are historical.

For the latest state PPO follow-up, read `snapshots/pusht-20261213/RUN_B.md`
on the active branch. Run `bash run_jimmy.sh` in the dedicated checkout or
private bundle on the new cluster. The authenticated teacher is the original
15-second annealed checkpoint 631. Keep the checkpoint private. The students
named `jimmy` in the preserved release used the earlier five-second teacher.
Use `jimmy-15s-b` for the new students. The reproduction is superseded.

Start with `snapshots/pusht-20261213/README.md` for the preserved comparison
and cluster restart instructions. If this checkout lacks the handoff, read
it with `git show izat-pusht-20261213:snapshots/pusht-20261213/README.md`.
Check the current branch and local changes before switching worktrees.

Keep the two evaluation protocols separate. The standardized sweep counts
independent one-second nudges. The continuous sweep reveals 0–100% of one
approach to first alignment in 5% increments. Check the saved trials for
current progress before resuming.

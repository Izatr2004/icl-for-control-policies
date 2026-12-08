# Gripper-space PPO for OCBench block-lite (random goals)

PPO from scratch (no demos, no BC init) on `block-lite-single-task1-v0`, with the policy acting in
**gripper space**: `[dx, dy, dz, dyaw, dgripper] / env ee limits`, the expert's and Nathan's best BC's
action space. Motivation: joint-space PPO stalls at ~15 cm (best 19.2%), the same joint-drift problem
that held joint-space BC at 0% (Nathan's README, 2026-12-06). His decision note names gripper-space
actions as the fair lever for PPO.

- `ee_warp.py`: batched ee -> joint conversion for the MuJoCo Warp env, using OCBench's own GPU IK
  (`ee_targets_to_joint_actions`), solved from the current joints each step; same convention and
  workspace clipping as Nathan's CPU `ee_actions.py`.
- `ppo_ee.py`: Nathan's `ppo.py` (nathan-state-bc @ feca0cf) + `--action {joint,ee}` and `--max-hours`.
  Reward, goals, evaluation and gate are unchanged. (BC-init flags removed: PPO stays independent.)
- `test_ee.py`: checks. Random ee commands move the gripper the commanded way; a crude hand-written
  ee pick-and-place succeeds 7/8 through this path (so grasping works through the conversion).
- `Train_OCBench_Block_PPO_EE.ipynb` / `run_kaggle.py`: Kaggle T4 x2, two configs in parallel, both with
  Nathan's `prec` reward (`--w-prec 3 --w-reach-prec 1 --lr-schedule const`), 200M steps or 10.3 h,
  gate 2% at 25M:
  - `ee_a_std022`: initial action std 0.22 (`--init-log-std -1.5`, about 5 cm per step)
  - `ee_b_std037`: initial action std 0.37 (`--init-log-std -1.0`)
  (Nathan's default std 0.61 would be ~15 cm of random motion per step in gripper space.)

Kaggle: `jimmygliu/train-ocbench-block-ppo-ee`. Results (Kaggle T4x2, ~10.5 h, ~135M steps each, from scratch, no BC):
- ee_b_std037 (seed 1, init log-std -1.0): 99.6% success, within 8 cm 99.9%, median final dist 0.1 cm at 132.7M; best eval 100% @ 31M. Independently re-verified: last.pt on 96 fresh-seed episodes in the real OCBench env = 96/96 success, mean 16 steps, median final error 0.19 cm; zero/random-action controls = 0%.
- ee_a_std022 (seed 0, init log-std -1.5): reached ~98-99% by 5-6M steps, best 100% @ 54M, but collapsed late: 1.5% success at 137.6M (median 34 cm). Use its best checkpoint, not last.
Compare joint-space PPO best 19.2%.

Kaggle gotcha: its default Python 3.13 cannot build `labmaze` (an OCBench dependency), so the notebook creates a
Python 3.11 venv (same as the 15 s scripted run) and installs torch 2.6.0 with CUDA 12.4 into it.

Gripper convention: `proprio/gripper_opening` is 0 = open, 1 = closed.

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

Kaggle: `jimmygliu/train-ocbench-block-ppo-ee`. Results: TBD.

Gripper convention: `proprio/gripper_opening` is 0 = open, 1 = closed.

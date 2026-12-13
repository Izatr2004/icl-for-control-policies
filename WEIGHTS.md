# Shared weights (Jimmy, 2026-12-12)

The trained weights from the state-based ICL work and the OCBench PPO run are in one Google Drive folder,
**`icl_weights_share`** (about 156 MB). Drive link: _TBD, paste it here once the folder is shared._
They are not in git (the transformers are 39 MB each). The Drive folder has its own `README.txt` with the same notes.
SHA-256 prefixes let you check a download.

| File | Size | SHA-256 (first 16) |
|---|---|---|
| `icl_transformer_seed0_best.pt` | 39.1 MB | `611b2307e1cb6c60` |
| `icl_transformer_seed1_best.pt` | 39.1 MB | `72e43e45cd4f889b` |
| `icl_transformer_seed2_best.pt` | 39.1 MB | `bff75317dc41ea8e` |
| `teacher_5s_ppo_vargoal_seed1_50M.pt` | 1.1 MB | `430807142173472f` |
| `teacher_15s_B_anneal_ckpt631.pt` | 1.1 MB | `3738a56bf659fd79` |
| `teacher_15s_A_const_ckpt651.pt` | 1.1 MB | `ee2fd68a5d378fd9` |
| `ocbench_ee_ppo_last.zip` | 3.4 MB | `492bfd3f153d45e9` |
| `eval_demos/test_in_ppo.npz` | 19.5 MB | `31869c060ac85995` |
| `eval_demos/test_q4_ppo.npz` | 19.5 MB | `44ddf1bc926a9160` |

## What each is

- **ICL transformer** (`state_icl/pusht_icl.py`, 9.75M parameters, goal hidden from the input, PPO-teacher demos). `best.pt` is the
  lowest validation action error. Seeds 0 and 1 come from the Kaggle notebook `Train_PushT_ICL_PPO_NathanRecipe`, seed 2 from
  `Train_PushT_ICL_PPO_Seed2_Baselines`. Each file carries its own config and normalization stats; load with
  `pusht_icl.load_learner`. Test results, k = 4 demos, success-once / at-end (%), Q1-Q3 | Q4 held out:
  seed 0: 93.8/87.1 | 89.5/79.9, seed 1: 91.8/86.5 | 87.9/74.4, seed 2: 91.4/86.9 | 85.4/70.9, mean 92.3/86.8 | 87.6/75.1
  (`state_icl/RESULTS.md`).
- **5 s PPO teacher** (100-step episodes, 50M steps): the teacher the ICL transformers imitate.
- **15 s PPO teachers** (300-step episodes, 100M steps; `state_rl/README.md`). B (annealed lr) holds the goal at the end
  67-80% per quadrant, A (constant lr) 23-82%. Both reach the goal in 96-100%.
- **OCBench ee-PPO** (`jimmy_ocbench_ppo/README.md`): block-lite, gripper-space actions, 99.6%; 96/96 on fresh seeds.
- **Eval demos**: the 5 s teacher's demonstrations the ICL evaluation draws its context from. Put them in a folder as
  `<split>_ppo.npz` and run
  `python state_icl/pusht_icl.py eval --learner <seed>_best.pt --teachers ppo=ppo:<5 s teacher> --data <folder> --out OUT --splits test_in test_q4`.

## To reproduce

ManiSkill v3.0.1 (commit `a4a4f92`), torch 2.6.0 (CUDA 12.4), transformers 4.46.3, and `state_rl/assets/tip_start_qpos.npz`
(in the repo). The Kaggle notebooks install all of this. Reruns on a different GPU can differ slightly from the numbers above.
Not yet done: nobody has rerun the evaluation from these exact files. The first check should be that the three seeds reproduce
the Q1-Q3 and Q4 numbers above.

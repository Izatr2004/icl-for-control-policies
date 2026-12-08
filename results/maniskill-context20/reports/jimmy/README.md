# ManiSkill ICL from Jimmy’s state PPO demonstrations

The Clifford students learned from rollouts of Jimmy’s frozen numerical PPO teacher on variable-goal Push-T. The students observe 28 goal-hidden state fields and predict seven joint commands. Each trial lasts 300 steps at 20 Hz. A finish requires at least 90% native overlap between the T and the target on the last step.

| 15-second finish rate | No demos | 1 correct | 5 correct | 10 correct | 20 correct | 20 wrong | Goal-visible teacher |
|---|---:|---:|---:|---:|---:|---:|---:|
| New Q1–Q3 goals | 0.0% | 66.0% | 78.6% | 80.7% | 79.0% (455/576) | 0.0% | 92.2% (177/192) |
| Held-out Q4 goals | 0.0% | 10.8% | 13.4% | 10.9% | 13.7% (79/576) | 0.0% | 92.7% (178/192) |

The CSV gives every integer demo count from 0 through 20. Each region has 12 held-out goals and 16 query starts per goal. All three training seeds use those same 192 starts. Each additional demonstration extends the previous prompt, and wrong-goal demonstrations come from a different target in the same quadrant. The CSV includes success at any step, success at the deadline, final distance and the distance gained per additional demonstration. With 20 correct demos the students reached the target in 389/576 Q4 trials and held it through the deadline in 79/576. [Full context curve](distance-by-demo.csv) · [Distance plot](distance-gain.png) · [Per-rollout measurements](../../evaluation/native-fp32/jimmy) · [Teacher scores](teacher.json)

Each student trained for 24,000 updates on 1,440 PPO trajectories from 60 Q1–Q3 goals. Nine separate Q1–Q3 goals were used to select checkpoints by validation action error. The archive includes the teacher, all three selected students, PPO demonstration data, physical starts and a separate endpoint-based behavioral-cloning baseline. [Training configuration](../../models/jimmy/seed-11/config.json) · [Checkpoint hashes and selection](../../models/jimmy/checkpoints.json) · [PPO demonstration data](../../data/jimmy) · [Endpoint baseline results](../../endpoint/jimmy) · [Source teacher](../../../maniskill-branch-ppo/jimmy-reference/reference.pt)

Jimmy’s own three-seed Kaggle study used four demonstrations and reported 86.8% Q1–Q3 and 75.1% Q4 success at the deadline. His evaluation used 128 goals with four starts per goal in each region. The archived report preserves his original training recipe, baselines and evaluation details. [Jimmy’s original report](jimmy-state-rl-RESULTS.md) · [Upstream revision](https://github.com/Izatr2004/icl-for-control-policies/blob/8520ac09d598396ae50e14edd47315dcb103935d/state_icl/RESULTS.md)

## Reproduce the Clifford report

From a clean checkout with the repository’s ManiSkill Python environment installed, run the following commands at the repository root. The report reads the archived rollouts on CPU and verifies the query seeds, start distances and demonstration order.

```bash
archive=results/maniskill-context20
run=runs/maniskill-context20
teacher=maniskill-branch-ppo/jimmy-reference
mkdir -p "$run/data" "$run/evaluation/native-fp32" "runs/$teacher"
cp -a "$archive/data/jimmy" "$run/data/"
cp -a "$archive/evaluation/native-fp32/jimmy" "$run/evaluation/native-fp32/"
cp "results/$teacher/reference.pt" "runs/$teacher/"
bash experiments/maniskill_15s/context_curve/worker.sh report jimmy
```

The regenerated CSV, plot, teacher scores and source hash are written to `runs/maniskill-context20/reports/jimmy/`. [Student training](../../../../experiments/maniskill_15s/context_curve/model_training.py) · [Closed-loop evaluation](../../../../experiments/maniskill_15s/context_curve/evaluate.py)

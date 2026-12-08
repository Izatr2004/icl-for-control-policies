# ManiSkill Push-T ICL

This archive includes Clifford students trained on the OCBench-style script and on Jimmy’s numerical PPO. The PPO report also links to Jimmy’s original Kaggle study. [Direct scripted demonstrations](#direct-scripted-demonstrations) · [Jimmy PPO demonstrations](reports/jimmy/README.md)

## Matched evaluation

Both students received 0, 1, 2, 4 or 8 demonstrations from their own teacher on the same 48 held-out goals and 384 physical query starts. The archive contains 20,736 matched rollouts and 10,368 additional rollouts from repeating the Jimmy student on its original test goals. The protocol records the six frozen checkpoint hashes, the goal locations and the ordering of the demonstrations. [Results](matched-context-0-8/reports/results.md) · [Detailed CSV](matched-context-0-8/reports/by-demo-count.csv) · [Context curve](matched-context-0-8/reports/context-curve.png) · [Protocol](matched-context-0-8/protocol.json) · [Rollout files](matched-context-0-8/rollouts)

From a fresh checkout with the project’s ManiSkill environment installed, run this common setup in Bash at the repository root.

```bash
archive=results/maniskill-context20
run=runs/maniskill-context20
sweep=matched-context-0-8
teacher=maniskill-branch-ppo/jimmy-reference
worker=experiments/maniskill_15s/context_curve/worker.sh
mkdir -p "$run/$sweep" "runs/$teacher"
cp -a "$archive"/{data,direct-script-refit,evaluation,models,reports} "$run/"
cp -a "$archive/$sweep"/{protocol.json,jimmy-demonstrations} "$run/$sweep/"
cp "results/$teacher/reference.pt" "runs/$teacher/"
bash "$worker" matched_context register
```

To rebuild the report on CPU, copy the saved rollout records and run the report generator.

```bash
cp -a "$archive/$sweep/rollouts" "$run/$sweep/"
bash "$worker" matched_context_report
```

To repeat the simulation, use the common setup in a fresh checkout and run `bash "$worker" matched_context schedule`. The scheduler uses the archived teacher demonstrations, runs the frozen students on available GPUs and writes the new report under `runs/maniskill-context20/matched-context-0-8/reports/`.

## Direct scripted demonstrations

The numerical student learns directly from the OCBench-style script’s observations and Panda joint commands. At test time it infers a hidden target from the demonstrations. Each rollout lasts 300 steps at 20 Hz. Success requires at least 90% overlap between the T and its target on the final step.

| Correct demonstrations | 0 | 1 | 5 | 10 | 20 |
|---|---:|---:|---:|---:|---:|
| New Q1–Q3 goals | 0.0% | 25.0% | 30.4% | 30.4% | 32.5% |
| Held-out Q4 goals | 0.0% | 23.8% | 28.1% | 34.5% | 32.6% |

Each cell covers the same 192 physical starts in its goal region, repeated for three training seeds. The previous student finished 21.0% of Q1–Q3 trials and 18.9% of Q4 trials with 20 correct demonstrations. All nonzero counts also have matched wrong-goal trials. The CSV records starting and final distance, progress per demonstration and the change in final distance per additional demonstration between measured counts. [Full report](direct-script-refit/reports/results.md) · [Scores by demonstration count](direct-script-refit/reports/by-demo-count.csv) · [Context curve](direct-script-refit/reports/context-curve.png)

The archive contains the original and additional training demonstrations, validation episodes, held-out support episodes, simulator starts, per-trial measurements and checkpoints. The selection manifest records the SHA-256 digest, training step and action readout of each selected checkpoint. Its paths refer to the working directory under `runs/`. [Registered protocol](direct-script-refit/protocol.json) · [Checkpoint selection](direct-script-refit/selection.json) · [Matched rollout files](direct-script-refit/test) · [Training and evaluation code](../../experiments/maniskill_15s/context_curve)

### Reproduce the report

Run the following commands from the repository root. A fresh checkout can install the pinned ManiSkill and OCBench environments with `bash teachers/setup.sh cu124` and `bash experiments/mujoco_push_t/setup.sh`. The report uses CPU and reads the saved rollouts.

```bash
archive=results/maniskill-context20
run=runs/maniskill-context20
worker=experiments/maniskill_15s/context_curve/worker.sh
mkdir -p "$run"
cp -a "$archive/direct-script-repair" "$archive/direct-script-refit" "$run/"
bash "$worker" refit_test freeze
bash "$worker" refit_test report
```

The checkpoint check also verifies that the previous and retrained demonstration encoders have identical weights. The reconstructed curves and tables are under `runs/maniskill-context20/direct-script-refit/reports/`.

### Repeat the training and closed-loop evaluation

Use a separate fresh checkout with the same environments. These commands start with the previous students, the recorded demonstration data and the registered goal splits. The scheduler trains three seeds, selects checkpoints on Q1–Q3 validation starts, and evaluates all five demonstration counts. It reserves up to four idle GPUs and checks CPU and memory pressure.

```bash
archive=results/maniskill-context20
run=runs/maniskill-context20
mkdir -p "$run/direct-script-refit"
cp -a "$archive/data" "$archive/direct-script-repair" "$run/"
cp -a "$archive/direct-script-refit/data" "$archive/direct-script-refit/starts" \
  "$archive/direct-script-refit/protocol.json" "$run/direct-script-refit/"
bash experiments/maniskill_15s/context_curve/worker.sh refit_run schedule
```

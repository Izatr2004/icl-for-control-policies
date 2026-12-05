# MuJoCo Push-T direct-control snapshot

Each run uses the randomized 15-second task. The controller chooses a tip-relative XY displacement and lift at 10 Hz. A finish requires at least 90% T overlap at the deadline.

## Goal-hidden sim-state transformers

Both students used the same architecture, 72 training goals in Q1–Q3, matched reset seeds, and up to 10,000 optimizer updates. Each training set contains 1,080 attempted episodes and 162,000 executed actions. For the script student, the motion script produced every action label. For the BC student, the frozen behavioral clone produced every label. The students each replanned from nine observed physical measurements every tick. [Script data audit](teacher-icl/datasets/direct-script/audit-4.json) · [BC data audit](teacher-icl/datasets/direct-state-bc-1024/audit-4.json)

The table gives finishes on fresh query starts with two correct demonstrations. Each control condition used the same starts. Both students finished 0/24 in each region with two wrong-goal demonstrations and 0/24 with an empty prompt.

| Demonstration source | Student on new Q1–Q3 goals | Student on held-out Q4 goals | Source with true goal, Q1–Q3 | Source with true goal, Q4 |
|---|---:|---:|---:|---:|
| Script | 5/24 | 3/24 | 21/24 | 22/24 |
| State BC trained on script data | 4/24 | 4/24 | 16/24 | 15/24 |

- The script student's validation-selected checkpoint is update 10,000. [Weights](teacher-icl/student/direct-script/context-motor-chunks/step-10000.pt) · [Dataset](teacher-icl/datasets/direct-script.zip) · [Q1–Q3 evaluation](teacher-icl/student/direct-script/confirmation/fresh-in.json) · [Q4 evaluation](teacher-icl/student/direct-script/confirmation/fresh-q4.json)
- The BC student's validation-selected checkpoint is update 6,000. Its training stage had 648 episodes. [Weights](teacher-icl/student/direct-state-bc-1024/context-motor-chunks/step-6000.pt) · [Dataset](teacher-icl/datasets/direct-state-bc-1024.zip) · [Q1–Q3 evaluation](teacher-icl/student/direct-state-bc-1024/confirmation/fresh-in.json) · [Q4 evaluation](teacher-icl/student/direct-state-bc-1024/confirmation/fresh-q4.json)
- The direct state BC teacher finished 32/40 starts in its independent qualification and 28/40 on a second cohort. Its archive contains the original training demonstrations and their hashes. [Teacher archive](intent-bc/state-bc-1024.zip) · [80-start comparison with the script](intent-bc/independent-80-summary.json)

## Direct PPO teachers

The PPO teachers learn their own motor commands from rewards. Their full-task development set has 12 randomized starts across all four quadrants. Nine finishes qualify a checkpoint for the independent 40-start evaluation.

| Observations | Saved training decisions | Evaluated decisions | Contact | Finished | Run status at capture |
|---|---:|---:|---:|---:|---|
| Sim state | 3,974,400 | 3,974,400 | 11/12 | 0/12 | Training budget exhausted |
| Overhead RGB, proprioception and goal | 2,042,400 | 2,028,000 | 4/12 | 0/12 | Training in progress |

The numbered PPO files are the exact actors used for the evaluations. The camera training checkpoint includes another 14,400 decisions. [Snapshot and checkpoint hashes](ppo-repair/snapshot.json) · [State evaluation](ppo-repair/state-curriculum/development-3974400.json) · [Camera evaluation](ppo-repair/camera-curriculum/development-2028000.json)

## Replay a published transformer

Start at the root of a fresh checkout with the project Python environment and the pinned MuJoCo runtime installed. The archives contain the original `runs/` paths for the demonstration groups and fresh evaluation supports. Use `direct-script` or `direct-state-bc-1024` as the teacher. The command writes new rollouts to the student's `replay/` directory. [Project environment](../../../teachers/setup.sh) · [MuJoCo environment](../../../experiments/mujoco_push_t/setup.sh)

```bash
teacher=direct-script
snapshot=results/mujoco-pusht/direct15/teacher-icl
student=runs/mujoco-pusht/direct15/teacher-icl/student/$teacher
unzip -q "$snapshot/datasets/$teacher.zip"
mkdir -p "$student"
cp -R "$snapshot/student/$teacher/." "$student/"

src=experiments/mujoco_push_t
export PYTHONPATH="experiments:$src:$src/shared_xy:$src/teacher_icl:$src/direct15"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python - "$teacher" <<'PY'
import json
import sys
from direct15.icl_confirmation import evaluate
from direct15.icl_sources import resolve

source = resolve(sys.argv[1])
selection = json.loads((source.student / "confirmation" / "selected.json").read_text())
evaluate(selection, reports=source.student / "replay", source=source)
PY
```

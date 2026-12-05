# MuJoCo Push-T state-BC student repair

The frozen state-BC teacher supplies every expert command. Training goals are in Q1–Q3. Each evaluation query has a randomized physical start and a hidden goal. A finish requires at least 90% T overlap at the 15-second deadline after 150 direct XY/lift decisions.

## Fresh paired goals

Each cell lists finishes with correct / wrong-goal / empty demonstrations on the same 24 starts. The wrong goal comes from the same quadrant. The teacher sees the true goal.

| Student | Q1–Q3 | Q4 |
|---|---:|---:|
| Original direct GPT | 0 / 0 / 0 | 0 / 0 / 0 |
| Primary one-action neural student, selected on validation | 4 / 0 / 0 | 4 / 0 / 0 |
| Frozen demonstration encoder with retrained neural motor | 1 / 0 / 0 | 1 / 0 / 0 |
| Neural motor with parametric contact-position readout | 2 / 0 / 0 | 0 / 0 / 0 |
| Demonstration transformer with separately fitted retrieval motor | 7 / 0 / 0 | 5 / 0 / 0 |

The true-goal teacher finished 16/24 in Q1–Q3 and 15/24 in Q4. The primary selection was `context-motor-chunks/step-6000.pt` with 4/12 validation finishes. Its training stage had 648 trajectories. The other architectures are reported as individual experiments.

Under correct demonstrations the original GPT contacted the T on 0/48 starts. The selected neural student contacted it on 48/48 and reached 90% overlap during 11/48. It estimates the destination from two demonstrations, learns six future motor commands, and chooses a new command from its current observation every 100 ms.

On Q1–Q3 the primary student had 4 correct-only and 0 wrong-only finishes. Against empty demonstrations there were 4 correct-only and 0 empty-only finishes.
On Q4 the primary student had 4 correct-only and 0 wrong-only finishes. Against empty demonstrations there were 4 correct-only and 0 empty-only finishes.

## Original paired test goals

Each cell lists correct / wrong-goal / empty finishes on 12 starts.

| Student | Q1–Q3 | Q4 |
|---|---:|---:|
| Original direct GPT | 0 / 0 / 0 | 0 / 0 / 0 |
| Same GPT with transition-balanced training | 0 / 0 / 0 | 0 / 0 / 0 |
| Clean motor transformer, one action | 1 / 0 / 0 | 1 / 0 / 0 |
| Clean motor transformer, three actions | 2 / 0 / 0 | 0 / 0 / 0 |
| Motor transformer with recovery labels | 1 / 0 / 0 | 1 / 0 / 0 |
| Frozen encoder with retrained neural motor | 1 / 0 / 0 | 0 / 0 / 0 |
| Parametric contact-position readout | 2 / 0 / 0 | 0 / 0 / 0 |
| Transformer encoder with retrieval motor | 3 / 1 / 0 | 4 / 0 / 0 |

The teacher finished 8/12 and 6/12 on these queries.

## Data and verification

The clean set contains 1,080 distinct trajectories and 162,000 executed commands over 72 training goals. The recovery set supplies 20,764 additional expert commands. Its 11,636 student commands are excluded as imitation targets. The teacher finished 112 of the 215 recoveries that were below threshold when it took control.

Changing only the scorer's goal after fixing the physical reset and demonstrations gave 150 identical student observations, commands, and simulator states. [Goal-visibility audit](context-motor-chunks/goal-visibility-audit.json)

## Verified Q4 example

The validation-selected neural student finished this query at 92.0% overlap. The model finished 4/24 Q4 trials with correct demonstrations. Replaying its recorded commands reproduced the original physics trajectory. [15-second replay](confirmation/successful-q4.mp4) · [Recorded observations and actions](confirmation/successful-q4.npz)

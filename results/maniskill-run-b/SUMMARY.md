# Context and final alignment in ManiSkill Push-T

All values describe frozen students. Intervals are paired, pointwise 95% bootstrap intervals. The full-episode clock and the two approach prompts use the same eligible targets in the first table for each region.

Across all assignments, the full 15-second prompt yielded 0 finishes in 4,320 attempts. The historical student's large final-success advantage did not appear here. These three students trained on nudges, so this experiment does not establish why the historical result differed.

## Q1–Q3   /   New targets

### Final success at 20/20

| Student | Trials | Full episode % | Growing % | Fixed % | Full minus growing (pp) | Full minus fixed (pp) |
|---|---:|---:|---:|---:|---:|---:|
| State PPO · Run B | 720 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.14 [0.00, 0.56] | 0.00 [0.00, 0.00] | -0.14 [-0.56, 0.00] |
| Camera PPO | 720 | 0.00 [0.00, 0.00] | 0.28 [0.00, 0.83] | 0.56 [0.00, 1.25] | -0.28 [-0.83, 0.00] | -0.56 [-1.25, 0.00] |
| Direct script | 720 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |

For the state PPO student, the full episode reduced the final XY gap by 4.32 [0.94, 7.74] cm relative to the growing prompt.

### Outcomes and gains at maximum context

| Student | Context | Trials | Reach % | Finish % | XY cm | Reach gain pp | Finish gain pp | XY reduction cm |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| State PPO · Run B | Full 15 seconds · all | 720 | 1.81 [0.28, 4.59] | 0.00 [0.00, 0.00] | 10.75 [8.40, 13.26] | 0.42 [-1.53, 3.06] | -0.14 [-0.56, 0.00] | 4.67 [2.27, 6.91] |
| State PPO · Run B | Full 15 seconds · aligned | 720 | 1.81 [0.28, 4.59] | 0.00 [0.00, 0.00] | 10.75 [8.40, 13.26] | 0.42 [-1.53, 3.06] | -0.14 [-0.56, 0.00] | 4.67 [2.27, 6.91] |
| State PPO · Run B | Growing prefix | 720 | 3.06 [0.00, 9.44] | 0.00 [0.00, 0.00] | 15.07 [12.20, 17.84] | 1.67 [-1.67, 7.64] | -0.14 [-0.56, 0.00] | 0.34 [-2.70, 3.66] |
| State PPO · Run B | Fixed 12 pairs | 720 | 2.50 [0.00, 7.36] | 0.14 [0.00, 0.56] | 13.43 [10.95, 16.27] | 1.11 [-1.67, 5.83] | 0.00 [-0.56, 0.56] | 1.98 [-1.11, 4.52] |
| State PPO · Run B | Nudges | 720 | 7.08 [1.67, 14.86] | 1.53 [0.00, 4.44] | 6.09 [4.79, 7.42] | 6.25 [0.97, 13.33] | 1.39 [0.00, 4.17] | 9.25 [7.15, 11.17] |
| Camera PPO | Full 15 seconds · all | 720 | 0.69 [0.00, 2.23] | 0.00 [0.00, 0.00] | 15.39 [12.35, 18.51] | 0.42 [-1.11, 2.22] | 0.00 [0.00, 0.00] | 0.92 [-3.28, 5.02] |
| Camera PPO | Full 15 seconds · aligned | 720 | 0.69 [0.00, 2.23] | 0.00 [0.00, 0.00] | 15.39 [12.35, 18.51] | 0.42 [-1.11, 2.22] | 0.00 [0.00, 0.00] | 0.92 [-3.28, 5.02] |
| Camera PPO | Growing prefix | 720 | 0.56 [0.00, 2.08] | 0.28 [0.00, 0.83] | 14.29 [11.29, 17.64] | 0.28 [-1.11, 1.81] | 0.28 [0.00, 0.83] | 2.02 [-1.86, 5.48] |
| Camera PPO | Fixed 12 pairs | 720 | 0.56 [0.00, 1.25] | 0.56 [0.00, 1.25] | 13.77 [10.98, 16.89] | 0.28 [-0.83, 1.25] | 0.56 [0.00, 1.25] | 2.54 [-0.97, 5.61] |
| Camera PPO | Nudges | 720 | 1.81 [0.14, 4.44] | 0.42 [0.00, 1.25] | 11.32 [8.94, 13.72] | 1.67 [0.00, 4.44] | 0.42 [0.00, 1.25] | 4.87 [2.51, 7.46] |
| Direct script | Full 15 seconds · all | 720 | 0.14 [0.00, 0.56] | 0.00 [0.00, 0.00] | 19.64 [18.37, 20.80] | 0.14 [0.00, 0.56] | 0.00 [0.00, 0.00] | 1.39 [0.11, 2.78] |
| Direct script | Full 15 seconds · aligned | 720 | 0.14 [0.00, 0.56] | 0.00 [0.00, 0.00] | 19.64 [18.37, 20.80] | 0.14 [0.00, 0.56] | 0.00 [0.00, 0.00] | 1.39 [0.11, 2.78] |
| Direct script | Growing prefix | 720 | 0.14 [0.00, 0.56] | 0.00 [0.00, 0.00] | 18.54 [16.69, 20.34] | 0.14 [0.00, 0.56] | 0.00 [0.00, 0.00] | 2.49 [-0.04, 4.85] |
| Direct script | Fixed 12 pairs | 720 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 18.12 [17.23, 19.13] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 2.91 [1.59, 4.34] |
| Direct script | Nudges | 720 | 0.14 [0.00, 0.56] | 0.00 [0.00, 0.00] | 17.21 [16.31, 18.08] | -0.28 [-0.83, 0.28] | 0.00 [0.00, 0.00] | 4.24 [2.78, 6.41] |

## Q4   /   Held-out targets

### Final success at 20/20

| Student | Trials | Full episode % | Growing % | Fixed % | Full minus growing (pp) | Full minus fixed (pp) |
|---|---:|---:|---:|---:|---:|---:|
| State PPO · Run B | 660 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| Camera PPO | 660 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| Direct script | 660 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |

For the state PPO student, the full episode reduced the final XY gap by 4.88 [1.52, 8.78] cm relative to the growing prompt.

### Outcomes and gains at maximum context

| Student | Context | Trials | Reach % | Finish % | XY cm | Reach gain pp | Finish gain pp | XY reduction cm |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| State PPO · Run B | Full 15 seconds · all | 720 | 0.56 [0.00, 1.94] | 0.00 [0.00, 0.00] | 12.02 [10.19, 13.98] | 0.28 [-0.83, 1.81] | 0.00 [0.00, 0.00] | 7.35 [5.39, 9.67] |
| State PPO · Run B | Full 15 seconds · aligned | 660 | 0.61 [0.00, 2.12] | 0.00 [0.00, 0.00] | 12.02 [10.02, 14.20] | 0.30 [-0.91, 2.00] | 0.00 [0.00, 0.00] | 7.49 [5.34, 9.99] |
| State PPO · Run B | Growing prefix | 660 | 0.45 [0.00, 1.33] | 0.00 [0.00, 0.00] | 16.91 [13.76, 20.85] | 0.15 [-0.83, 1.00] | 0.00 [0.00, 0.00] | 2.60 [-2.17, 6.40] |
| State PPO · Run B | Fixed 12 pairs | 660 | 0.15 [0.00, 0.83] | 0.00 [0.00, 0.00] | 13.63 [11.33, 16.03] | -0.15 [-1.11, 0.42] | 0.00 [0.00, 0.00] | 5.88 [3.15, 8.03] |
| State PPO · Run B | Nudges | 720 | 0.97 [0.00, 2.22] | 0.00 [0.00, 0.00] | 8.06 [6.85, 9.19] | 0.28 [-1.11, 1.67] | 0.00 [0.00, 0.00] | 10.58 [7.96, 13.51] |
| Camera PPO | Full 15 seconds · all | 720 | 0.14 [0.00, 0.83] | 0.00 [0.00, 0.00] | 20.89 [17.95, 24.16] | 0.00 [-0.56, 0.56] | 0.00 [0.00, 0.00] | -1.60 [-4.70, 1.40] |
| Camera PPO | Full 15 seconds · aligned | 660 | 0.15 [0.00, 0.83] | 0.00 [0.00, 0.00] | 21.56 [18.55, 24.90] | 0.00 [-0.61, 0.61] | 0.00 [0.00, 0.00] | -2.04 [-5.21, 1.09] |
| Camera PPO | Growing prefix | 660 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 19.27 [16.94, 21.88] | -0.15 [-0.74, 0.00] | 0.00 [0.00, 0.00] | 0.25 [-2.04, 2.76] |
| Camera PPO | Fixed 12 pairs | 660 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 19.33 [16.55, 22.05] | -0.15 [-0.74, 0.00] | 0.00 [0.00, 0.00] | 0.19 [-2.02, 2.71] |
| Camera PPO | Nudges | 720 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 14.25 [12.55, 15.90] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 4.60 [3.22, 6.22] |
| Direct script | Full 15 seconds · all | 720 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 20.49 [19.30, 21.75] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 3.08 [1.06, 4.74] |
| Direct script | Full 15 seconds · aligned | 660 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 20.62 [19.42, 21.90] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 3.06 [0.98, 4.80] |
| Direct script | Growing prefix | 660 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 24.27 [22.38, 26.08] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | -0.60 [-2.39, 0.96] |
| Direct script | Fixed 12 pairs | 660 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 20.95 [19.47, 22.26] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 2.73 [1.29, 4.14] |
| Direct script | Nudges | 720 | 0.14 [0.00, 0.83] | 0.14 [0.00, 0.83] | 19.43 [18.10, 20.72] | 0.14 [0.00, 0.83] | 0.14 [0.00, 0.83] | 3.84 [2.05, 5.61] |

The final XY gap can shrink without meeting the overlap threshold. A zero count gives a degenerate empirical bootstrap interval and leaves uncertainty about the population rate. Only three training seeds and one support trajectory per target were observed.

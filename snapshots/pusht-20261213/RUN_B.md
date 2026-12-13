# Jimmy’s 15-second state PPO on a new cluster

The goal is to measure how much additional context helps each of three independently trained ManiSkill Push-T transformers. Jimmy’s original 15-second annealed PPO, checkpoint 631, replaces the old state teacher for this follow-up. The other two students learn respectively from the local single-camera PPO and the direct synthetic script. The original release and its scores remain separate.

## Launch

Use **one** of these ways to get the files onto a Linux machine. Work in a fresh directory with persistent storage. Run commands from the project root.

* **Private transfer.** Extract `jimmy-run-b.tar.gz` and enter `jimmy-run-b/`. It contains the original checkpoint, the launcher, the experiment code and the selected frozen comparison inputs. Keep the archive private.
* **GitHub.** Use the active branch. Download Jimmy’s private `teacher_15s_B_anneal_ckpt631.pt` to `~/Downloads/` on the machine, or set `RUN_B_TEACHER` to its path. The launcher obtains the comparison inputs from the public snapshot and checks every file against its SHA-256.

```bash
git clone --depth 1 --branch izat/maniskill-push-t https://github.com/Izatr2004/icl-for-control-policies.git icl-run-b
cd icl-run-b
```

Inside the GPU allocation, one command handles setup, collection, training, both evaluations and the reports.

```bash
bash run_jimmy.sh
```

Use NVIDIA hardware with native BF16, CUDA 12.4 driver support, GPU PhysX and NVIDIA Vulkan graphics for the camera trials. The first setup needs Python 3 with venv, Git, flock and network access to fetch the pinned environment. The GitHub route also needs curl and zstd. If compute nodes lack internet, run `bash run_jimmy.sh --prepare-only` once on a connected login node using the same filesystem. This also verifies the teacher on 480 saved query starts, checks all three transformer initializations and audits the saved comparison trials on CPU.

The default uses one assigned GPU. On hosts with several visible devices, use the scheduler’s `CUDA_VISIBLE_DEVICES` or set it to the IDs assigned to the job. With three assigned GPUs on one node, `bash run_jimmy.sh --gpus 3` runs the seeds concurrently. Two GPUs also work. Each worker runs one job at a time and limits OpenMP and BLAS to one thread. Keep one launcher per checkout. For Slurm, from the project root submit `sbatch snapshots/pusht-20261213/run_b.sbatch` with any required local account, partition and time options.

Reissue the same command after interruption. Collection skips saved groups, training checkpoints every 250 updates, and evaluation keeps completed conditions. Check `runs/maniskill-fair-curve20/models/jimmy-15s-b/seed-*/progress.json` for per-seed speed and remaining training seconds. To rebuild the final figures after all conditions have finished, run `bash run_jimmy.sh --report-only`.

## What stays matched

* **Teacher identity.** The private SHA-256 is `3738a56bf659fd79883ce624bf9933e8e6911e569123f19a2a9df949fb9870bb`. The launcher checks the exact file, then stores a frozen copy and receipt in `runs/maniskill-fair-curve20/jimmy-15s-b/`. The release’s five-second weights serve as a rejection check. No old state labels, ICL students or locally reproduced PPO weights enter this training.
* **Training.** Collect once on the new machine and reuse the bank for seeds 11, 29 and 47. Each arm uses 60 Q1–Q3 training goals, 1,440 independent 300-step query episodes and 2,400 one-second support clips. Each clip supplies 12 observation/action pairs. The 12-layer, width-256, eight-head transformer trains for 24,000 AdamW updates per seed with the same initialization of shared parameters and balanced context schedule. The camera student has a CNN for goal-masked RGB and robot state. Numerical students see 28 fields with the explicit goal removed.
* **Paired queries.** Each seed gets the same 12 new Q1–Q3 targets and 12 held-out Q4 targets, each with 20 physical starts. Students act for 15 seconds at 20 Hz. Reach counts any step with at least 90% overlap. Finish checks step 300. Final distance is the XY center gap in centimeters.
* **Standardized nudges.** Evaluate 0, 1, 2, …, 20 separate one-second clips on the same far-to-near waypoint curves, plus wrong-target checks at 1, 10 and 20. The teacher controls the motion after each reset. More clips also reveal closer starting points.
* **Continuous demonstration.** Reveal 0, 5, 10, …, 100% of a **single** approach through first alignment. Compare a growing prefix with a fixed 12-pair resampling. The archived support resets stay fixed. Teachers can take different paths. An approach with no visible first hit before the last action is excluded from every arm’s prefix comparisons, including the zero-context baseline. The report records the eligible target counts. At 20/20 the growing prompt must match the independent complete-prompt replay.
* **Frozen controls.** Reuse all 288 standardized camera and script conditions. From the release the continuous runs retain 54 camera and 100 script conditions. The launcher computes the other 246 camera, 200 script and 300 new state conditions. It verifies model hashes, paired resets and prompt boundaries. Earlier full-demo students and separate FP32 notebook runs are outside this comparison.

## Outputs

Under `runs/maniskill-fair-curve20/jimmy-15s-b/` the launcher first writes `report/maniskill_icl_figures.pdf` and `report/maniskill_icl_results.zip`. The final **`standardized_and_continuous.zip`** contains those standardized results, both sets of graphs and the continuous tables. Read `continuous/gains_vs_zero.csv` for paired changes in reach and finish in percentage points and reductions in distance in centimeters. All three use positive values for improvements. The intervals are pointwise paired bootstrap intervals. `continuous/metrics.csv` contains absolute scores. `continuous/paired_sources.csv` compares sources on the same eligible starts. Reports contain no model weights.

The [original snapshot](README.md) lists the preserved five-second state teacher results, original notebooks and separate release recovery instructions.

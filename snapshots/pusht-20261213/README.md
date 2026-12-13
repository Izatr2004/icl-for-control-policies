# Push-T experiment handoff · December 13, 2026 UTC

**For the new 15-second state PPO comparison, use [Run B instructions](RUN_B.md) and the current branch.** This page documents the original release with Jimmy’s five-second teacher. It remains reproducible separately.

The three archived matched students have finished training at all three seeds. All 432 files from the standardized nudge experiment are complete. The continuous experiment has **559 of 1,266 files**. A cluster can run just the 707 missing conditions using the frozen models and the recorded physical starts.

[Standardized figures](../../results/maniskill-fair-curve20/report/maniskill_icl_figures.pdf) · [All nudge counts](../../results/maniskill-fair-curve20/report/student_metrics.csv) · [Continuous figures, interim](../../results/maniskill-continuous-approach/interim/interim_continuous_demo.pdf) · [Continuous progress](../../results/maniskill-continuous-approach/README.md) · [GitHub Release](https://github.com/Izatr2004/icl-for-control-policies/releases/tag/izat-pusht-20261213)

## Move to another cluster

Use a shared Linux project directory visible from the login and compute nodes. For setup use Git, Python 3.10 or newer, curl, zstd and uv. The experiment uses Python 3.11. Run these commands from a host with download access. The release tag pins the code and file manifest together.

```bash
git clone --depth 1 --single-branch --branch izat-pusht-20261213 https://github.com/Izatr2004/icl-for-control-policies.git pusht-snapshot
cd pusht-snapshot
snapshot=snapshots/pusht-20261213
bash "$snapshot/setup.sh"
python3 "$snapshot/restore.py" evaluation
worker=experiments/maniskill_15s/context_curve/worker.sh
bash "$worker" cluster_run validate
bash "$worker" cluster_run continuous --dry-run
```

The evaluation bundle downloads **571 MiB** and extracts to about **1.9 GiB**. Leave extra space for the repository, dependencies, caches and new outputs. The CPU validation loads 12 student models, confirms the matched training configurations, checks the selected demonstrations and audits existing trial records. An unchanged snapshot reports 15 unfinished source, seed and region combinations.

### Run on one allocated GPU

The native evaluator uses CUDA 12.4 PyTorch, BF16 inference, CUDA graphs and GPU PhysX. Use one allocated NVIDIA GPU with native BF16 per worker. The camera task also needs working NVIDIA Vulkan rendering. If the cluster uses containers, expose the graphics driver libraries and Vulkan ICD as well as CUDA. Run the following from the repository root inside the allocation. The worker inherits the scheduler’s visible GPU and limits BLAS and OpenMP threads to one.

```bash
worker=experiments/maniskill_15s/context_curve/worker.sh
bash "$worker" cluster_run continuous
bash "$worker" cluster_run report
```

The first command skips completed panels and batches. A partially completed batch can be simulated again, but its saved conditions are preserved. Results are written one condition at a time by atomic rename. Run the same command again after preemption. To work on just one source, add `--source camera`, `--source jimmy`, `--source script` or `--source historical` to `continuous`. The final report requires all four sources.

### Run on Slurm

Submit [continuous.sbatch](continuous.sbatch) **instead of the single-worker command**. The example has six zero-based array tasks with at most three active at once, one GPU and two CPUs per task. Adjust the partition, account, time and GPU type for your cluster. Every task needs the same shared files. A fixed mapping assigns each panel to one shard, so task restarts never renumber unfinished work.

```bash
sbatch snapshots/pusht-20261213/continuous.sbatch
```

Check progress at any time. Run the report command once after the array succeeds.

```bash
worker=experiments/maniskill_15s/context_curve/worker.sh
bash "$worker" cluster_run status
bash "$worker" cluster_run report
```

The report command checks completeness and model hashes before writing `runs/maniskill-continuous-approach/report/continuous_demo_results.pdf`, CSVs, paired NPZ data and a ZIP. The archived ZIP at that path initially contains the interim report. Original figures and trials remain under `results/` in Git. Use one writer per panel. Do not launch the Clifford-specific `fair_run`, `approach_run` or GPU watchdogs alongside the cluster workers.

## What is being compared

The question is whether context improves the **closed-loop performance of a frozen student** on a new goal. The teachers can see the goal. The student must infer it from demonstrations, then control a fresh query from the initial state for 300 ticks at 20 Hz. The query never resumes the physical state at the end of a demonstration.

| Source ID | Demonstrations | Student observation |
|---|---|---|
| `jimmy` | Jimmy’s original 50M-transition numerical-state PPO, trained with a five-second deadline | 28 simulation fields after removing the three goal coordinates |
| `camera` | Clifford’s selected single-camera PPO, 15-second precision checkpoint `fifteen-cycle-13-scale-0.25.pt` | 21 robot fields plus goal-hidden 64 × 64 RGB through a CNN |
| `script` | Synthetic OC-Bench-style closed-loop controller with fresh physics feedback every tick | Same 28 simulation fields as `jimmy` |

Each source trains its own transformer directly from that source’s actions. There is no intermediate BC teacher or mixing across sources. The script is synthetic and has no validation against human recordings. The camera CNN replaces the linear state projection. Teachers differ in observation modality, training history and native success. These data support a comparison of the three student pipelines under matched budgets. They cannot isolate a causal effect of PPO versus scripting or of vision alone.

**Teacher provenance matters.** The state teacher is `runs/maniskill-branch-ppo/jimmy-reference/reference.pt`. The camera checkpoint lives under `runs/maniskill-neil-camera-repair/action-diagnostic/`. The [training and evaluation record](../../results/maniskill-fair-curve20/report/protocol_and_training.json) includes their SHA-256 values. The camera goal-mask audit changed the visible marker at a median of 157 pixels across 60 starts and found zero maximum channel difference in the hidden observation. Neil’s two-camera Branch85 and Jimmy’s 15-second Run B are separate experiments. No Run B result is claimed here.

### Matched training budget

- ManiSkill `PushTVarGoal15s-v1` uses a Panda stick, seven native `pd_joint_delta_pos` actions, randomized arm and T starts, randomized goal position, and fixed goal orientation. Camera data use the companion RGB environment. The student target is hidden in both support and query observations.
- For each source there are 60 Q1–Q3 training goals, 24 independent 300-step query episodes per goal, and two curves of 20 one-second support clips per goal. This gives 1,440 query episodes, 432,000 query steps, 2,400 clips and 28,800 retained observation/action pairs per source. Nine validation goals are separate.
- Each student is a 12-layer GPT-2-style transformer initialized from scratch, width 256, eight heads, positional capacity 1,024. Each support observation and action occupies one token apiece. Twenty clips use 480 support tokens. The next query observation supplies one more token. The cached support stays fixed as the current query observation changes.
- Seeds 11, 29 and 47 share the initialization of common parameters and the context-count schedule across sources. Training uses 24,000 AdamW updates, 16 prompts per update, 16 independently masked query labels per prompt, native action MSE, no weight decay, 600 warmup steps to 0.0001 and cosine decay to 0.00001. Every evaluation uses `final.pt` at update 24,000. Validation loss is a diagnostic.
- Test goals are 12 new Q1–Q3 positions (`id`) and 12 Q4 positions (`q4`). Q4 is held out from student training. Teacher development included Q4. For each target all sources, seeds and context sizes use the same 20 independent physical query starts.

### Experiment A · Separate one-second nudges

Each evaluation target has a random curved path partitioned into 20 equal arc-length intervals. Place the T at the midpoint of each interval, ordered far to near, and independently run each teacher for 20 ticks. Retain 12 observation/action pairs from each nudge. Count k shows the first k clips, including every integer 0–20. More context also places a visible T closer to the target. The wrong-target controls use another goal from the same quadrant at counts 1, 10 and 20.

Each source, seed, region and condition produces one file covering 240 attempts. The 432 files include 90,720 correct-context or baseline attempts and 12,960 wrong-target attempts. **Reach** counts any step with at least 90% T overlap. **Finish** requires that overlap at tick 300. Final center distance in cm ignores yaw. A smaller distance can coincide with poor alignment.

| Region | Source | Teacher reach / finish | Student reach / finish at 20 | Mean distance from 0 to 20 nudges |
|---|---|---:|---:|---:|
| Q1–Q3 | State PPO | 96.2% / 91.7% | 5.3% / 0.6% | 14.5 → 6.2 cm |
| Q1–Q3 | Camera PPO | 47.1% / 37.9% | 1.8% / 0.4% | 16.2 → 11.3 cm |
| Q1–Q3 | Script | 92.9% / 92.1% | 0.1% / 0.0% | 21.5 → 17.2 cm |
| Q4 | State PPO | 95.4% / 93.3% | 0.4% / 0.0% | 20.2 → 11.4 cm |
| Q4 | Camera PPO | 48.3% / 41.2% | 0.0% / 0.0% | 18.9 → 14.3 cm |
| Q4 | Script | 89.2% / 89.2% | 0.1% / 0.1% | 23.3 → 19.4 cm |

The strongest effect was the numerical student’s distance reduction. The low native finish rates limit any claim of successful task learning. See [matched scores with pointwise intervals](../../results/maniskill-fair-curve20/report/student_metrics.csv), [teacher references](../../results/maniskill-fair-curve20/report/teacher_reference.csv), [paired comparisons](../../results/maniskill-fair-curve20/report/paired_source_differences.csv) and [waypoint geometry](../../results/maniskill-fair-curve20/report/evaluation_curves.png). The report uses 2,000 paired resamples over target curves and model seeds.

### Experiment B · Reveal one continuous approach

This test reuses the same nine students trained on nudges. It changes the prompt distribution at inference. At each target, all three teachers start from a shared reset and follow their own policies. Their actions, trajectories and first-hit times can differ. We select the first reset in deterministic order on which all three teachers reach 90% overlap with a visible next observation before the final step. There were 12 candidates per target plus 60 extra for one target. All 24 targets have a [saved selection](../../results/maniskill-continuous-approach/selected.json). Only the demonstrations were screened. The query starts are unchanged.

| Series | Meaning of k |
|---|---|
| Growing prefix | At k=0 show no demonstration. At k=1…20 show the reset and the first k sampled pairs up to `floor(k × first_hit / 20)`. At 20/20 the student sees 21 pairs from one approach. |
| Fixed length | Use the same time cutoff and resample the visible segment to 12 pairs, including both endpoints. Very short segments may repeat observations. |
| Independent complete replay | Reconstruct the full first-hit approach separately. Its prompt digest must equal `prefix-20`. The two physics rollouts may diverge. |
| Original episode | Sample 12 pairs over all 15 seconds, including behavior after initial alignment. Earlier students often saw repeated aligned poses. |
| Other controls | First, first-hit or last observations with zero actions, once or repeated 12 times, plus the original episode with zeroed actions. |

The earlier `historical` student was trained on full demonstrations from Jimmy’s original PPO. Its test set is separate, with 24 goals and eight query starts per region. Its clock series progressively reveals the original 12 samples over 15 seconds. First-hit comparisons use the subset with a visible alignment. The full-episode series also includes the original assignments with teacher failures. Keep the two denominators separate.

**Why the earlier one-demo spike matters.** In the saved historical Q1–Q3 aligned subset, the original full episode led to 391/561 finishes (69.7%). The independently replayed approach ending at first alignment led to 2/561 (0.4%). The full episode included a median of ten aligned samples out of twelve. Prompt timing and repeated aligned poses are plausible explanations. The current evidence does not isolate their individual effects. In 2,265 CPU checks, incremental and whole-prompt first actions differed by at most 5.96 × 10⁻⁷. Matching prompt hashes also do not guarantee identical physics outcomes.

| Frozen student | Saved / planned | Coverage at snapshot |
|---|---:|---|
| State PPO | 100 / 300 | Seed 11 complete in both regions |
| Camera PPO | 54 / 300 | Seed 11 has 21 conditions per region. Seed 29 has nine in Q1–Q3 and three in Q4. |
| Script | 100 / 300 | Seed 11 complete in both regions |
| Historical state PPO | 305 / 366 | All Q1–Q3 seeds. Q4 seeds 11 and 29. |

The interim PDF shows the historical analysis on pages 1–4 and the common matched seed-11 preview on page 5. The matched comparison still needs 646 files. Another 61 belong to the historical control. The first three rows each have 50 conditions per seed and region. The historical student has 61. See [trial files](../../results/maniskill-continuous-approach/evaluation), [interim methods](../../results/maniskill-continuous-approach/interim/README.txt) and [paired model and reset checks](../../results/maniskill-continuous-approach/interim/replay_checks.csv). The interim analysis uses 3,000 paired resamples. Wait for all seeds before interpreting the three-way curves.

## Reproduction options and archive layout

The [archive index](assets.json) gives sizes and SHA-256 for each part. [SHA256SUMS](SHA256SUMS) is compatible with `sha256sum -c`. [files.tsv.gz](files.tsv.gz) records the group, SHA-256, byte size and repository-relative path for every restored file. The restore tool checks the compressed files and each extracted file. It refuses to replace a local file with different contents. Use a fresh checkout for a separate study. Completing the report changes generated files under `runs/`, so perform byte-for-byte validation before regenerating reports.

| Release group | Use |
|---|---|
| `evaluation` | Default. Nine final models, three historical models, both learned teacher checkpoints, all evaluation inputs, candidate and selected continuous demos, paired starts, existing trial files and archived reports |
| `training` | Matched training and validation clips, full query banks, original Jimmy training data and the direct script’s GPU-feedback bank |
| `optimizer` | Nine completed 24,000-update AdamW states and generator states. Leave these out of fresh training. |
| `historical` | Earlier whole-demonstration, direct script, BC and diagnostic work under `runs/maniskill-context20`. Combine with `evaluation training` for the full earlier study. |
| `notebooks` | Prepared Colab notebooks and their input ZIPs. The [three-source notebook](notebooks/PushT_Jimmy_Camera_Script.ipynb) expects its files together in the named My Drive folder. Keep its separate T4 FP32 series isolated from BF16 results. |
| `run-b-recipe` | Historical 15-second reproduction recipe and [notebook](notebooks/PushT_RunB_15s.ipynb). Jimmy shared the original checkpoint privately after this release. Use [the new launcher](RUN_B.md) for it. |
| `legacy` and `pilot-data` | Earlier local state PPO, BC, ICL pilots, simulated data, metrics and videos |
| `mujoco` | Independent MuJoCo experiments. Use the [MuJoCo setup](../../experiments/mujoco_push_t/README.md) for their dependencies. |

The full release covers 34,702 files in 26 parts, about 9.86 GiB compressed and 28.85 GiB extracted. `python3 snapshots/pusht-20261213/restore.py --list` prints the exact breakdown. Download only the groups you need. Use `all` to restore all published groups before starting work. For compute nodes without internet, run setup and restore on the shared filesystem first. Alternatively transfer the release parts and pass `--offline --cache /path/to/parts`.

### Recalculate results without retraining

The commands below run on CPU after restore. The last one checks the earlier student’s cached first action against a single packed prompt.

```bash
worker=experiments/maniskill_15s/context_curve/worker.sh
bash "$worker" fair_report
bash "$worker" approach_report --interim
bash "$worker" approach_parity
```

The interim command is for the provided incomplete snapshot. It rewrites the interim ZIP. Use `cluster_run report` once the full evaluation finishes.

### Repeat all trials or retrain on the same examples

Use a new checkout and run setup as above. Choose one of these commands **in place of** the default restore command.

```bash
# Restore frozen models and inputs, leaving the two evaluation directories empty
python3 snapshots/pusht-20261213/restore.py --mode rerun

# Or restore the original examples and omit the matched models as well
python3 snapshots/pusht-20261213/restore.py --mode retrain
```

For either choice, run the standardized evaluation before the continuous test. The latter audits its reset hashes against the standardized zero-context trials. In a single GPU allocation, the following loop trains only missing matched models. It reuses completed evaluation files if interrupted. For parallel work assign distinct source and seed combinations to separate allocations and generate the reports only after every combination completes.

```bash
set -e
worker=experiments/maniskill_15s/context_curve/worker.sh
for source in jimmy camera script
do
  for seed in 11 29 47
  do
    if [ ! -f "runs/maniskill-fair-curve20/models/$source/seed-$seed/final.pt" ]
    then
      bash "$worker" fair_train "$source" "$seed"
    fi
    bash "$worker" fair_eval "$source" "$seed" 0 1
  done
done
bash "$worker" fair_report
bash "$worker" cluster_run continuous
bash "$worker" cluster_run report
```

The saved training banks are sufficient for this loop. To regenerate synthetic demonstrations from scratch, also run `bash experiments/mujoco_push_t/setup.sh` for the OC-Bench primitive and Shapely. Keep the same fixed starts, goal definitions and support selection for comparisons to the published curves. The optional Run B source checker uses `git show` against [Jimmy’s pinned commit](https://github.com/Izatr2004/icl-for-control-policies/commit/161d2955ab8a7434942a91355829a723d265429f). Fetch that commit separately in a shallow clone if working on this track.

### Where to look in the code

- [Goal sampler and physical design](../../experiments/maniskill_15s/context_curve/fair_design.py), [matched collectors](../../experiments/maniskill_15s/context_curve/fair_data.py), [script controller](../../experiments/maniskill_15s/ocbench_script.py) and [camera goal masking](../../experiments/maniskill_15s/context_curve/collect.py).
- [Matched training](../../experiments/maniskill_15s/context_curve/fair_train.py), [packed query architecture](../../experiments/maniskill_15s/context_curve/model_training.py), [nudge evaluation](../../experiments/maniskill_15s/context_curve/fair_eval.py) and [standardized analysis](../../experiments/maniskill_15s/context_curve/fair_report.py).
- [Continuous reset selection](../../experiments/maniskill_15s/context_curve/approach_data.py), [prefix timing and simulator rollouts](../../experiments/maniskill_15s/context_curve/approach_eval.py), [paired analysis](../../experiments/maniskill_15s/context_curve/approach_report.py) and [cluster launcher](../../experiments/maniskill_15s/context_curve/cluster_run.py).

The tracked `results/` directories are the archived record. Release groups reconstruct the relative `runs/` and `data/` paths consumed by the code. A copy of the software environment is specified by [requirements-cu124.txt](requirements-cu124.txt) and the pinned ManiSkill revision in [setup.sh](setup.sh). The release excludes virtual environments, local machine logs and locks, automatic job requests, private Drive originals and the older branch and camera PPO checkpoint archives. The exact two PPO teachers used in the matched experiment are included.

The older pilot scripts in `.local/` include process control and GPU selection specific to their original machine. The snapshot launcher does not call them. For a pre-transfer audit, run `python3 snapshots/pusht-20261213/restore.py --verify evaluation` immediately after restore.

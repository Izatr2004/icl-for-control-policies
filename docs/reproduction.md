# Reproduction guide

There are two independent reproduction paths. The public CPU analysis recomputes the released statistics from sufficient target-level totals. The GPU path generates new closed-loop trajectories and trains nine students. Keep the original results read-only and use a dedicated checkout for GPU experiments.

## 1. Recompute published results

Use Python 3.11 on Linux or macOS. Record `git rev-parse HEAD` with your results. To reproduce a particular revision later, check out that commit.

```bash
git clone --branch izat/maniskill-push-t --single-branch --depth 1 \
  https://github.com/Izatr2004/icl-for-control-policies.git
cd icl-for-control-policies
python3.11 -m venv .venv-analysis
source .venv-analysis/bin/activate
python -m pip install -r experiments/maniskill_15s/standardized/requirements-analysis.txt
python -m unittest discover -s tests -v
python experiments/maniskill_15s/standardized/analysis.py --plots
```

The tests verify the compressed input checksum, model coverage, prompt mapping, repeated conditions, target eligibility, denominators, bootstrap estimates and paired gains against the versioned CSVs. The report writes `metrics.csv`, `full_minus_approach.csv`, PNGs and `standardized.pdf` to `runs/standardized/analysis/`. PDF metadata, fonts and numerical roundoff can vary across platforms. The tables are the numerical reference.

The [manifest](../results/standardized/manifest.json) records the exact release scope. The interim report pairs seed 11 across all three students and separately summarizes the state-only continuous curves across three seeds. The complete analysis accepts only a balanced set of nine checkpoints and both test regions. The [data dictionary](../results/standardized/README.md) describes the masks and units.

## 2. Retrain and simulate

### Requirements

Use Linux with Git, Python 3.11, uv, curl, zstd and flock, an allocated NVIDIA GPU with native BF16 support, and an NVIDIA Vulkan driver available to SAPIEN. The reported follow-up used RTX 5090 GPUs, PyTorch 2.7.0+cu128, Transformers 4.49.0, SAPIEN 3.0.3 and ManiSkill revision `a4a4f9272ad64b1564035874b605ceb687b63ed8`. The [GPU environment](../experiments/maniskill_15s/standardized/requirements-cu128.txt) pins the package versions. Use a separate environment for the older CUDA 12.4 snapshot.

The original 15-second state teacher checkpoint 631 is private. Set `RUN_B_TEACHER` to an authorized local copy. Its [identity check](../experiments/maniskill_15s/context_curve/jimmy_15s_teacher.py) rejects the older five-second teacher. The [public snapshot](https://github.com/Izatr2004/icl-for-control-policies/releases/tag/izat-pusht-20261213) supplies the evaluation design, camera and script inputs, and archived comparison models. The launcher restores the required files using SHA-256 checks. Allow space for the full training banks, simulator environment and checkpoints.

### Commands

Run from the repository root. Setup and preparation require network access. The example assumes device 0 is allocated to this job. If a scheduler provides one visible GPU, keep its assignment.

```bash
export RUN_B_TEACHER=/absolute/path/to/teacher_15s_B_anneal_ckpt631.pt
bash run_standardized.sh setup
bash run_standardized.sh prepare
CUDA_VISIBLE_DEVICES=0 bash run_standardized.sh run
```

The launcher restores fixed inputs, verifies the teacher and collects Run B labels at the archived starts. It uses the existing full-episode training implementation and the same clock, first-alignment and waypoint evaluators. It serializes the source and seed jobs on one GPU. Earlier jobs distributed independent workers across two devices. GPU physics, batch composition and floating-point behavior can change individual outcomes.

Training writes optimizer state every 250 updates and selects a checkpoint by validation error. Rerun the same `run` command to resume. The evaluation checks model identity, design and visible prompt hashes. Before each split, it checks incremental versus full-prompt actions on 240 starts with absolute tolerance 0.0001. Completed trials are retained. Use a new directory if changing the inputs or recipe.

### Outputs

- `runs/standardized/<student>/seed-<seed>/model/` contains private training artifacts and inference checks. Sibling `id/` and `q4/` directories hold per-condition rollouts.
- `bash run_standardized.sh report` rebuilds the aggregate data and plots after all runs complete. It writes to `runs/standardized/release/` and `runs/standardized/report/`. Missing models, changed hashes, unpaired queries and incomplete conditions fail validation.
- [Export code](../experiments/maniskill_15s/standardized/export.py) can also ingest the original split run directories through `--archived-runs`. Its default is a complete release. Explicit `--stage interim` reproduces the smaller published input set.

The GPU launcher covers the standardized cohort. For the separate nudge-trained models, follow [Run B](../snapshots/pusht-20261213/RUN_B.md) and the [clock instructions](../results/maniskill-run-b/README.md). See the [archive index](../results/README.md) for other cohorts.

"""Build notebooks/ocbench_block/Train_OCBench_Block_ICL.ipynb: the in-context imitation transformer (icl.py) on the
random-goal block-lite-single scripted demos, aligned to the team spec (PushT_ICL_Transformer_Spec.md).

Embeds icl.py, bc.py, ppo.py and ee_actions.py, and reuses the Drive/logging and install cells of the PPO notebook.
Rerun after changing any of them:
    python state_bc/ocbench_block/build_notebook_ocbench_icl.py
"""

import runpy
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PPO_BUILDER = runpy.run_path(str(HERE / "build_notebook_ocbench_ppo.py"), run_name="__main__")  # refreshes the PPO notebook
main = nbformat.read(REPO / "notebooks" / "ocbench_block" / "Train_OCBench_Block_PPO.ipynb", 4)
OUT = REPO / "notebooks" / "ocbench_block" / "Train_OCBench_Block_ICL.ipynb"

cells = []
md = lambda s: cells.append(new_markdown_cell(s.strip()))  # noqa: E731
code = lambda s: cells.append(new_code_cell(s.strip()))  # noqa: E731


def find(prefix):
    return next(c for c in main.cells if c.source.lstrip().startswith(prefix))


md("""
# In-context imitation transformer on OCBench block-lite-single (task 1), random goals

Follows the team spec (`PushT_ICL_Transformer_Spec.md`); the environment and data are what differ.

**Question:** can a transformer infer a hidden goal from a few demonstrations and then carry out the task from a new
start? Each prompt holds k scripted demos of moving the cube to one goal. Its states are the plain 28-D OCBench
observation, which contains **no goal**: the goal is only visible in the demos.

**Data** (scripted expert, gripper-space actions, 9 demos per goal from different starts, `data/ocbench-block/icl9`):
- train: 2,000 goals (`train_s0..15`, seed 4)
- validation: 100 new goals (`val_s0..3`, seed 5), checkpoint selection only
- test: 200 new goals (`test_s0..7`, seed 6), final offline action error and closed-loop success only

**Model (spec):** GPT2Model 12 layers × 256 × 8 heads, MLP 1024, no dropout, 1024 positions, frozen vocab-1 word
embedding; linear state encoder, action(-chunk) encoder and action head. Prompt `[s1, A1, ..., sN, AN, s_query]`,
query-only MSE before clipping, k ∈ {0, 1, 2, 4, 8} varied across batches. Each support demo contributes 16 evenly
spaced (state, action-chunk) pairs (k = 8 → 257 tokens). AdamW lr 1e-4, warmup 1,000, cosine to 0.1×, no weight
decay, gradient clipping 1.0, bf16 (as in our Push-T v1).

**Configs:** `h1` (H = 1, the spec's primary run) and `h8` (H = 8 action chunks, the spec's chunking experiment;
evaluated executing 1 action before replanning).

**Evaluation** (CPU MuJoCo, same starts for every condition; 200 test goals × `STARTS` new starts):
- transformer with k = 0, 1, 2, 4, 8 correct-goal demos (k = 0 is the "no information" floor)
- transformer with wrong-goal demos (success measured against the true goal: tests that it follows the context)
- goal-conditioned BC teacher (run 5, sees the goal: the ceiling) and the scripted expert
- plus teacher-forced test action MSE per k (correct vs wrong goal)

**How to run:** Runtime → **L4 GPU**, then **Run all**. Each config writes to
`MyDrive/182_final_project/state_bc/ocbench_block/runs/<RUN_NAME>_<config>/`; after a disconnect, **Run all** again:
finished steps are skipped and training resumes from `last.pt`.
""")
code(f"""
RUN_NAME = "icl_spec"
CONFIGS = [  # trained and evaluated in order
    ("h1", ["--horizon", 1]),   # spec primary
    ("h8", ["--horizon", 8]),   # spec chunking experiment (executes 1 action, then replans)
]
COMMON = ["--ks", 0, 1, 2, 4, 8, "--points", 16, "--batch", 256, "--lr", 1e-4, "--weight-decay", 0.0,
          "--warmup", 1000, "--lr-min-frac", 0.1]
ITERS = 100_000          # gradient steps per config (our choice; the spec leaves it to a pilot)
LOG_EVERY = 2_500        # validation MSE per k (correct vs wrong goal); best.pt = lowest k=8 correct-goal MSE
SAVE_EVERY = 5_000
STARTS = 2               # closed-loop episodes per test goal and condition (200 goals -> 400 per condition)
BC_TEACHER = "runs/bc_run5_scaled_c_paper_c3_do/best.pt"  # relative to DRIVE_ROOT; skipped if missing
MAX_CRASH_RESUMES = 3
DATA_URL = "https://media.githubusercontent.com/media/Izatr2004/icl-for-control-policies/nathan-state-bc/data/ocbench-block/icl9"
DATA_FILES = ([f"train_s{{k}}.npz" for k in range(16)] + [f"val_s{{k}}.npz" for k in range(4)]
              + [f"test_s{{k}}.npz" for k in range(8)])

from pathlib import Path
import os, sys, json, re, subprocess, datetime, shlex, shutil, urllib.request
OCBENCH_COMMIT = "{PPO_BUILDER['OCBENCH_COMMIT']}"
WORK = Path("/content/ocbench_icl")
WORK.mkdir(parents=True, exist_ok=True)
DRIVE_ROOT = Path("/content/drive/MyDrive/182_final_project/state_bc/ocbench_block")
SESSION = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + RUN_NAME
if shutil.which("nvidia-smi"):
    subprocess.run(["nvidia-smi", "-L"])
else:
    raise RuntimeError("No GPU. Runtime -> Change runtime type -> GPU, then Run all again.")
print("CPU cores for simulator evaluation:", os.cpu_count())
""")

for prefix in ("## 1. Drive and logging", "from google.colab import drive", "## 2. Install", "run([sys.executable"):
    c = find(prefix)
    cells.append(new_code_cell(c.source) if c.cell_type == "code" else new_markdown_cell(c.source))
code("""
run([sys.executable, "-m", "uv", "pip", "install", "-q", "--python", PY, "transformers==4.49.0"])  # GPT-2 backbone
""")

md("""
## 3. Data

Downloads the demo files from the repo's Git LFS storage once, caches them on Drive, and copies them to the local disk.
""")
code("""
CACHE = DRIVE_ROOT / "data" / "icl9"
CACHE.mkdir(parents=True, exist_ok=True)
DATA = WORK / "data"
DATA.mkdir(exist_ok=True)
for name in DATA_FILES:
    dst = CACHE / name
    if not dst.exists() or dst.stat().st_size < 500_000:  # missing, or a Git LFS pointer instead of the file
        print("downloading", name, flush=True)
        urllib.request.urlretrieve(f"{DATA_URL}/{name}", str(dst) + ".part")
        Path(str(dst) + ".part").replace(dst)
    assert dst.stat().st_size > 500_000, f"{name}: got an LFS pointer, not data"
    shutil.copy2(dst, DATA / name)
print(len(DATA_FILES), "files,", f"{sum((DATA / n).stat().st_size for n in DATA_FILES) / 1e6:.0f} MB")
""")

md("## 4. Write the code (`state_bc/ocbench_block/icl.py`, `bc.py`, `ppo.py`, `ee_actions.py`)")
for name in ("icl.py", "bc.py", "ppo.py", "ee_actions.py"):
    text = (HERE / name).read_text(encoding="utf-8").replace("\r\n", "\n").rstrip() + "\n"
    cells.append(new_code_cell(f"%%writefile /content/ocbench_icl/{name}\n{text}"))

md("""
## 5. Train, offline test error, closed-loop test

Per config: training prints one JSON line every `LOG_EVERY` steps (training loss and, per k, validation action MSE
with correct-goal vs wrong-goal demos; if the transformer uses the demos, the k ≥ 1 correct-goal MSE falls below
k = 0 and below wrong-goal). Then `best.pt` gets the teacher-forced action MSE on the test goals and the closed-loop
test. The BC teacher and the expert run once, with the first config.
""")
code(r"""
workers = max(1, (os.cpu_count() or 2) - 1)
bc = DRIVE_ROOT / BC_TEACHER


def trained(RUN):
    h = RUN / "history.json"
    return h.exists() and json.loads(h.read_text())[-1]["iter"] >= ITERS


for i, (name, extra) in enumerate(CONFIGS):
    RUN = RUNS / f"{RUN_NAME}_{name}"
    print(f"\n===== {name} =====", flush=True)
    if not trained(RUN):
        cmd = [PY, WORK / "icl.py", "train", "--out", RUN, "--data", DATA, "--device", "cuda", "--iters", ITERS,
               "--log-every", LOG_EVERY, "--save-every", SAVE_EVERY, *COMMON, *extra]
        for attempt in range(MAX_CRASH_RESUMES + 1):
            try:
                run(cmd, cwd=WORK, show=r"^(train|resumed|\{|done|[0-9.]+M param)"); break
            except RuntimeError as e:
                if attempt == MAX_CRASH_RESUMES:
                    raise
                print(f"crashed; resuming from last.pt ({attempt + 1}/{MAX_CRASH_RESUMES})\n", str(e)[-2000:])
    if not (RUN / "offline_test.json").exists():
        run([PY, WORK / "icl.py", "offline", "--ckpt", RUN / "best.pt", "--data", DATA, "--out", RUN / "offline_test.json"],
            cwd=WORK, show=r"^k=")
    if not (RUN / "closed_loop_test.json").exists():
        cmd = [PY, WORK / "icl.py", "eval", "--ckpt", RUN / "best.pt", "--data", DATA, "--starts", STARTS,
               "--workers", workers, "--out", RUN / "closed_loop_test.json"]
        if i == 0:
            cmd += ["--expert"]
            if bc.exists():
                cmd += ["--bc-ckpt", bc]
            else:
                print("BC teacher not found at", bc, "- evaluating without it")
        run(cmd, cwd=WORK, show=r"^(icl_|bc_|expert|evaluated)")
""")

md("## 6. Results")
code("""
import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 3, figsize=(17, 4))
ref = {}
for name, _ in CONFIGS:
    RUN = RUNS / f"{RUN_NAME}_{name}"
    if not (RUN / "history.json").exists():
        continue
    h = json.loads((RUN / "history.json").read_text())
    it = [r["iter"] / 1e3 for r in h]
    ax[0].plot(it, [r["val"]["0"]["none"] for r in h], ":", label=f"{name} k=0")
    ax[0].plot(it, [r["val"]["8"]["correct"] for r in h], label=f"{name} k=8 correct")
    ax[0].plot(it, [r["val"]["8"]["wrong"] for r in h], "--", label=f"{name} k=8 wrong goal")
    if (RUN / "offline_test.json").exists():
        te = json.loads((RUN / "offline_test.json").read_text())["test_mse"]
        ks = sorted(te, key=int)
        ax[1].plot([int(k) for k in ks], [te[k].get("correct", te[k].get("none")) for k in ks], "o-", label=f"{name} correct")
        ax[1].plot([int(k) for k in ks if k != "0"], [te[k]["wrong"] for k in ks if k != "0"], "s--", label=f"{name} wrong")
    if (RUN / "closed_loop_test.json").exists():
        res = json.loads((RUN / "closed_loop_test.json").read_text())["results"]
        ks = sorted(int(n[5:]) for n in res if n.startswith("icl_k") and "wrong" not in n)
        ax[2].plot(ks, [res[f"icl_k{k}"]["success"] for k in ks], "o-", label=f"{name} correct")
        wk = [k for k in ks if f"icl_k{k}_wronggoal" in res]
        ax[2].plot(wk, [res[f"icl_k{k}_wronggoal"]["success"] for k in wk], "s--", label=f"{name} wrong goal")
        ref.update({n: res[n] for n in ("bc_goal_given", "expert") if n in res})
        print(f"--- {name}")
        for n, r in res.items():
            print(f"{n:22s} {r['success']:6.1%}  Q {' / '.join(f'{v:.0%}' for v in r['per_quadrant'].values())}  "
                  f"median final {r['median_final_cm']:.1f} cm")
for n, style in (("bc_goal_given", ":"), ("expert", "-.")):
    if n in ref:
        ax[2].axhline(ref[n]["success"], ls=style, c="gray", label=f"{n} ({ref[n]['success']:.0%})")
ax[0].set_yscale("log"); ax[0].set_xlabel("steps (k)"); ax[0].set_ylabel("val action MSE"); ax[0].legend(fontsize=7)
ax[1].set_yscale("log"); ax[1].set_xlabel("support demos k"); ax[1].set_ylabel("test action MSE (best.pt)"); ax[1].legend(fontsize=7)
ax[2].set_xlabel("support demos k"); ax[2].set_ylabel("closed-loop test success"); ax[2].set_ylim(0, 1); ax[2].legend(fontsize=7)
for a in ax:
    a.grid(alpha=.3)
plt.tight_layout(); plt.savefig(RUNS / f"{RUN_NAME}_results.png", dpi=120); plt.show()
""")

nb = new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"},
                                         "accelerator": "GPU", "colab": {"provenance": []}})
OUT.parent.mkdir(exist_ok=True)
nbformat.write(nb, OUT)
print("wrote", OUT)

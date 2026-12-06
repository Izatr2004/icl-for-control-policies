"""Build notebooks/ocbench_block/Train_OCBench_Block_BC.ipynb: BC at the OCBench paper's scale on our random-goal
block-lite-single demos (GPU training, CPU-simulator evaluation).

Embeds bc.py, ppo.py (bc.py imports its constants and normalizer) and ee_actions.py, and reuses the Drive/logging and
install cells of the PPO notebook. Rerun after changing any of them:
    python state_bc/ocbench_block/build_notebook_ocbench_bc.py
"""

import runpy
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PPO_BUILDER = runpy.run_path(str(HERE / "build_notebook_ocbench_ppo.py"), run_name="__main__")  # refreshes the PPO notebook
main = nbformat.read(REPO / "notebooks" / "ocbench_block" / "Train_OCBench_Block_PPO.ipynb", 4)
OUT = REPO / "notebooks" / "ocbench_block" / "Train_OCBench_Block_BC.ipynb"
N_TRAIN_SHARDS = 16  # data/ocbench-block/raw_ee/train_s0..15.npz (16K episodes) + val.npz

cells = []
md = lambda s: cells.append(new_markdown_cell(s.strip()))  # noqa: E731
code = lambda s: cells.append(new_code_cell(s.strip()))  # noqa: E731


def find(prefix):
    return next(c for c in main.cells if c.source.lstrip().startswith(prefix))


md("""
# BC at paper scale on OCBench block-lite-single (task 1), random goals

**Why:** the OCBench paper (Park & Levine 2026, "Behavioral Cloning Mystery") reports **93%** for plain BC on
`block-lite-single-task1` with a fixed target. Their recipe (`impls/commands.sh`): residual MLP 8 × 1024 with layer
norm, lr 1e-4 constant, batch 1024, action chunks of 3 executed open-loop, 2M steps, successful demos only.
Our best BC so far (3 × 256 MLP, 50k steps on CPU, 4K demos) reaches 67.5% on the harder random-goal version.
This notebook trains their recipe on our data on a GPU.

**Data:** 16K scripted demos with a random goal per episode (4K from run 1-4 plus 12K new, seed 1), gripper-space
actions (`ee_act`), downloaded from the repo's Git LFS files and cached on Drive. Validation: the 400 held-out episodes.

**Evaluation:** CPU MuJoCo (`block-cpu-lite-single-task1-v0`), random goals balanced over the four quadrants, actions
executed through the expert's own IK (`ee_actions.ee_to_joint`). Every `EVAL_EVERY` steps: 200 episodes on separate
starts; `best.pt` keeps the best one. At the end: `last.pt` and `best.pt` on 500 episodes (seed 2026, the same starts
as every earlier BC result).

**How to run:** Runtime → Change runtime type → **L4 GPU** (A100 also works), then **Run all**. Each config writes to
`MyDrive/182_final_project/state_bc/ocbench_block/runs/<RUN_NAME>_<config>/` and saves `last.pt` every `SAVE_EVERY`
steps; after a disconnect, **Run all** again: finished configs are skipped and the current one resumes.
""")
code(f"""
RUN_NAME = "bc_run5_scaled"
PAPER = ["--arch", "resmlp", "--hidden", 1024, "--layers", 8, "--lr", 1e-4, "--lr-schedule", "const", "--batch", 1024,
         "--success-only", "--action", "ee"]
CONFIGS = [  # trained in order; later flags override earlier ones
    ("a_paper_c3", PAPER + ["--chunk", 3, "--execute", 3]),       # the paper's recipe as is
    ("b_paper_c10x5", PAPER + ["--chunk", 10, "--execute", 5]),   # our best execution setting (run 3/4)
    ("c_paper_c3_do", PAPER + ["--chunk", 3, "--execute", 3, "--dropout", 0.1]),  # + the dropout that helped in run 4
]
ITERS = 1_000_000        # gradient steps per config (the paper uses 2M; ~1 h per config on an L4)
SAVE_EVERY = 25_000      # resumable checkpoint (with optimizer state) on Drive
EVAL_EVERY = 100_000     # simulator evaluation (200 episodes) -> best.pt
LOG_EVERY = 5_000
FINAL_EPISODES = 500
MAX_CRASH_RESUMES = 3
N_TRAIN_SHARDS = {N_TRAIN_SHARDS}
DATA_URL = "https://media.githubusercontent.com/media/Izatr2004/icl-for-control-policies/nathan-state-bc/data/ocbench-block/raw_ee"

from pathlib import Path
import os, sys, json, re, subprocess, datetime, shlex, shutil, urllib.request
OCBENCH_COMMIT = "{PPO_BUILDER['OCBENCH_COMMIT']}"
WORK = Path("/content/ocbench_bc")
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

md("""
## 3. Data

Downloads `train_s0..15.npz` and `val.npz` (about 200 MB) from the repo's Git LFS storage once, caches them on Drive, and
copies them to the local disk for training.
""")
code("""
CACHE = DRIVE_ROOT / "data" / "raw_ee"
CACHE.mkdir(parents=True, exist_ok=True)
DATA = WORK / "data"
DATA.mkdir(exist_ok=True)
names = [f"train_s{k}.npz" for k in range(N_TRAIN_SHARDS)] + ["val.npz"]
for name in names:
    dst = CACHE / name
    if not dst.exists() or dst.stat().st_size < 1_000_000:  # missing, or a Git LFS pointer instead of the file
        print("downloading", name, flush=True)
        urllib.request.urlretrieve(f"{DATA_URL}/{name}", str(dst) + ".part")
        Path(str(dst) + ".part").replace(dst)
    assert dst.stat().st_size > 1_000_000, f"{name}: got an LFS pointer, not data"
    shutil.copy2(dst, DATA / name)
print({n: f"{(DATA / n).stat().st_size / 1e6:.1f} MB" for n in names})
""")

md("## 4. Write the code (`state_bc/ocbench_block/bc.py`, `ppo.py`, `ee_actions.py`)")
for name in ("bc.py", "ppo.py", "ee_actions.py"):
    text = (HERE / name).read_text(encoding="utf-8").replace("\r\n", "\n").rstrip() + "\n"
    cells.append(new_code_cell(f"%%writefile /content/ocbench_bc/{name}\n{text}"))

md("""
## 5. Train and evaluate

One JSON line every `LOG_EVERY` steps (train/validation MSE); `sim success` appears every `EVAL_EVERY` steps.
""")
code("""
RUNS.mkdir(parents=True, exist_ok=True)
workers = max(1, (os.cpu_count() or 2) - 1)
for name, extra in CONFIGS:
    RUN = RUNS / f"{RUN_NAME}_{name}"
    if (RUN / "evaluation.json").exists():
        print(f"[{name}] already finished; skipping"); continue
    cmd = [PY, WORK / "bc.py", "--out", RUN, "--data", DATA, "--device", "cuda", "--iters", ITERS,
           "--save-every", SAVE_EVERY, "--eval-every", EVAL_EVERY, "--log-every", LOG_EVERY,
           "--eval-episodes", FINAL_EPISODES, "--workers", workers, *extra]
    print(f"\\n===== {name} =====", flush=True)
    for attempt in range(MAX_CRASH_RESUMES + 1):
        try:
            run(cmd, cwd=WORK, show=r"^(train|resumed|\\{|BC rollout|done|[0-9.]+M param)"); break
        except RuntimeError as e:
            if attempt == MAX_CRASH_RESUMES:
                raise
            print(f"[{name}] crashed; resuming from last.pt ({attempt + 1}/{MAX_CRASH_RESUMES})\\n", str(e)[-2000:])
""")

md("## 6. Summary")
code("""
import matplotlib.pyplot as plt
rows = []
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for name, _ in CONFIGS:
    RUN = RUNS / f"{RUN_NAME}_{name}"
    if not (RUN / "history.json").exists():
        continue
    h = json.loads((RUN / "history.json").read_text())
    ax[0].plot([r["iter"] / 1e3 for r in h], [r["val_mse"] for r in h], label=name)
    sim = [r for r in h if "sim" in r]
    ax[1].plot([r["iter"] / 1e3 for r in sim], [r["sim"]["success"] for r in sim], "o-", label=name)
    if (RUN / "evaluation.json").exists():
        ev = json.loads((RUN / "evaluation.json").read_text())
        for k in ("bc", "bc_best"):
            if k in ev:
                r = ev[k]
                rows.append((name, "last" if k == "bc" else f"best (iter {r.get('iter')})", r["success"], r["per_quadrant"],
                             r["lifted"], r["median_final_cm"]))
ax[0].set_xlabel("steps (k)"); ax[0].set_ylabel("val MSE"); ax[0].set_yscale("log"); ax[0].legend(); ax[0].grid(alpha=.3)
ax[1].set_xlabel("steps (k)"); ax[1].set_ylabel("sim success (200 ep)"); ax[1].legend(); ax[1].grid(alpha=.3)
plt.tight_layout(); plt.savefig(RUNS / f"{RUN_NAME}_curves.png", dpi=120); plt.show()
print(f"{'config':16s} {'checkpoint':16s} success  per quadrant            lifted  median final")
for n, ck, s, q, l, d in rows:
    print(f"{n:16s} {ck:16s} {s:6.1%}  {' / '.join(f'{v:.0%}' for v in q.values()):22s} {l:6.1%}  {d:5.1f} cm")
print("\\nReference: run 4 dropout BC 67.5%, scripted expert 95% (same 200 starts); paper BC (fixed goal) 93%.")
""")

nb = new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"},
                                         "accelerator": "GPU", "colab": {"provenance": []}})
OUT.parent.mkdir(exist_ok=True)
nbformat.write(nb, OUT)
print("wrote", OUT)

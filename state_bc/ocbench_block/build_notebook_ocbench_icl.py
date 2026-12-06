"""Build notebooks/ocbench_block/Train_OCBench_Block_ICL.ipynb: the in-context imitation transformer (icl.py) on the
random-goal block-lite-single scripted demos.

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

**Question:** can a transformer infer a hidden goal from a few demonstrations and then carry out the task from a new
start? Each prompt holds k scripted demos of moving the cube to one goal; the transformer then controls the robot
from a new start. Its states are the plain 28-D OCBench observation, which contains **no goal**: the goal is only
visible in where the cube ends up in the demos.

**Data** (scripted expert, gripper-space actions, 4 demos per goal from different starts):
- train: 16K episodes, 4,000 goals (`train_s0..15`)
- validation: 400 episodes, 100 new goals (`valfresh_s0..3`, seed 2)
- test: 800 episodes, 200 new goals (`test_s0..7`, seed 3), used only for the final closed-loop evaluation

**Model** (`state_bc/ocbench_block/icl.py`): GPT-2 backbone, one token per state and per action. Each support demo
contributes 16 evenly spaced (state, action) pairs, always including its final state (cube at the goal). The head
predicts the next 3 gripper-space actions (the chunk setting that worked for BC). Loss: MSE, masked on the expert's
deliberate-mistake steps, plus a small auxiliary loss for a goal-estimate head (training signal only, never an
input), which also reports how well the goal is inferred from the demos, in cm. Both ideas follow Izat's MuJoCo
Push-T ICL work.

**Evaluation** (CPU MuJoCo, same starts for every condition; 200 test goals × `STARTS` new starts):
- transformer with k = 0–4 correct-goal demos (k = 0 is the "no information" floor)
- transformer with wrong-goal demos (success measured against the true goal: tests that it follows the context)
- goal-conditioned BC teacher (run 5, sees the goal: the ceiling) and the scripted expert

**How to run:** Runtime → **L4 GPU**, then **Run all**. Checkpoints go to
`MyDrive/182_final_project/state_bc/ocbench_block/runs/<RUN_NAME>/`; after a disconnect, **Run all** resumes.
""")
code(f"""
RUN_NAME = "icl_run1"
TRAIN_ARGS = ["--n-layer", 8, "--n-embd", 256, "--n-head", 8, "--chunk", 3, "--points", 16, "--ks", 0, 1, 2, 3,
              "--batch", 512, "--lr", 3e-4, "--weight-decay", 0.01, "--warmup", 2000]
ITERS = 250_000          # gradient steps; raise and rerun to continue training from last.pt
LOG_EVERY = 2_500        # validation MSE per k (correct vs wrong goal); best.pt = lowest k=3 correct-goal MSE
SAVE_EVERY = 5_000
STARTS = 2               # closed-loop episodes per test goal and condition (200 goals -> 400 per condition)
BC_TEACHER = "runs/bc_run5_scaled_c_paper_c3_do/best.pt"  # relative to DRIVE_ROOT; skipped if missing
MAX_CRASH_RESUMES = 3
DATA_URL = "https://media.githubusercontent.com/media/Izatr2004/icl-for-control-policies/nathan-state-bc/data/ocbench-block/raw_ee"
DATA_FILES = ([f"train_s{{k}}.npz" for k in range(16)] + [f"valfresh_s{{k}}.npz" for k in range(4)]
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

Downloads the demo files (about 230 MB) from the repo's Git LFS storage once, caches them on Drive, and copies them
to the local disk.
""")
code("""
CACHE = DRIVE_ROOT / "data" / "raw_ee"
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
## 5. Train

One JSON line every `LOG_EVERY` steps: training loss, and per k the validation action MSE and the goal-estimate error
(`*_goal_cm`, median) for correct-goal vs wrong-goal demos. If the transformer uses the demos, `correct_goal_cm`
falls to a few cm while `wrong_goal_cm` stays large, and the k ≥ 1 action MSE falls below k = 0.
""")
code("""
RUN = RUNS / RUN_NAME
cmd = [PY, WORK / "icl.py", "train", "--out", RUN, "--data", DATA, "--device", "cuda", "--iters", ITERS,
       "--log-every", LOG_EVERY, "--save-every", SAVE_EVERY, *TRAIN_ARGS]
for attempt in range(MAX_CRASH_RESUMES + 1):
    try:
        run(cmd, cwd=WORK, show=r"^(train|resumed|\\{|done|[0-9.]+M param)"); break
    except RuntimeError as e:
        if attempt == MAX_CRASH_RESUMES:
            raise
        print(f"crashed; resuming from last.pt ({attempt + 1}/{MAX_CRASH_RESUMES})\\n", str(e)[-2000:])
""")

md("## 6. Training curves")
code("""
import matplotlib.pyplot as plt
h = json.loads((RUN / "history.json").read_text())
it = [r["iter"] / 1e3 for r in h]
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].plot(it, [r["train_mse"] for r in h], label="train")
ax[0].plot(it, [r["val"]["0"]["none"] for r in h], label="val k=0")
for k in ("1", "2", "3"):
    ax[0].plot(it, [r["val"][k]["correct"] for r in h], label=f"val k={k} correct")
ax[0].plot(it, [r["val"]["3"]["wrong"] for r in h], "--", label="val k=3 wrong goal")
ax[0].set_yscale("log"); ax[0].set_xlabel("steps (k)"); ax[0].set_ylabel("chunk MSE"); ax[0].legend(); ax[0].grid(alpha=.3)
last = h[-1]["val"]
ks = sorted(last, key=int)
ax[1].plot([int(k) for k in ks], [last[k].get("correct", last[k].get("none")) for k in ks], "o-", label="correct goal")
ax[1].plot([int(k) for k in ks if k != "0"], [last[k]["wrong"] for k in ks if k != "0"], "s--", label="wrong goal")
ax[1].set_xlabel("support demos k"); ax[1].set_ylabel("val chunk MSE (last)"); ax[1].legend(); ax[1].grid(alpha=.3)
plt.tight_layout(); plt.savefig(RUN / "training_curves.png", dpi=120); plt.show()
print("goal estimate error (median cm) at the last check:",
      {k: {c: round(v, 1) for c, v in last[k].items() if c.endswith("goal_cm")} for k in ks})
""")

md("""
## 7. Closed-loop test

Every condition on the same 200 test goals × `STARTS` starts. Takes roughly half an hour on Colab's CPUs.
""")
code("""
bc = DRIVE_ROOT / BC_TEACHER
cmd = [PY, WORK / "icl.py", "eval", "--ckpt", RUN / "best.pt", "--data", DATA, "--starts", STARTS,
       "--workers", max(1, (os.cpu_count() or 2) - 1), "--expert", "--out", RUN / "closed_loop_test.json"]
if bc.exists():
    cmd += ["--bc-ckpt", bc]
else:
    print("BC teacher not found at", bc, "- evaluating without it")
run(cmd, cwd=WORK, show=r"^(icl_|bc_|expert|evaluated)")
""")

md("## 8. Success vs number of demos")
code("""
res = json.loads((RUN / "closed_loop_test.json").read_text())["results"]
ks = sorted(int(n[5:]) for n in res if n.startswith("icl_k") and "wrong" not in n)
plt.figure(figsize=(6, 4))
plt.plot(ks, [res[f"icl_k{k}"]["success"] for k in ks], "o-", label="transformer, correct-goal demos")
wk = [k for k in ks if f"icl_k{k}_wronggoal" in res]
plt.plot(wk, [res[f"icl_k{k}_wronggoal"]["success"] for k in wk], "s--", label="transformer, wrong-goal demos")
for name, style in (("bc_goal_given", ":"), ("expert", "-.")):
    if name in res:
        plt.axhline(res[name]["success"], ls=style, c="gray", label=f"{name} ({res[name]['success']:.0%})")
plt.xlabel("demos in context (k)"); plt.ylabel("test success"); plt.ylim(0, 1); plt.grid(alpha=.3); plt.legend()
plt.tight_layout(); plt.savefig(RUN / "success_vs_k.png", dpi=120); plt.show()
for n, r in res.items():
    print(f"{n:22s} {r['success']:6.1%}  Q {' / '.join(f'{v:.0%}' for v in r['per_quadrant'].values())}  "
          f"median final {r['median_final_cm']:.1f} cm")
""")

nb = new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"},
                                         "accelerator": "GPU", "colab": {"provenance": []}})
OUT.parent.mkdir(exist_ok=True)
nbformat.write(nb, OUT)
print("wrote", OUT)

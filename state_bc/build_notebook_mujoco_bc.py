"""Build notebooks/Train_PushT_MuJoCo_Scripted_BC.ipynb: BC teacher trained on Izat's scripted MuJoCo Push-T demos.

Embeds state_bc/mujoco_scripted/scripted_bc.py and, unchanged, Izat's env.py and scripted.py from izat/mujoco-push-t.
Rerun after changing scripted_bc.py or the cells below:
    python state_bc/build_notebook_mujoco_bc.py
"""

import hashlib
import subprocess
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
OUT = REPO / "notebooks" / "Train_PushT_MuJoCo_Scripted_BC.ipynb"
IZAT_COMMIT = "10139d7"
OCBENCH_COMMIT = "ab6a2c2602b9ac2196e786aea7b7fab2fe779d98"


def git_show(path: str) -> str:
    text = subprocess.run(["git", "-C", str(REPO), "show", f"{IZAT_COMMIT}:{path}"],
                          check=True, capture_output=True).stdout.decode("utf-8")
    return text.replace("\r\n", "\n").rstrip() + "\n"


cells = []
md = lambda s: cells.append(new_markdown_cell(s.strip()))  # noqa: E731
code = lambda s: cells.append(new_code_cell(s.strip()))  # noqa: E731

md(f"""
# BC teacher from Izat's scripted MuJoCo Push-T demonstrations

**Task:** Izat's MuJoCo Push-T (UR5e with a stick, OCBench controller), 15 s episodes = 750 steps at 50 Hz, goals in four
quadrants, success = 90% footprint overlap. **Teacher input:** the 41-number simulator state plus the 2 goal coordinates
(what `PushT(modality="state")` returns). **Output:** the 7 normalized joint/gripper commands.

**Data:** Izat's feedback script (`izat/mujoco-push-t` at `{IZAT_COMMIT}`), state only, generated on Nathan's laptop
(2026-12-04). Training: 4,704 runs, **4,364 successful** (92.8%); validation: 288 runs, 275 successful. Training uses only
episodes that end in success. That is about 11× the 400 demonstrations of Izat's earlier BC (1/100 at 15 s).

**Recipe (run 4):** MLP 43 → 256 → 256 → 7, ReLU, tanh output, MSE, Adam 3e-4 with cosine decay, batch 1,024,
200k iterations. Inputs normalized by the training mean and std.

**Evaluation:** Izat's four-teacher test starts (seed base 1111000, 25 per quadrant, 100 episodes), so the result is
directly comparable to his BC (1/100) and PPO (0/100). The script itself is also run on the same starts as a reference.
Both the best-validation and the last checkpoint are evaluated.

**How to run**
1. **Put the data on Drive** (once): upload `scripted15_train.npz` (419 MB) and `scripted15_val.npz` (25 MB) from
   `data/mujoco-pusht/scripted-15s/packed/` to `MyDrive/182_final_project/state_bc/mujoco_scripted_bc/data/`.
2. **Runtime → Change runtime type → GPU** (T4 is enough; the network is small). Then **Run all**.
3. Expect a few minutes of setup, about 10–20 min of training on a GPU, and a few minutes per 100-episode evaluation
   (MuJoCo runs on the CPU, one worker per core; about 1.7 s per episode per core).

Everything (checkpoints, training history, evaluations, log, code) is saved to
`MyDrive/182_final_project/state_bc/mujoco_scripted_bc/runs/<RUN_NAME>/`.
""")

code(f"""
RUN_NAME = "bc_run1"            # a new name per training run; an existing run folder is reused for evaluation only
ITERATIONS = 200_000
HIDDEN = "256,256"              # MLP hidden sizes
SELECTION = "success_end"       # training episodes: "success_end", "success_once" or "all"
EVAL_SEED = 1111000             # Izat's four-teacher test starts
EVAL_PER_QUADRANT = 25
EVAL_SCRIPT_REFERENCE = True    # also run Izat's script on the same starts

from pathlib import Path
import os, sys, json, re, subprocess, datetime, shlex, shutil, hashlib
OCBENCH_COMMIT = "{OCBENCH_COMMIT}"
WORK = Path("/content/mujoco_bc")
WORK.mkdir(parents=True, exist_ok=True)
DRIVE_ROOT = Path("/content/drive/MyDrive/182_final_project/state_bc/mujoco_scripted_bc")
SESSION = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + RUN_NAME
subprocess.run(["nvidia-smi", "-L"])
print("CPU cores:", os.cpu_count())
""")

md("## 1. Drive and logging")
code("""
from google.colab import drive
drive.mount("/content/drive")
DATA = DRIVE_ROOT / "data"
RUN = DRIVE_ROOT / "runs" / RUN_NAME
LOG_DIR = DRIVE_ROOT / "logs"
for d in (DATA, RUN, LOG_DIR):
    d.mkdir(parents=True, exist_ok=True)
LOG = LOG_DIR / f"{SESSION}.log"
print("run folder:", RUN, "| log:", LOG)


def run(command, show=None, **kwargs):
    \"\"\"Run a command and append all output to the log. Prints every line, or only lines
    matching the regex `show`. On failure, raises with the last 40 lines.\"\"\"
    command = list(map(str, command))
    print("$", shlex.join(command), flush=True)
    pattern = re.compile(show) if show else None
    tail = []
    with LOG.open("a") as log:
        log.write("\\n$ " + shlex.join(command) + "\\n")
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, bufsize=1, **kwargs) as process:
            try:
                for line in process.stdout:
                    if pattern is None or pattern.search(line):
                        print(line, end="", flush=True)
                    log.write(line)
                    tail = (tail + [line.rstrip()])[-40:]
                code = process.wait()
            except BaseException:
                process.kill()
                raise
    if code:
        raise RuntimeError(f"Command failed (exit {code}). Log: {LOG}\\n" + "\\n".join(tail))
""")

md("""
## 2. Install MuJoCo and OCBench under Python 3.11 (Izat's pinned versions)

State observations need no rendering, so no OpenGL setup is required.
""")
code("""
run([sys.executable, "-m", "pip", "install", "-q", "uv==0.9.11"])
VENV = WORK / "python311"
PY = VENV / "bin/python"
if not PY.exists():
    run([sys.executable, "-m", "uv", "venv", "--python", "3.11", "--seed", VENV])
cuda = subprocess.run(["nvidia-smi"], capture_output=True).returncode == 0
run([sys.executable, "-m", "uv", "pip", "install", "-q", "--python", PY, "torch==2.6.0", "--index-url",
     "https://download.pytorch.org/whl/" + ("cu124" if cuda else "cpu")])
run([sys.executable, "-m", "uv", "pip", "install", "-q", "--python", PY,
     f"ocbench @ git+https://github.com/seohongpark/ocbench.git@{OCBENCH_COMMIT}",
     "mujoco==4.0.1", "dm-control==1.0.52", "shapely==2.1.2", "scipy", "gymnasium"])
os.environ["PYTHONUNBUFFERED"] = "1"
run([PY, "-c", "import torch, mujoco, ocbench, shapely; print('torch', torch.__version__, '| cuda', torch.cuda.is_available(), "
     "'| mujoco', mujoco.__version__)"])
""")

md(f"""
## 3. Write the code

`scripted_bc.py` is this repo's `state_bc/mujoco_scripted/scripted_bc.py`. `env.py` and `scripted.py` are copied
unchanged from Izat's `experiments/mujoco_push_t/` at `{IZAT_COMMIT}` and checked by SHA-256.
""")
files = {"scripted_bc.py": (HERE / "mujoco_scripted" / "scripted_bc.py").read_text(encoding="utf-8").replace("\r\n", "\n").rstrip() + "\n",
         "env.py": git_show("experiments/mujoco_push_t/env.py"),
         "scripted.py": git_show("experiments/mujoco_push_t/scripted.py")}
for name, text in files.items():
    header = "" if name == "scripted_bc.py" else f"# Copied unchanged from izat/mujoco-push-t:experiments/mujoco_push_t/{name} at {IZAT_COMMIT}\n"
    cells.append(new_code_cell(f"%%writefile /content/mujoco_bc/{name}\n{header}{text}"))
digests = {n: hashlib.sha256(t.rstrip("\n").encode("utf-8")).hexdigest() for n, t in files.items() if n != "scripted_bc.py"}
code(f"""
EXPECTED = {digests!r}
HEADER = "# Copied unchanged from izat/mujoco-push-t:experiments/mujoco_push_t/{{}} at {IZAT_COMMIT}\\n"
for name, digest in EXPECTED.items():
    text = (WORK / name).read_text()
    assert text.startswith(HEADER.format(name)), name
    body = text[len(HEADER.format(name)):].rstrip("\\n")
    assert hashlib.sha256(body.encode()).hexdigest() == digest, f"{{name}}: SHA-256 mismatch"
BC_PY = WORK / "scripted_bc.py"
(RUN / "code").mkdir(exist_ok=True)
for name in ("scripted_bc.py", "env.py", "scripted.py"):
    shutil.copy2(WORK / name, RUN / "code" / name)
print("code ok")
""")

md("## 4. Data: copy from Drive to the local disk")
code("""
local = WORK / "data"
local.mkdir(exist_ok=True)
for name in ("scripted15_train.npz", "scripted15_val.npz"):
    src = DATA / name
    if not src.exists():
        raise FileNotFoundError(f"Upload {name} to {DATA} first (see the top of the notebook).")
    if not (local / name).exists() or (local / name).stat().st_size != src.stat().st_size:
        shutil.copy2(src, local / name)
    print(name, f"{(local / name).stat().st_size / 1e6:.0f} MB")
TRAIN_NPZ, VAL_NPZ = local / "scripted15_train.npz", local / "scripted15_val.npz"
run([PY, "-c", f"import numpy as np; d = np.load('{TRAIN_NPZ}'); print('train episodes', len(d['ep_success_end']), "
     "'successful', int(d['ep_success_end'].sum()), 'transitions', len(d['actions']))"])
""")

md("""
## 5. Train (GPU)

Prints validation MSE every 5,000 iterations and saves `best.pt` (lowest validation MSE) and `last.pt`. If `best.pt`
already exists in the run folder, training is skipped; use a new `RUN_NAME` to train again.
""")
code("""
if (RUN / "best.pt").exists() and (RUN / "last.pt").exists():
    print("checkpoints already in", RUN, "- skipping training")
else:
    run([PY, BC_PY, "train", "--train", TRAIN_NPZ, "--val", VAL_NPZ, "--out", WORK / "run", "--iters", ITERATIONS,
         "--hidden", HIDDEN, "--selection", SELECTION])
    for name in ("best.pt", "last.pt", "history.json", "config.json"):
        shutil.copy2(WORK / "run" / name, RUN / name)
""")

md("""
## 6. Closed-loop evaluation at 15 s (CPU workers)

Same starts for every policy: seed base `EVAL_SEED`, `EVAL_PER_QUADRANT` per quadrant.
""")
code("""
def evaluate(name, *extra):
    out = RUN / f"eval_{name}.json"
    if out.exists():
        print(name, "already evaluated:", out)
    else:
        run([PY, BC_PY, "eval", "--env-dir", WORK, "--out", out, "--seed", EVAL_SEED,
             "--per-quadrant", EVAL_PER_QUADRANT, *extra], show=r"^(bc|script|  Q)")
    return json.loads(out.read_text())["summary"]

results = {}
if EVAL_SCRIPT_REFERENCE:
    results["script (reference)"] = evaluate("script", "--policy", "script")
results["BC best.pt"] = evaluate("best", "--checkpoint", RUN / "best.pt")
results["BC last.pt"] = evaluate("last", "--checkpoint", RUN / "last.pt")
""")

md("## 7. Summary")
code("""
history = json.loads((RUN / "history.json").read_text())
print(f"final val MSE {history[-1]['val_mse']:.5f}, best {min(h['val_mse'] for h in history):.5f}\\n")
print(f"{'policy':<20} {'end':>8} {'reached':>8}   Q1   Q2   Q3   Q4  (success at end per quadrant)")
for name, s in results.items():
    o = s["overall"]
    per_q = "  ".join(f"{s['quadrants'][str(q)]['success_end']:>3}" for q in (1, 2, 3, 4))
    print(f"{name:<20} {o['success_end']:>4}/{o['episodes']:<3} {o['success_once']:>4}/{o['episodes']:<3} {per_q}")
(RUN / "summary.json").write_text(json.dumps(results, indent=2))
print("\\nsaved", RUN / "summary.json")
""")

nb = new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"},
                                         "accelerator": "GPU", "colab": {"provenance": []}})
OUT.parent.mkdir(parents=True, exist_ok=True)
nbformat.write(nb, OUT)
print("wrote", OUT)

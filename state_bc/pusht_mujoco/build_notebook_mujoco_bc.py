"""Build notebooks/pusht_mujoco/Train_PushT_MuJoCo_Scripted_BC.ipynb: BC teacher trained on Izat's scripted MuJoCo Push-T demos.

Embeds state_bc/pusht_mujoco/scripted_bc.py and, unchanged, Izat's env.py and scripted.py from izat/mujoco-push-t.
Rerun after changing scripted_bc.py or the cells below:
    python state_bc/pusht_mujoco/build_notebook_mujoco_bc.py
"""

import hashlib
import subprocess
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OUT = REPO / "notebooks" / "pusht_mujoco" / "Train_PushT_MuJoCo_Scripted_BC.ipynb"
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

**Base recipe (run 4):** MLP 43 → 256 → 256 → 7, ReLU, tanh output, MSE, Adam 3e-4 with cosine decay, batch 1,024,
200k iterations. Inputs normalized by the training mean and std.

**Run 1 (`bc_run1`): 0/100**, while the script scored 95/100 on the same starts. BC drifted off the script's path within
10–25 steps. 75% of the training steps came after first success, and the script's actions depend on its internal plan
(which push, where along its spline), which the state does not show.

**Run 2 (`bc_run2`): 0/100 for all three variants**: trim (steps up to first success + 50), trim + the 8 previously
executed actions as input, and trim + history + chunks of 8 actions (execute 4). Open loop, BC matches the script
well (R² 0.94 on the script's own states). With BC driving, its actions differ from the script's label on the same
state by 30–100× the training error within the first 50 steps. This is compounding error: the clean demonstrations
never leave the script's narrow path, so BC never sees how to recover.

**Run 3 (`bc_run3`): DART data.** 4,736 new episodes in which the executed action is the script's action plus Gaussian
noise (std cycling 0 / 0.1 / 0.2 / 0.3 by episode). The label is always the script's clean action, and the script
replans from wherever the block is, so the labels show how to recover from drift. The noisy runs succeed 94% / 93% /
42% / 8% of the time by noise level. Training therefore keeps **all** episodes (`SELECTION = "all"`): failed noisy
episodes still have correct labels. Validation stays on the clean validation set's successful episodes, so validation
MSE is comparable to run 2. The variants mirror run 2: `dart_trim`, `dart_trim_hist8` and `dart_trim_hist8_chunk8x4`.

**Evaluation:** Izat's four-teacher test starts (seed base 1111000, 25 per quadrant, 100 episodes), so the result is
directly comparable to his BC (1/100) and PPO (0/100). The script itself is also run on the same starts as a reference.
Both the best-validation and the last checkpoint of each variant are evaluated.

**How to run**
1. **Data on Drive:** `dart15_train.npz` (646 MB, run 3) and `scripted15_val.npz` (29 MB) in
   `MyDrive/182_final_project/state_bc/mujoco_scripted_bc/data/`. Runs 1–2 used `scripted15_train.npz` (472 MB). It
   was repacked on 2026-12-04 with the per-step overlap that trimming needs; the earlier 419 MB / 25 MB files don't
   have it.
2. **Runtime → Change runtime type → GPU** (T4 is enough; the network is small). Then **Run all**.
3. Expect a few minutes of setup, about 10 min of training per variant on a GPU, and a few minutes per 100-episode
   evaluation (MuJoCo runs on the CPU, one worker per core; about 1.7 s per episode per core). About 1 h in total.

Everything (checkpoints, training history, evaluations, log, code) is saved to
`MyDrive/182_final_project/state_bc/mujoco_scripted_bc/runs/<RUN_NAME>/<variant>/`.
""")

code(f"""
RUN_NAME = "bc_run3"            # a new name per run; an existing variant folder is reused (training skipped)
VARIANTS = {{                    # variant name -> extra training arguments
    "dart_trim": ["--trim-margin", 50],
    "dart_trim_hist8": ["--trim-margin", 50, "--history", 8],
    "dart_trim_hist8_chunk8x4": ["--trim-margin", 50, "--history", 8, "--chunk", 8, "--execute", 4],
}}
TRAIN_FILE = "dart15_train.npz"   # run 3: DART data; runs 1-2: "scripted15_train.npz"
VAL_FILE = "scripted15_val.npz"   # clean validation set
EVAL_LAST = True                # also evaluate last.pt (not only the best-validation checkpoint)
ITERATIONS = 200_000
HIDDEN = "256,256"              # MLP hidden sizes
SELECTION = "all"               # training episodes: "success_end", "success_once" or "all" (runs 1-2: "success_end")
VAL_SELECTION = "success_end"   # validation episodes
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
if shutil.which("nvidia-smi"):
    subprocess.run(["nvidia-smi", "-L"])
else:
    print("WARNING: no GPU. Runtime -> Change runtime type -> GPU (T4 is enough), then Run all again. "
          "On CPU, training takes several hours per variant.")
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
cuda = shutil.which("nvidia-smi") is not None and subprocess.run(["nvidia-smi"], capture_output=True).returncode == 0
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

`scripted_bc.py` is this repo's `state_bc/pusht_mujoco/scripted_bc.py`. `env.py` and `scripted.py` are copied
unchanged from Izat's `experiments/mujoco_push_t/` at `{IZAT_COMMIT}` and checked by SHA-256.
""")
files = {"scripted_bc.py": (HERE / "scripted_bc.py").read_text(encoding="utf-8").replace("\r\n", "\n").rstrip() + "\n",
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
for name in (TRAIN_FILE, VAL_FILE):
    src = DATA / name
    if not src.exists():
        raise FileNotFoundError(f"Upload {name} to {DATA} first (see the top of the notebook).")
    if not (local / name).exists() or (local / name).stat().st_size != src.stat().st_size:
        shutil.copy2(src, local / name)
    print(name, f"{(local / name).stat().st_size / 1e6:.0f} MB")
TRAIN_NPZ, VAL_NPZ = local / TRAIN_FILE, local / VAL_FILE
run([PY, "-c", f"import numpy as np; d = np.load('{TRAIN_NPZ}'); assert 'overlap' in d.files, "
     "'old pack without per-step overlap: upload the repacked files'; print('train episodes', len(d['ep_success_end']), "
     "'successful', int(d['ep_success_end'].sum()), 'transitions', len(d['actions']))"])
""")

md("""
## 5. Train each variant (GPU)

Prints validation MSE (next action) every 5,000 iterations and saves `best.pt` (lowest validation MSE) and `last.pt`.
A variant whose `best.pt` and `last.pt` are already in its run folder is skipped.
""")
code("""
for variant, extra in VARIANTS.items():
    vdir = RUN / variant
    vdir.mkdir(exist_ok=True)
    if (vdir / "best.pt").exists() and (vdir / "last.pt").exists():
        print(variant, ": checkpoints already in", vdir, "- skipping training")
        continue
    print(f"\\n=== training {variant}: {extra}")
    run([PY, BC_PY, "train", "--train", TRAIN_NPZ, "--val", VAL_NPZ, "--out", WORK / "run" / variant,
         "--iters", ITERATIONS, "--hidden", HIDDEN, "--selection", SELECTION, "--val-selection", VAL_SELECTION, *extra],
        show=r"^(train:|iter +\\d*0000 )")
    for name in ("best.pt", "last.pt", "history.json", "config.json"):
        shutil.copy2(WORK / "run" / variant / name, vdir / name)
""")

md("""
## 6. Closed-loop evaluation at 15 s (CPU workers)

Same starts for every policy: seed base `EVAL_SEED`, `EVAL_PER_QUADRANT` per quadrant.
""")
code("""
def evaluate(out, *extra):
    if out.exists():
        print("already evaluated:", out)
    else:
        run([PY, BC_PY, "eval", "--env-dir", WORK, "--out", out, "--seed", EVAL_SEED,
             "--per-quadrant", EVAL_PER_QUADRANT, *extra], show=r"^(bc|script|  Q)")
    return json.loads(out.read_text())["summary"]

results = {}
if EVAL_SCRIPT_REFERENCE:
    results["script (reference)"] = evaluate(RUN / "eval_script.json", "--policy", "script")
for variant in VARIANTS:
    for ckpt in ("best", "last") if EVAL_LAST else ("best",):
        print(f"\\n=== {variant} {ckpt}.pt")
        results[f"{variant} {ckpt}"] = evaluate(RUN / variant / f"eval_{ckpt}.json",
                                                "--checkpoint", RUN / variant / f"{ckpt}.pt")
""")

md("## 7. Summary")
code("""
print(f"{'policy':<28} {'val MSE':>8} {'end':>8} {'reached':>8}   Q1   Q2   Q3   Q4  final overlap")
for name, s in results.items():
    variant = name.split()[0]
    mse = ""
    if (RUN / variant / "history.json").exists():
        mse = f"{min(h['val_mse'] for h in json.loads((RUN / variant / 'history.json').read_text())):.5f}"
    o = s["overall"]
    per_q = "  ".join(f"{s['quadrants'][str(q)]['success_end']:>3}" for q in (1, 2, 3, 4))
    print(f"{name:<28} {mse:>8} {o['success_end']:>4}/{o['episodes']:<3} {o['success_once']:>4}/{o['episodes']:<3} "
          f"{per_q}  {o['mean_final_overlap']:.3f}")
(RUN / "summary.json").write_text(json.dumps(results, indent=2))
print("\\nrun 1 for comparison: 0/100 (best and last). Saved", RUN / "summary.json")
""")

nb = new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"},
                                         "accelerator": "GPU", "colab": {"provenance": []}})
OUT.parent.mkdir(parents=True, exist_ok=True)
nbformat.write(nb, OUT)
print("wrote", OUT)

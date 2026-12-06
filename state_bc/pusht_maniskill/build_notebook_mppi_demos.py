"""Build notebooks/pusht_maniskill/Generate_PushT_MPPI_Demos.ipynb: sharded, resumable generation of MPPI demonstrations for the BC teacher.

Each teammate runs one or more shards (set SHARDS in the first cell) on their own Colab account; batches are saved to Drive as they
finish and skipped on restart. When all shards are done, anyone runs the notebook with MODE = "merge" to produce the
training files. Rerun after changing scripted_pusher/mppi/*.py or the cells below:
    python state_bc/pusht_maniskill/build_notebook_mppi_demos.py
"""

import base64
import hashlib
import subprocess
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OUT = REPO / "notebooks" / "pusht_maniskill" / "Generate_PushT_MPPI_Demos.ipynb"
JIMMY_COMMIT = "c87d8ae3669c10894d765df2d0dd4b61c010e272"
MPPI_DIR = HERE / "scripted_pusher" / "mppi"


def git_show(path: str) -> bytes:
    return subprocess.run(["git", "-C", str(REPO), "show", f"{JIMMY_COMMIT}:{path}"],
                          check=True, capture_output=True).stdout


cells = []
md = lambda s: cells.append(new_markdown_cell(s.strip()))  # noqa: E731
code = lambda s: cells.append(new_code_cell(s.strip()))  # noqa: E731

md("""
# Generate MPPI demonstrations for the BC teacher (v2)

The non-RL expert is sampling-based MPC (MPPI, 512 samples × 12-step horizon) with pilot 2's fixes and pilot 3's second
fine-alignment stage. In pilot 3 (T4, 64 episodes) it held the goal at the end of 47% of episodes (48% reached it at some
point), with a median final error of 0.6 cm and 1°.

**Plan:** 4 shards × (1,024 training + 64 validation episodes) = 4,096 training and 256 validation episodes, 100 steps each.
Training episodes cycle action noise 0 / 0.1 / 0.2 / 0.3 per batch, as in run 4 (the noisy action is executed, the
expert's clean action is the label). Validation episodes are noise-free. Goals cover all four quadrants. Seeds depend only on
the shard and batch, so shards never overlap with each other or with the evaluation seeds.

**How to run**
1. Set `SHARDS` in the next cell: e.g. `[0]` if each teammate takes one shard, or `[0, 1]` / `[0, 1, 2, 3]` to run several
   shards one after another on one runtime. Two runtimes must never run the same shard at the same time.
2. **Runtime → Change runtime type → GPU**: A100 is fastest, then L4, then T4. Then **Run all**.
3. **8 episodes per batch (4,096 simulator copies), always.** That is the size every working pilot used. The first real run
   used 16 (8,192 copies) and every episode failed (0% success, as if the T was barely pushed), so larger sizes are refused.
4. **Health check:** once a shard has 16 noise-free episodes (the first two validation batches, about 4 minutes on an L4), it
   stops with an error if fewer than 10% of them ever reached the goal (pilot 3: 48%). Watch the first lines anyway: at-end
   success should be roughly 30–60% per batch, and median end around 1 cm, not 10+ cm.
5. Measured per episode with 8 per batch: about 26 s on a T4 (about 8 h per shard) and about 15.6 s on an L4 (about 4.7 h per
   shard). Keep the tab open. If the runtime disconnects, just **Run all** again: finished batches are on Drive and are
   skipped, so at most one batch is lost.

**Drive:** everything goes to `MyDrive/182_final_project/state_bc/mppi_demos/`. For teammates' shards to land in the same
place, `182_final_project` must be the shared team folder (added to each person's Drive as a shortcut). Otherwise, send your
`shard{k}` folder to whoever runs the merge.

**When all shards are done:** set `MODE = "merge"` and Run all (a CPU runtime is enough, about a minute). This writes
`mppi_train.npz`, `mppi_train_near.npz` (only episodes that ended within 1 cm and 10°) and `mppi_val.npz` to
`mppi_demos/data/`, in the same format as run 4's expert data, so the BC trainer reads them unchanged.
""")

code(f"""
SHARDS = [0]                     # shards this runtime generates, in order; never run one shard on two runtimes at once
MODE = "generate"                # "generate" (GPU) or "merge" (after all shards are done; CPU is fine)

TRAIN_EPISODES = 1024            # per shard
VAL_EPISODES = 64                # per shard, noise-free
EPISODES_PER_BATCH = 8           # episodes run in lockstep, 512 simulator copies each; 8 is the validated size (see above)
PROBE_SIZES = [8]                # only used if EPISODES_PER_BATCH = "auto"; sizes above 8 are refused by the generator
N_SHARDS = 4

from pathlib import Path
import os, sys, json, re, subprocess, datetime, shlex, shutil, base64, hashlib
assert MODE in ("generate", "merge") and SHARDS and all(k in range(N_SHARDS) for k in SHARDS)
MANISKILL_COMMIT = "a4a4f9272ad64b1564035874b605ceb687b63ed8"  # v3.0.1, same as the teacher notebooks
MS_ROOT = Path("/content/ManiSkill")
WORK_ROOT = Path("/content/pusht_state_bc")
WORK_ROOT.mkdir(parents=True, exist_ok=True)
DRIVE_BASE = Path("/content/drive/MyDrive/182_final_project/state_bc")
JIMMY_COMMIT = "{JIMMY_COMMIT}"
SESSION = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + ("_shards" + "-".join(map(str, SHARDS)) if MODE == "generate" else "_merge")
if MODE == "generate":
    subprocess.run(["nvidia-smi"], check=True)
""")

md("## 1. Drive and logging")
code("""
from google.colab import drive
drive.mount("/content/drive")
DEMOS = DRIVE_BASE / "mppi_demos"
DATA_DIR = DEMOS / "data"
LOG_DIR = DEMOS / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
LOG = LOG_DIR / f"{SESSION}.log"
print("Demos folder:", DEMOS, "| log:", LOG)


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

md("## 2. Install ManiSkill v3.0.1 under Python 3.11 (generate mode only; same as the other notebooks)")
code("""
if MODE == "generate":
    run(["apt-get", "update", "-qq"])
    run(["apt-get", "install", "-y", "-qq", "libvulkan1", "libvulkan-dev", "vulkan-tools", "libglvnd-dev"])
    if not (MS_ROOT / ".git").exists():
        run(["git", "clone", "https://github.com/mani-skill/ManiSkill.git", MS_ROOT])
    run(["git", "-C", MS_ROOT, "checkout", "--detach", MANISKILL_COMMIT])
    assert subprocess.check_output(["git", "-C", str(MS_ROOT), "rev-parse", "HEAD"], text=True).strip() == MANISKILL_COMMIT

    run([sys.executable, "-m", "pip", "install", "-q", "uv==0.9.11"])
    TRAIN_ENV = WORK_ROOT / "python311"
    TRAIN_PY = TRAIN_ENV / "bin/python"
    if not TRAIN_PY.exists():
        run([sys.executable, "-m", "uv", "venv", "--python", "3.11", "--seed", TRAIN_ENV])
    constraints = WORK_ROOT / "constraints.txt"
    constraints.write_text("numpy==1.26.4\\nopencv-python==4.11.0.86\\nsapien==3.0.3\\ntorch==2.6.0\\n")
    run([TRAIN_PY, "-m", "pip", "install", "-q", "torch==2.6.0", "--index-url", "https://download.pytorch.org/whl/cu124"])
    run([TRAIN_PY, "-m", "pip", "install", "-q", "--constraint", constraints, "-e", MS_ROOT, "numpy", "sapien", "h5py", "tyro"])

    for filename, library, vulkan in [
        ("/usr/share/vulkan/icd.d/nvidia_icd.json", "libGLX_nvidia.so.0", True),
        ("/usr/share/glvnd/egl_vendor.d/10_nvidia.json", "libEGL_nvidia.so.0", False),
    ]:
        path = Path(filename)
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            icd = {"library_path": library}
            if vulkan:
                icd["api_version"] = "1.2.155"
            path.write_text(json.dumps({"file_format_version": "1.0.0", "ICD": icd}))
    os.environ["VK_ICD_FILENAMES"] = "/usr/share/vulkan/icd.d/nvidia_icd.json"
    os.environ["MS_SKIP_ASSET_DOWNLOAD_PROMPT"] = "1"
    os.environ["PYTHONUNBUFFERED"] = "1"
    run([TRAIN_PY, "-c", "import torch, sapien, mani_skill, pytorch_kinematics; print('torch', torch.__version__, 'mani_skill', "
         "mani_skill.__version__); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"])
else:
    print("merge mode: skipping the install")
""")

md(f"""
## 3. Write the modules

`mppi_gpu.py` and `generate_demos.py` are this repo's `state_bc/pusht_maniskill/scripted_pusher/mppi/` files. `pusht_vargoal.py` and its
arm-pose library are copied unchanged from Jimmy's branch at `{JIMMY_COMMIT[:7]}`, checked by SHA-256.
""")
for name in ("mppi_gpu.py", "generate_demos.py"):
    cells.append(new_code_cell(f"%%writefile /content/pusht_state_bc/{name}\n"
                               + (MPPI_DIR / name).read_text(encoding="utf-8").rstrip() + "\n"))
vargoal = git_show("state_rl/pusht_vargoal.py").decode("utf-8").replace("\r\n", "\n").rstrip()
cells.append(new_code_cell("%%writefile /content/pusht_state_bc/pusht_vargoal.py\n"
                           f"# Copied unchanged from jimmy-state-rl:state_rl/pusht_vargoal.py at {JIMMY_COMMIT[:7]}\n{vargoal}\n"))
npz = git_show("state_rl/assets/tip_start_qpos.npz")
b64 = base64.b64encode(npz).decode("ascii")
wrapped = "\n".join(b64[i:i + 4096] for i in range(0, len(b64), 4096))
code(f'''
# Jimmy's arm-pose library (base64), from jimmy-state-rl at {JIMMY_COMMIT[:7]}
TIP_LIBRARY = ("{hashlib.sha256(npz).hexdigest()}", """
{wrapped}
""")
data = base64.b64decode("".join(TIP_LIBRARY[1].split()))
assert hashlib.sha256(data).hexdigest() == TIP_LIBRARY[0], "tip_start_qpos.npz: SHA-256 mismatch"
(WORK_ROOT / "assets").mkdir(exist_ok=True)
(WORK_ROOT / "assets" / "tip_start_qpos.npz").write_bytes(data)
MPPI_PY, GEN_PY = WORK_ROOT / "mppi_gpu.py", WORK_ROOT / "generate_demos.py"
code_dir = DEMOS / "code"
code_dir.mkdir(parents=True, exist_ok=True)
for name in ("mppi_gpu.py", "generate_demos.py", "pusht_vargoal.py"):
    shutil.copy2(WORK_ROOT / name, code_dir / name)
''')

md("""
## 4. Self-check on the GPU (generate mode)

Every simulator copy must match its episode's real state after a reset and after a few steps (both differences 0.0), and
copies must share their episode's goal. Stop here if not.
""")
code("""
if MODE == "generate":
    run([TRAIN_PY, MPPI_PY, "--self-check", "--episodes-per-batch", 2, "--samples", 8, "--horizon", 4,
         "--out", WORK_ROOT / "self_check"], cwd=WORK_ROOT)
""")

md("""
## 5. Generate the shards (resumable)

Validation batches run first (noise-free), then training batches; each printed line is one finished batch of 8 episodes. The
health check runs after the first 16 noise-free episodes and stops the run if the expert is not working. If the runtime dies,
Run all again: it continues from the first unfinished batch. If a shard folder is left over from the failed 16-per-batch run,
the generator refuses to resume it: delete `mppi_demos/shard{k}` on Drive first.
""")
code("""
def saved_batch_size(k):
    path = DEMOS / f"shard{k}" / "settings.json"
    return json.loads(path.read_text())["episodes_per_batch"] if path.exists() else None

def speed_test():
    best, timings = None, {}
    for e in PROBE_SIZES:
        probe = WORK_ROOT / f"probe_E{e}"
        shutil.rmtree(probe, ignore_errors=True)
        try:
            run([TRAIN_PY, GEN_PY, "run", "--shard", 0, "--train-episodes", e, "--val-episodes", 0, "--episodes-per-batch", e,
                 "--steps", 10, "--out", probe], show=r"^shard", cwd=WORK_ROOT)
        except RuntimeError as err:
            print(f"{e} episodes per batch failed (likely GPU memory); stopping the speed test.\\n{str(err)[-300:]}")
            break
        meta = json.loads(next(probe.glob("shard0/train/batch*.json")).read_text())
        timings[e] = meta["seconds"] * 10 / e                    # seconds per 100-step episode
        print(f"{e:>3} episodes per batch: about {timings[e]:.1f} s per episode")
        if best is None or timings[e] < timings[best]:
            best = e
    if best is None:
        raise RuntimeError("the speed test could not run any batch size")
    per_shard = timings[best] * (TRAIN_EPISODES + VAL_EPISODES) / 3600
    print(f"\\nusing {best} episodes per batch: about {timings[best]:.1f} s per episode, about {per_shard:.1f} h per shard "
          f"({torch_gpu})")
    return best

if MODE == "generate":
    torch_gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True).strip()
    for k in SHARDS:
        E = saved_batch_size(k)
        if E is not None:
            print(f"shard {k}: resuming with its saved batch size, {E} episodes per batch")
        elif EPISODES_PER_BATCH == "auto":
            E = speed_test() if "E_AUTO" not in globals() else E_AUTO
            E_AUTO = E
        else:
            E = int(EPISODES_PER_BATCH)
        shard_dir = DEMOS / f"shard{k}"
        done = len(list(shard_dir.glob("*/batch*.json")))
        total = -(-TRAIN_EPISODES // E) + -(-VAL_EPISODES // E)
        print(f"shard {k}: {done}/{total} batches already on Drive")
        run([TRAIN_PY, GEN_PY, "run", "--shard", k, "--train-episodes", TRAIN_EPISODES, "--val-episodes", VAL_EPISODES,
             "--episodes-per-batch", E, "--out", DEMOS], show=r"^shard", cwd=WORK_ROOT)
""")

md("## 6. Shard summary")
code("""
import numpy as np
for k in range(N_SHARDS):
    metas = [json.loads(p.read_text()) for p in sorted((DEMOS / f"shard{k}").glob("*/batch*.json"))]
    if not metas:
        print(f"shard {k}: nothing yet"); continue
    eps = [e for m in metas for e in m["episodes"]]
    sec = sum(m["seconds"] for m in metas)
    print(f"shard {k}: {len(eps)} episodes | success-at-end {np.mean([e['success_at_end'] for e in eps]):.0%} | "
          f"median end {np.median([e['end_cm'] for e in eps]):.1f} cm, {np.median([e['end_deg'] for e in eps]):.0f} deg | "
          f"within 1 cm & 10 deg {np.mean([e['end_cm'] < 1 and e['end_deg'] < 10 for e in eps]):.0%} | "
          f"{sec / len(eps):.1f} s/episode")
""")

md("""
## 7. Merge all shards (merge mode)

Writes `mppi_train.npz`, `mppi_train_near.npz` and `mppi_val.npz` (+ `.json` sidecars with per-episode goal, quadrant, noise,
success and final error) to `mppi_demos/data/`. Use them in the BC teacher notebook in place of the PPO expert data:
`--train-data mppi_train.npz --val-data mppi_val.npz`.
""")
code("""
if MODE == "merge":
    missing = [k for k in range(N_SHARDS) if not list((DEMOS / f"shard{k}").glob("train/batch*.json"))]
    if missing:
        print("WARNING: no training batches yet for shards", missing, "- merging what exists")
    run([sys.executable, GEN_PY, "merge", "--demos", DEMOS, "--out", DATA_DIR])
""")

nb = new_notebook(cells=cells, metadata={
    "accelerator": "GPU",
    "colab": {"gpuType": "T4", "provenance": []},
    "kernelspec": {"display_name": "Python 3", "name": "python3"},
    "language_info": {"name": "python"},
})
nbformat.validate(nb)
nbformat.write(nb, OUT)
print("wrote", OUT, f"({OUT.stat().st_size / 1e6:.2f} MB, {len(cells)} cells)")

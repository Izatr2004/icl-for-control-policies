"""Build notebooks/Train_OCBench_Block_PPO.ipynb: PPO on OCBench block-lite-single (task 1) with random goals.

Embeds state_bc/ocbench_block/ppo.py. Rerun after changing it or the cells below:
    python state_bc/build_notebook_ocbench_ppo.py
"""

from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
OUT = REPO / "notebooks" / "Train_OCBench_Block_PPO.ipynb"
OCBENCH_COMMIT = "ab6a2c2602b9ac2196e786aea7b7fab2fe779d98"

cells = []
md = lambda s: cells.append(new_markdown_cell(s.strip()))  # noqa: E731
code = lambda s: cells.append(new_code_cell(s.strip()))  # noqa: E731

md("""
# PPO on OCBench block-lite-single (task 1), random goals

**Why this task:** our Push-T script was adapted from OCBench to a new task, so we are repeating the pipeline
(scripted demos → PPO teacher → BC / ICL transformers) on a task OCBench supports out of the box.

**Task:** `block-lite-single-task1-v0`. A UR5e with a gripper moves one cube to a target. 10 Hz, at most 200 steps.
Success means the cube's centre is within 4 cm of the target, and the episode ends on success. **Change from stock:** the
stock task always puts the target at (0.425, 0). Here each episode draws the target uniformly over the table's target
area (x 0.20–0.62, y −0.55 to 0.55, four quadrants around (0.425, 0)). It is written into the target mocap after every
reset (no OCBench patch needed). The scripted demos (`state_bc/ocbench_block/collect.py`) use the same goals; OCBench's
scripted expert succeeds 96% of the time.

**Policy:** input is OCBench's 28-D state observation plus the goal and the block-to-goal offset (32-D). Output is the 7
normalized joint/gripper deltas, the same action space as the scripted demos. Network: MLP 3 × 256, tanh, Gaussian
with learned std; observations normalized by running stats.

**Reward:** 10 for success, plus potential shaping 10 · ΔΦ with Φ = −(|gripper − cube| + 2 |cube_xy − goal|). Time-limit
truncations are bootstrapped.

**PPO:** 1,024 MuJoCo Warp worlds on the GPU, 32-step rollouts (32k transitions per update), 5 epochs, 8 minibatches,
lr 3e-4 with linear decay, γ 0.99, λ 0.95, clip 0.2.

**Evaluation:** every `EVAL_EVERY` updates, the deterministic policy runs on 1,024 fixed starts and goals; success is
reported overall and per quadrant.

**How to run**
1. **Runtime → Change runtime type → GPU** (A100 or L4 is faster; T4 works). Then **Run all**.
2. Training writes `last.pt` every `SAVE_EVERY` updates to Drive. If Colab disconnects, **Run all** again with the same
   `RUN_NAME` and it resumes from `last.pt`.

Everything (config, `history.jsonl`, checkpoints, log, code) goes to
`MyDrive/182_final_project/state_bc/ocbench_block/runs/<RUN_NAME>/`.
""")

code(f"""
RUN_NAME = "ppo_run1"
TOTAL_STEPS = 200_000_000     # environment steps (all worlds); resumable, so stopping early is fine
NWORLD = 1024
NUM_STEPS = 32                # rollout length per world per update
EVAL_EVERY = 25               # updates between evaluations (1 update = NWORLD * NUM_STEPS steps)
SAVE_EVERY = 25
EXTRA_ARGS = []               # e.g. ["--ent-coef", 0.001, "--hidden", 512]

from pathlib import Path
import os, sys, json, re, subprocess, datetime, shlex, shutil
OCBENCH_COMMIT = "{OCBENCH_COMMIT}"
WORK = Path("/content/ocbench_ppo")
WORK.mkdir(parents=True, exist_ok=True)
DRIVE_ROOT = Path("/content/drive/MyDrive/182_final_project/state_bc/ocbench_block")
SESSION = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + RUN_NAME
if shutil.which("nvidia-smi"):
    subprocess.run(["nvidia-smi", "-L"])
else:
    raise RuntimeError("No GPU. Runtime -> Change runtime type -> GPU, then Run all again.")
""")

md("## 1. Drive and logging")
code("""
from google.colab import drive
drive.mount("/content/drive")
RUN = DRIVE_ROOT / "runs" / RUN_NAME
LOG_DIR = DRIVE_ROOT / "logs"
for d in (RUN, LOG_DIR):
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
## 2. Install MuJoCo, MuJoCo Warp and OCBench under Python 3.11

Versions match the ones used to collect the scripted demos (mujoco 4.0.1; mujoco-warp 4.0.1, since 4.1 renamed a field
OCBench reads).
""")
code("""
run([sys.executable, "-m", "pip", "install", "-q", "uv==0.9.11"])
VENV = WORK / "python311"
PY = VENV / "bin/python"
if not PY.exists():
    run([sys.executable, "-m", "uv", "venv", "--python", "3.11", "--seed", VENV])
run([sys.executable, "-m", "uv", "pip", "install", "-q", "--python", PY, "torch==2.6.0", "--index-url",
     "https://download.pytorch.org/whl/cu124"])
run([sys.executable, "-m", "uv", "pip", "install", "-q", "--python", PY,
     f"ocbench @ git+https://github.com/seohongpark/ocbench.git@{OCBENCH_COMMIT}",
     "mujoco==4.0.1", "mujoco-warp==4.0.1", "warp-lang==1.20.0", "dm-control==1.0.52", "gymnasium"])
os.environ["PYTHONUNBUFFERED"] = "1"
run([PY, "-c", "import torch, mujoco, mujoco_warp, warp as wp, ocbench; wp.init(); "
     "print('torch', torch.__version__, '| cuda', torch.cuda.is_available(), '| mujoco', mujoco.__version__, "
     "'| warp devices', wp.get_devices())"])
""")

md("## 3. Write the code (`state_bc/ocbench_block/ppo.py`)")
ppo_text = (HERE / "ocbench_block" / "ppo.py").read_text(encoding="utf-8").replace("\r\n", "\n").rstrip() + "\n"
cells.append(new_code_cell(f"%%writefile /content/ocbench_ppo/ppo.py\n{ppo_text}"))
code("""
(RUN / "code").mkdir(exist_ok=True)
shutil.copy2(WORK / "ppo.py", RUN / "code" / "ppo.py")
print("code saved to", RUN / "code")
""")

md("""
## 4. Train

Prints one JSON line per update: `train_success` is the fraction of episodes that finished in that update with success
(stochastic policy); `eval` appears every `EVAL_EVERY` updates (deterministic policy, 1,024 fixed starts and goals).
`sps` is environment steps per second.
""")
code("""
args = [PY, WORK / "ppo.py", "--out", RUN, "--nworld", NWORLD, "--num-steps", NUM_STEPS,
        "--total-steps", TOTAL_STEPS, "--eval-every", EVAL_EVERY, "--save-every", SAVE_EVERY, *EXTRA_ARGS]
if (RUN / "last.pt").exists():
    args += ["--resume", RUN / "last.pt"]
    print("resuming from", RUN / "last.pt")
run(args, show=r'^\\{|Error|error|Traceback')
""")

md("## 5. Learning curve")
code("""
import matplotlib.pyplot as plt
rows = [json.loads(l) for l in (RUN / "history.jsonl").read_text().splitlines() if l.strip()]
ev = [r for r in rows if "eval" in r]
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].plot([r["steps"] / 1e6 for r in rows], [r["train_success"] or 0 for r in rows], lw=0.8, label="train (stochastic)")
ax[0].plot([r["steps"] / 1e6 for r in ev], [r["eval"]["success"] for r in ev], "o-", label="eval (deterministic)")
ax[0].set_xlabel("env steps (M)"); ax[0].set_ylabel("success"); ax[0].legend(); ax[0].grid(alpha=.3)
for q in "1234":
    ax[1].plot([r["steps"] / 1e6 for r in ev], [r["eval"]["per_quadrant"][q] for r in ev], label=f"Q{q}")
ax[1].set_xlabel("env steps (M)"); ax[1].set_ylabel("eval success"); ax[1].legend(); ax[1].grid(alpha=.3)
plt.tight_layout(); plt.savefig(RUN / "learning_curve.png", dpi=120); plt.show()
if ev:
    best = max(ev, key=lambda r: r["eval"]["success"])
    print("best eval:", best["update"], best["eval"], "| last:", ev[-1]["eval"])
""")

nb = new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"},
                                         "accelerator": "GPU", "colab": {"provenance": []}})
OUT.parent.mkdir(exist_ok=True)
nbformat.write(nb, OUT)
print("wrote", OUT)

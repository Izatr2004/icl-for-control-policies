"""Build notebooks/ocbench_block/Pilot_OCBench_Block_PPO.ipynb: short (20M-step) PPO pilots compared against run 2's curve,
so a configuration is only trained for 200M steps once it is clearly ahead early.

Reuses the Drive/logging, install and ppo.py cells of the main notebook (built first by
build_notebook_ocbench_ppo.py). Rerun after changing ppo.py or the cells below:
    python state_bc/ocbench_block/build_notebook_ocbench_ppo_pilot.py
"""

import runpy
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
runpy.run_path(str(HERE / "build_notebook_ocbench_ppo.py"), run_name="__main__")  # refresh main notebook + ppo.py
main = nbformat.read(REPO / "notebooks" / "ocbench_block" / "Train_OCBench_Block_PPO.ipynb", 4)
OUT = REPO / "notebooks" / "ocbench_block" / "Pilot_OCBench_Block_PPO.ipynb"
OCBENCH_COMMIT = "ab6a2c2602b9ac2196e786aea7b7fab2fe779d98"


def find(prefix):
    hits = [c for c in main.cells if c.source.startswith(prefix)]
    assert len(hits) == 1, prefix
    return hits[0]


cells = []
md = lambda s: cells.append(new_markdown_cell(s.strip()))  # noqa: E731
code = lambda s: cells.append(new_code_cell(s.strip()))  # noqa: E731

md("""
# PPO pilots on OCBench block-lite-single: is a configuration worth 200M steps?

**Why:** run 2 (`ppo_run2_a_base`) took about 6 h on an L4 for 200M steps and finished at **19%** success (scripted
expert: 96%). Its early curve is the reference. A new configuration runs here for only `PILOT_STEPS` (20M, about
40 min on an L4) and is compared with run 2 at the same step counts. Only a configuration that is clearly ahead goes to
the full run in `Train_OCBench_Block_PPO.ipynb`.

**Early signals.** Success stays near 0 for a long time (run 2: 1.0% at 19.7M), so evaluations also report the
fraction of episodes ending within 8 cm / 15 cm of the goal and the median final distance. These move earlier than
success.

**Candidates (all with a constant learning rate; run 2 decayed it to 0):**
- `prec`: adds a sharp near-goal term to the shaping potential, 3·exp(−|cube − goal| / 3 cm), plus
  1·exp(−|gripper − cube| / 3 cm). Run 2's linear shaping gave the same reward per cm everywhere, and the policy got
  the cube to about 15 cm but rarely inside 4 cm.
- `prec_ent`: `prec` plus a small entropy bonus (5e-4). Run 2's action noise collapsed from 0.61 to 0.28 within 26M
  steps.
- `bc_prec`: `prec`, but the actor and its input normalizer start from BC trained on the scripted demos
  (`state_bc/ocbench_block/bc.py --history 0`). Starting noise is std 0.2, the normalizer stays frozen, and the first
  20 updates train only the critic. Skipped if `BC_INIT` is not on Drive. **Disabled for now:** BC run 1 scores 0/200 in the simulator.

**How to run:** Runtime → GPU (L4 or A100) → Run all. Each candidate saves to
`MyDrive/182_final_project/state_bc/ocbench_block/runs/<PILOT_NAME>_<candidate>/` and resumes after a disconnect.
The last cell prints the comparison and a recommendation.
""")

code(f"""
PILOT_NAME = "pilot1"
PILOT_STEPS = 20_000_000
NWORLD = 4096
NUM_STEPS = 16
EVAL_EVERY = 25               # updates (~1.6M steps) between evaluations
SAVE_EVERY = 25
MAX_CRASH_RESUMES = 3
REFERENCE = "ppo_run2_a_base" # run 2: 200M steps, 19.2% final
BC_INIT = "bc/bc_run1_mlp.pt"  # relative to DRIVE_ROOT; bc.py --history 0 checkpoint
PREC = ["--w-prec", 3.0, "--w-reach-prec", 1.0]
CANDIDATES = [
    ("prec", PREC),
    ("prec_ent", PREC + ["--ent-coef", 0.0005]),
    # ("bc_prec", PREC + ["--init-from", "BC_INIT", "--freeze-norm", "--critic-warmup", 20, "--init-log-std", -1.6]),
    #   ^ disabled: BC run 1 scores 0/200, so starting PPO from it would not help
]

from pathlib import Path
import os, sys, json, re, subprocess, datetime, shlex, shutil
OCBENCH_COMMIT = "{OCBENCH_COMMIT}"
WORK = Path("/content/ocbench_ppo")
WORK.mkdir(parents=True, exist_ok=True)
DRIVE_ROOT = Path("/content/drive/MyDrive/182_final_project/state_bc/ocbench_block")
SESSION = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + PILOT_NAME
if shutil.which("nvidia-smi"):
    subprocess.run(["nvidia-smi", "-L"])
else:
    raise RuntimeError("No GPU. Runtime -> Change runtime type -> GPU, then Run all again.")
""")

for prefix in ("## 1. Drive and logging", "from google.colab import drive", "## 2. Install", "run([sys.executable",
               "## 3. Write the code", "%%writefile /content/ocbench_ppo/ppo.py"):
    c = find(prefix)
    cells.append(new_code_cell(c.source) if c.cell_type == "code" else new_markdown_cell(c.source))

md("""
## 4. Pilots

One JSON line per update; `eval` lines (every `EVAL_EVERY` updates) include `within_8cm`, `within_15cm` and
`median_final_cm`.
""")
code("""
for name, extra in CANDIDATES:
    RUN = RUNS / f"{PILOT_NAME}_{name}"
    if (RUN / "done.txt").exists():
        print(f"[{name}] already finished"); continue
    extra = [str(DRIVE_ROOT / BC_INIT) if x == "BC_INIT" else x for x in extra]
    if "--init-from" in extra and not (DRIVE_ROOT / BC_INIT).exists():
        print(f"[{name}] skipped: {DRIVE_ROOT / BC_INIT} not found"); continue
    RUN.mkdir(parents=True, exist_ok=True)
    (RUN / "code").mkdir(exist_ok=True)
    shutil.copy2(WORK / "ppo.py", RUN / "code" / "ppo.py")
    print(f"\\n===== pilot {name}: {extra} =====", flush=True)
    args = [PY, WORK / "ppo.py", "--out", RUN, "--nworld", NWORLD, "--num-steps", NUM_STEPS,
            "--total-steps", PILOT_STEPS, "--eval-every", EVAL_EVERY, "--save-every", SAVE_EVERY,
            "--gate-steps", 0, "--lr-schedule", "const", *extra]
    for tries in range(MAX_CRASH_RESUMES + 1):
        resume = ["--resume", RUN / "last.pt"] if (RUN / "last.pt").exists() else []
        try:
            run(args + resume, show=r'"eval"|EARLY STOP|initialized|Error|error|Traceback')
            break
        except RuntimeError as err:
            print(f"[{name}] crashed (try {tries + 1}): {str(err).splitlines()[-1]}", flush=True)
            if tries == MAX_CRASH_RESUMES:
                raise
""")

md("""
## 5. Compare with run 2 and decide

Run 2 at matching steps (GPU eval, 1,024 starts; success only, since run 2 predates the distance metrics). Run 2's
distance metrics at 19.7M / 200M come from a CPU re-evaluation of its checkpoints (120 episodes) and are listed in
the README. Run 2 at 19.7M: 0–1% success, 0.8% within 8 cm, **13% within 15 cm, median final distance 33 cm**;
at 200M: 16% / 22% / 49% / 15 cm. **Rule:** a candidate is worth a full run if at about 20M it has at least 3× run 2's
success (≥ 3%), or at least twice run 2's within-15 cm rate (≥ 27%) with a median final distance ≤ 25 cm.
""")
code("""
def load_hist(run):
    p = RUNS / run / "history.jsonl"
    if not p.exists():
        return []
    rows = {}
    for l in p.read_text().splitlines():
        if l.strip():
            r = json.loads(l)
            if "eval" in r:
                rows[r["steps"]] = r  # resumed runs repeat some updates; keep the latest
    return [rows[k] for k in sorted(rows)]

ref = load_hist(REFERENCE)
def ref_at(steps):
    return min(ref, key=lambda r: abs(r["steps"] - steps))["eval"]["success"] if ref else float("nan")

import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
if ref:
    xs = [r["steps"] / 1e6 for r in ref if r["steps"] <= PILOT_STEPS * 1.3]
    ax[0].plot(xs, [r["eval"]["success"] for r in ref][:len(xs)], "k--", label="run 2 (reference)")
best = None
for name, _ in CANDIDATES:
    h = load_hist(f"{PILOT_NAME}_{name}")
    if not h:
        continue
    e = h[-1]["eval"]
    ax[0].plot([r["steps"] / 1e6 for r in h], [r["eval"]["success"] for r in h], "o-", label=name)
    ax[1].plot([r["steps"] / 1e6 for r in h], [r["eval"].get("within_8cm", float("nan")) for r in h], "o-", label=name)
    ratio = e["success"] / max(ref_at(h[-1]["steps"]), 1e-3)
    print(f"{name:10s} @ {h[-1]['steps']/1e6:5.1f}M: success {e['success']:.3f} (run 2 at same steps {ref_at(h[-1]['steps']):.3f}, "
          f"{ratio:.1f}x) | within 8 cm {e.get('within_8cm', float('nan')):.3f} | within 15 cm {e.get('within_15cm', float('nan')):.3f} "
          f"| median final {e.get('median_final_cm', float('nan')):.1f} cm")
    if best is None or e["success"] > best[1]:
        best = (name, e["success"], ratio)
ax[0].set_xlabel("env steps (M)"); ax[0].set_ylabel("eval success"); ax[0].legend(); ax[0].grid(alpha=.3)
ax[1].set_xlabel("env steps (M)"); ax[1].set_ylabel("eval: ended within 8 cm"); ax[1].legend(); ax[1].grid(alpha=.3)
plt.tight_layout(); plt.savefig(RUNS / f"{PILOT_NAME}_comparison.png", dpi=120); plt.show()
RUN2_AT_20M = dict(within_8cm=0.008, within_15cm=0.133, median_final_cm=33.1)  # CPU re-eval of run 2's 19.7M checkpoint
print("run 2 at 19.7M (CPU re-eval):", RUN2_AT_20M)
if best:
    name, s, ratio = best
    e = load_hist(f"{PILOT_NAME}_{name}")[-1]["eval"]
    ahead = (s >= 0.03 and ratio >= 3) or (e.get("within_15cm", 0) >= 2 * RUN2_AT_20M["within_15cm"]
                                          and e.get("median_final_cm", 99) <= 25)
    verdict = "worth a full 200M run" if ahead else "NOT clearly better than run 2; don't spend a full run on it"
    print(f"\\nbest pilot: {name} (success {s:.3f}, {ratio:.1f}x run 2) -> {verdict}")
    print("For the full run, put its flags in ATTEMPTS in Train_OCBench_Block_PPO.ipynb, e.g.:",
          dict(CANDIDATES)[name] + ["--lr-schedule", "const"])
""")

nb = new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"},
                                         "accelerator": "GPU", "colab": {"provenance": []}})
nbformat.write(nb, OUT)
print("wrote", OUT)

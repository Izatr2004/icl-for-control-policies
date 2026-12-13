"""Clifford reproduction of Jimmy's Kaggle Run B, kept separate from his weights."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys

from fair_design import REPLICA, OUT
from jimmy_15s_teacher import COMMIT, KAGGLE_RUN, state_actor
from protocol import write_json


ROOT = (OUT / REPLICA).resolve()
SOURCE = ROOT / "state_rl"
MS = Path(".local/ManiSkill").resolve()
MS_COMMIT = "a4a4f9272ad64b1564035874b605ceb687b63ed8"
PPO_PATH = "examples/baselines/ppo/ppo.py"
NOTEBOOK = "notebooks/Train_PushT_State_PPO_VarGoal15s_B_anneal.ipynb"
RUN_NAME = "vargoal_state_seed1_100M"
RUN = ROOT / "runs" / RUN_NAME
TOOL = SOURCE / "pusht_state_ppo.py"
IMPL = SOURCE / "run_ppo.py"
ENV_ID = "PushTVarGoal15s-v1"
TRAIN = [f"--env_id={ENV_ID}", "--seed=1", "--num_envs=512", "--num-steps=300",
         "--update_epochs=8", "--num_minibatches=32", "--gamma=0.99", "--total_timesteps=100000000",
         "--num_eval_envs=64", "--num_eval_steps=300", "--eval_freq=10", "--no-capture-video",
         "--anneal_lr", f"--exp-name={RUN_NAME}"]
EVAL = ["eval", "--run-dir", str(RUN), "--last", "25", "--episodes", "100",
        "--val-seed", "1001", "--test-seed", "5001", "--bar", "0.8", "--out", str(ROOT / "eval")]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def copy_pinned(path, data):
    if path.exists() and path.read_bytes() != data:
        raise ValueError(f"Different source already present at {path}")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        pending = path.with_suffix(path.suffix + ".tmp")
        pending.write_bytes(data)
        pending.replace(path)


def setup():
    files = {}
    def from_branch(rel):
        return subprocess.check_output(["git", "show", f"{COMMIT}:{rel}"])
    notebook = json.loads(from_branch(NOTEBOOK))
    for i, filename in enumerate(("pusht_vargoal.py", "pusht_state_ppo.py", "run_ppo.py"), 6):
        src = from_branch("state_rl/"+filename)
        cell = "".join(notebook["cells"][i]["source"]).split("\n", 1)[1]
        assert src.decode().strip() == cell.strip()
        copy_pinned(SOURCE / filename, src)
        files[filename] = digest(src)
    asset = "assets/tip_start_qpos.npz"
    data = from_branch("state_rl/"+asset)
    copy_pinned(SOURCE / asset, data)
    files[asset] = digest(data)
    assert subprocess.check_output(["git", "-C", str(MS), "rev-parse", "HEAD"]).decode().strip() == MS_COMMIT
    ppo = subprocess.check_output(["git", "-C", str(MS), "show", f"{MS_COMMIT}:{PPO_PATH}"])
    copy_pinned(ROOT / "ppo.py", ppo)
    files["ppo.py"] = digest(ppo)
    setup_info = dict(source=REPLICA, origin="Clifford reproduction", github_commit=COMMIT, notebook=NOTEBOOK,
                      kaggle_reference=KAGGLE_RUN, maniskill_commit=MS_COMMIT, file_sha256=files,
                      packages={k: importlib.metadata.version(k) for k in ("torch", "mani_skill", "sapien")},
                      env_id=ENV_ID, training_args=TRAIN, evaluation_args=EVAL,
                      total_updates=651, expected_transitions=651 * 512 * 300,
                      selection="Maximize validation worst-quadrant reach, mean reach, then iteration. Test once.")
    write_json(ROOT / "protocol.json", setup_info)
    print(json.dumps(setup_info, indent=2))


def run(*args):
    env = os.environ.copy()
    # The files from Jimmy's notebook must register the 300-step environment.
    env.update(PUSHT_ENV_ID=ENV_ID, PYTHONPATH=str(SOURCE), PYTHONUNBUFFERED="1")
    cmd = [sys.executable, *map(str, args)]
    print("Launching", cmd, flush=True)
    result = subprocess.run(cmd, cwd=ROOT, env=env)
    if result.returncode in (-15, 75):
        raise SystemExit(75)
    result.check_returncode()


def latest():
    import torch
    for i in range(651, 0, -10):
        ckpt = RUN / f"ckpt_{i}.pt"
        adam = Path(str(ckpt)+".optim")
        if not (ckpt.exists() and adam.exists()):
            continue
        try:
            state_actor(ckpt.read_bytes(), "cpu")
            optimizer = torch.load(adam, weights_only=True, map_location="cpu")
            if not optimizer["param_groups"] or (i > 1 and not optimizer["state"]):
                raise ValueError("incomplete Adam state")
        except Exception as e:
            print("Skipping incomplete checkpoint", ckpt, e, flush=True)
            continue
        return i, ckpt
    return 1, None


def train():
    torch_source = ROOT / "ppo.py"
    start, checkpoint = latest()
    args = TRAIN.copy()
    if checkpoint and start > 1:
        # The baseline saves ckpt_N at the beginning of update N. Leave the
        # 651-update denominator intact so the LR does not warm-restart.
        program = torch_source.read_text()
        loop = "for iteration in range(1, args.num_iterations + 1):"
        assert program.count(loop) == 1
        program = program.replace(loop, f"global_step = {start-1} * args.batch_size\n"
                                 f"    for iteration in range({start}, args.num_iterations + 1):")
        torch_source = ROOT / f"resume_{start}.py"
        copy_pinned(torch_source, program.encode())
        args.append(f"--checkpoint={checkpoint}")
        print("Restoring weights, Adam and global annealing. Simulator and random streams restart.")
    with (ROOT / "attempts.jsonl").open("a") as f:
        print(json.dumps(dict(start_update=start, args=args, ppo_sha256=digest(torch_source.read_bytes()))), file=f)
    run(IMPL, torch_source, *args)
    state_actor((RUN / "final_ckpt.pt").read_bytes(), "cpu")
    assert len(list(RUN.glob("ckpt_*.pt"))) == 66


def evaluate():
    selection = ROOT / "eval/selection.json"
    if not selection.exists():
        run(TOOL, *EVAL)
    selected = json.loads(selection.read_text())
    assert selected["val_seed"] == 1001 and selected["test_seed"] == 5001
    assert selected["episodes_per_quadrant"] == 100
    val = json.loads((ROOT / "eval/val_results.json").read_text())
    assert len(val) == 25
    ckpt = Path(selected["selected"])
    assert ckpt.parent == RUN and any(row["checkpoint"] == str(ckpt) for row in val)
    payload = ckpt.read_bytes()
    state_actor(payload, "cpu")
    copy_pinned(ROOT / "teacher.pt", payload)
    record = dict(source=REPLICA, origin="Clifford reproduction of Jimmy's Run B recipe",
                  github_commit=COMMIT, kaggle_reference=KAGGLE_RUN, selected_checkpoint=ckpt.name,
                  file="teacher.pt", sha256=digest(payload), teacher_episode_seconds=15,
                  freeze_bar_passed=selected["passes_bar"], validation=selected["val"],
                  held_out_test=selected["test"], attempts=[json.loads(line) for line in
                  (ROOT / "attempts.jsonl").read_text().splitlines()])
    write_json(ROOT / "teacher.json", record)
    print("Selected reproduced teacher", ckpt.name, selected["test"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("prepare","check","preflight","train","select"))
    action = p.parse_args().action
    if action == "prepare":
        setup()
    elif action == "check":
        run(IMPL, ROOT / "ppo.py", "--help")
        run(TOOL, "eval", "--help")
    elif action == "preflight":
        run(TOOL, "preflight", "--num-envs", "16", "--out", ROOT)
        contract = json.loads((ROOT / "observation_contract.json").read_text())
        assert contract["max_episode_steps"] == 300 and contract["control_freq"] == 20
        assert all(contract["preflight"].values())
    elif action == "train":
        train()
    else:
        evaluate()

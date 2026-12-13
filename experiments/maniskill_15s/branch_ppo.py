"""Train the branch comparison and evaluate the same trials at 5 and 15 seconds."""
import argparse
import hashlib
import json
from pathlib import Path
import runpy
import subprocess
import sys
from zipfile import BadZipFile, ZipFile

import gymnasium as gym
import torch
from mani_skill.utils.wrappers.flatten import FlattenRGBDObservationWrapper
from evaluate import evaluate
from task import BRANCH_ENV_ID

ROOT = Path("runs/maniskill-branch-ppo")
BASELINE = Path(".local/ManiSkill/examples/baselines/ppo")
BATCH = 1024 * 100
# Updates in each stage, learning rate, reset on success. One state run and
# four camera stages approximate Neil's logged continuation boundaries.
STAGES = {
    "state": [(488, 3e-4, True)],
    "camera": [(488, 1e-4, True), (1235, 1e-4, True), (130, 3e-5, True), (175, 3e-5, False)],
}
JIMMY_COMMIT = "5f988cb20f32dade537cb8f476d727ed19085f05"
JIMMY_SHA256 = "430807142173472f7721a2c11768bb793b00e92c7178abb1d6ae811265ffe917"


def save_report(path, report):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(report, indent=2) + "\n")
    pending.replace(path)


def preflight(sim_backend="physx_cuda"):
    contract = {}
    for mode in ("state", "rgb"):
        env = gym.make(BRANCH_ENV_ID, obs_mode=mode, num_envs=1, sim_backend=sim_backend,
                       control_mode="pd_joint_delta_pos")
        try:
            obs, _ = env.reset(seed=21)
            if mode == "rgb":
                assert set(obs["extra"]) == {"goal_pos", "tcp_pose"}
                assert torch.equal(obs["extra"]["goal_pos"], env.unwrapped.goal_tee.pose.p)
                env = FlattenRGBDObservationWrapper(env, rgb=True, depth=False, state=True)
                obs, _ = env.reset(seed=21)
                assert obs["rgb"].shape == (1, 128, 128, 3) and obs["state"].shape == (1, 24)
                assert obs["rgb"].max() > obs["rgb"].min()
                contract[mode] = {"rgb": [128, 128, 3], "state": 24}
            else:
                assert obs.shape == (1, 31)
                contract[mode] = 31
                for step in range(1, 101):
                    _, _, _, truncated, _ = env.step(torch.zeros((1, 7), device=env.unwrapped.device))
                    assert bool(truncated.all()) == (step == 100)
        finally:
            env.close()
    return contract


def checkpoints(directory, updates):
    """Periodic saves are made before the numbered update. Skip incomplete writes."""
    found = {}
    for attempt in sorted(directory.glob("from-*-try-*")):
        start = int(attempt.name.split("-")[1])
        for model in attempt.glob("*.pt"):
            if model.name == "final_ckpt.pt":
                completed = updates
            elif model.name.startswith("ckpt_"):
                completed = start + int(model.stem.split("_")[1]) - 1
            else:
                continue
            try:
                for path in (model, Path(str(model) + ".optim")):
                    with ZipFile(path) as archive:
                        if not archive.namelist():
                            raise BadZipFile(path)
            except (BadZipFile, FileNotFoundError):
                continue
            found[completed] = model
    return found


def train(mode, stage, *, stages=None, root=ROOT, env_id=BRANCH_ENV_ID, eval_steps=100,
          seed=None, eval_frequency=None):
    stages = STAGES[mode] if stages is None else stages
    updates, lr, partial = stages[stage]
    directory = root / mode / f"stage-{stage}"
    saved = checkpoints(directory, updates)
    done = max(saved, default=0)
    if done == updates:
        return
    resume = saved.get(done)
    if resume is None and stage:
        previous = root / mode / f"stage-{stage - 1}"
        previous_updates = stages[stage - 1][0]
        resume = checkpoints(previous, previous_updates)[previous_updates]
    attempt = directory / f"from-{done:04d}-try-{len(list(directory.glob('from-*-try-*'))):03d}"
    attempt.mkdir(parents=True, exist_ok=False)
    script = BASELINE / ("ppo.py" if mode == "state" else "ppo_rgb.py")
    if seed is None:
        seed = 1 if mode == "state" else 2
    if eval_frequency is None:
        eval_frequency = 10 if mode == "state" else 5
    args = ["--env-id", env_id, "--exp-name", str(attempt.relative_to("runs")),
            "--seed", str(seed), "--num-envs", "1024", "--num-steps", "100",
            "--num-minibatches", "32", "--update-epochs", "8", "--gamma", "0.99",
            "--total-timesteps", str((updates - done) * BATCH), "--num-eval-envs", "64",
            "--num-eval-steps", str(eval_steps), "--eval-freq", str(eval_frequency),
            "--control-mode", "pd_joint_delta_pos", "--learning-rate", str(lr), "--no-capture-video",
            "--partial-reset" if partial else "--no-partial-reset"]
    if resume:
        args.extend(["--checkpoint", str(resume)])
        # Restoring Adam otherwise silently restores the previous stage's LR.
        original_init = torch.optim.Adam.__init__

        def set_stage_lr(optimizer):
            for group in optimizer.param_groups:
                group["lr"] = lr

        def init_with_stage_lr(self, *arguments, **kwargs):
            original_init(self, *arguments, **kwargs)
            self.register_load_state_dict_post_hook(set_stage_lr)

        torch.optim.Adam.__init__ = init_with_stage_lr
    save_report(attempt / "config.json", {"baseline": str(script), "args": args, "completed_updates_at_start": done})
    print("Training", mode, stage, *args, flush=True)
    wrapper = Path(".local/vargoal/state_rl/run_ppo.py")
    sys.argv = [str(wrapper), str(script), *args]
    runpy.run_path(str(wrapper), run_name="__main__")
    if updates not in checkpoints(directory, updates):
        raise RuntimeError("Missing final weights or optimizer state")


def test(mode, checkpoint):
    rows = evaluate(mode, [checkpoint], 100, 5001, env_id=BRANCH_ENV_ID, horizon=300, score_steps=(100, 300))
    return rows[0]


def reference():
    directory = ROOT / "jimmy-reference"
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "evaluation.json").exists():
        return
    data = subprocess.check_output(["git", "show", JIMMY_COMMIT + ":state_rl/teachers/ppo_vargoal_seed1_50M.pt"])
    if hashlib.sha256(data).hexdigest() != JIMMY_SHA256:
        raise RuntimeError("Unexpected reference weights")
    path = directory / "reference.pt"
    path.write_bytes(data)
    save_report(directory / "evaluation.json", {"source_commit": JIMMY_COMMIT, "test": test("state", path)})


def score(mode):
    directory = ROOT / mode
    target = directory / "evaluation.json"
    if target.exists():
        return
    candidates = []
    for stage, (updates, _, _) in enumerate(STAGES[mode]):
        saved = checkpoints(directory / f"stage-{stage}", updates)
        if updates not in saved:
            raise RuntimeError(f"Incomplete {mode} stage {stage}")
        count = 10 if mode == "state" else 3
        candidates.extend(saved[index] for index in sorted(saved)[-count:])
    rows = evaluate(mode, candidates, 100, 1001, env_id=BRANCH_ENV_ID, horizon=100)
    if mode == "state":
        def rank(row):
            return min(q["reached_5s"] for q in row["quadrants"]), row["overall"]["reached_5s"]
    else:
        def rank(row):
            return row["overall"]["finished_5s"], row["overall"]["reached_5s"]
    selected = max(reversed(rows), key=rank)["checkpoint"]
    save_report(target, {"validation_seed": 1001, "test_seed": 5001, "selected": selected,
                         "validation": rows, "test": test(mode, selected)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("preflight")
    commands.add_parser("reference")
    training = commands.add_parser("train")
    training.add_argument("mode", choices=STAGES)
    training.add_argument("stage", type=int)
    commands.add_parser("score").add_argument("mode", choices=STAGES)
    args = parser.parse_args()
    if args.command == "preflight":
        save_report(ROOT / "preflight.json", preflight())
    elif args.command == "reference":
        reference()
    elif args.command == "train":
        train(args.mode, args.stage)
    else:
        score(args.mode)

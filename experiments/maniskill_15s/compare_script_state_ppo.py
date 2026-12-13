"""Score a frozen ManiSkill state PPO on the script's 15-second held-out starts."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from mani_skill.utils import gym_utils
from pusht_state_ppo import load_actor

from ocbench_script import CONTROL_MODE, ENV_ID, STEPS, make_env, save_episode, save_summary

ROOT = Path("runs/maniskill-15s")
SCRIPT = ROOT / "ocbench-script/heldout-4320000"
OUT = ROOT / "ocbench-script/state-ppo-comparison"
SELECTIONS = {
    "state-15s": ROOT / "state/evaluation.json",
    "local-branch": Path("runs/maniskill-branch-ppo/state/evaluation.json"),
    "local-seed21": Path("runs/variable-goal/ppo-selection/selection.json"),
    "jimmy-reference": Path("runs/maniskill-branch-ppo/jimmy-reference/evaluation.json"),
}
RESOURCE_REPORT = Path("runs/maniskill-neil-camera-15s/resources.json")


def wait_for_headroom():
    while True:
        mode = json.loads(RESOURCE_REPORT.read_text())["mode"] if RESOURCE_REPORT.exists() else "normal"
        if mode == "normal" and os.getloadavg()[0] < .625 * (os.cpu_count() or 1):
            return
        time.sleep(10)


@torch.inference_mode()
def rollout(env, actor, reference, seed, quadrant):
    base = env.unwrapped
    base.goal_quadrants = (quadrant,)
    obs, _ = env.reset(seed=seed)
    np.testing.assert_array_equal(obs[0].numpy(), reference, err_msg=f"Initial state mismatch for seed {seed}")
    if int(base.goal_quadrant.item()) != quadrant:
        raise RuntimeError(f"Wrong quadrant for seed {seed}")
    states = np.empty((STEPS, 31), np.float32)
    actions = np.empty((STEPS, 7), np.float32)
    overlaps = np.empty(STEPS, np.float32)
    successes = np.empty(STEPS, bool)
    for step in range(STEPS):
        states[step] = obs[0].numpy()
        action = actor.act(obs.float())
        actions[step] = action[0].numpy()
        obs, _, _, truncated, info = env.step(action)
        overlaps[step] = base.pseudo_render_intersection().item()
        successes[step] = info["success"].item()
        if bool(truncated.item()) != (step + 1 == STEPS):
            raise RuntimeError(f"Unexpected timeout at step {step+1}")
    np.testing.assert_array_equal(successes, overlaps >= base.intersection_thresh)
    if not all(np.isfinite(v).all() for v in (states, actions, overlaps, obs.numpy())):
        raise ValueError(f"Non-finite PPO rollout for seed {seed}")
    return dict(state=states[None], action=actions[None], overlap=overlaps[None],
                final_state=obs.numpy().copy(), seed=np.array([seed]), quadrant=np.array([quadrant]),
                success_once=np.array([successes.any()]), success_end=successes[-1:])


def metrics(episode, threshold):
    overlap = episode["overlap"][0]
    reached = np.flatnonzero(overlap >= threshold)
    first = int(reached[0] + 1) if len(reached) else None
    finish = bool(overlap[-1] >= threshold)
    assert bool(episode["success_end"][0]) == finish
    assert bool(episode["success_once"][0]) == bool(len(reached))
    return dict(reached=bool(len(reached)), finished=finish, first_reach_step=first,
                final_overlap=float(overlap[-1]))


def totals(rows):
    return dict(episodes=len(rows),
                **{key: sum(r[key] for r in rows) for key in
                   ("script_reached", "script_finished", "ppo_reached", "ppo_finished")},
                both_finished=sum(r["script_finished"] and r["ppo_finished"] for r in rows),
                script_only=sum(r["script_finished"] and not r["ppo_finished"] for r in rows),
                ppo_only=sum(r["ppo_finished"] and not r["script_finished"] for r in rows),
                neither_finished=sum(not r["script_finished"] and not r["ppo_finished"] for r in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--teacher", choices=SELECTIONS)
    source.add_argument("--checkpoint", type=Path, help="Record an existing state PPO on the same script starts.")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    wait_for_headroom()
    teacher = args.teacher or "state-15s"
    if args.checkpoint is None:
        selection_file = SELECTIONS[teacher]
        selection = json.loads(selection_file.read_text())
        checkpoint = Path(selection["test"]["checkpoint"] if teacher == "jimmy-reference" else selection["selected"])
        if teacher == "state-15s":
            assert selection["horizon_steps"] == STEPS and selection["control_hz"] == 20
    else:
        checkpoint = args.checkpoint.resolve()
        if checkpoint.is_relative_to(Path.cwd()):
            checkpoint = checkpoint.relative_to(Path.cwd())
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    reference = json.loads((SCRIPT / "summary.json").read_text())
    assert reference["horizon_steps"] == STEPS == 300 and reference["control_hz"] == 20
    assert reference["environment"] == ENV_ID and reference["control_mode"] == CONTROL_MODE
    assert reference["episodes"] == len(reference["trials"]) == 100
    if args.checkpoint is None:
        out = OUT if teacher == "state-15s" else OUT / teacher
    else:
        out = OUT / "by-checkpoint" / digest
    out.mkdir(parents=True, exist_ok=True)
    traces = out / "ppo"
    traces.mkdir(exist_ok=True)
    config = dict(checkpoint=str(checkpoint), checkpoint_sha256=digest,
                  source=str(SCRIPT), source_sha256=hashlib.sha256((SCRIPT/"summary.json").read_bytes()).hexdigest(),
                  environment=ENV_ID, control_mode=CONTROL_MODE, horizon_steps=STEPS,
                  control_hz=20, threshold=.9, backend="physx_cpu", action="deterministic PPO mean clipped to [-1, 1]")
    if args.checkpoint is not None:
        config.update(teacher="explicit-checkpoint")
    elif teacher != "state-15s":
        config.update(teacher=teacher, selection_file=str(selection_file))
    config_path = out / "config.json"
    if config_path.exists():
        saved = json.loads(config_path.read_text())
        if args.checkpoint is not None and saved.get("checkpoint_sha256") == digest:
            config["checkpoint"] = saved["checkpoint"]
        if saved != config:
            raise RuntimeError("The saved comparison has different sources or settings")
    save_summary(config_path, config)
    actor = load_actor(checkpoint, device="cpu")
    env = make_env(False)
    rows = []
    label = checkpoint.name if args.checkpoint is not None else teacher
    try:
        threshold = env.unwrapped.intersection_thresh
        assert threshold == config["threshold"] and env.unwrapped.control_freq == config["control_hz"]
        assert gym_utils.find_max_episode_steps_value(env) == STEPS
        for trial in reference["trials"]:
            wait_for_headroom()
            q, seed = trial["quadrant"], trial["seed"]
            index = seed - reference["seed_base"] - 10000*q
            name = f"q{q}-batch-{index:04d}.npz"
            with np.load(SCRIPT / name, allow_pickle=False) as scripted:
                assert int(scripted["seed"][0]) == seed and int(scripted["quadrant"][0]) == q
                start = scripted["state"][0,0]
                script = metrics(scripted, threshold)
                assert all(trial[key] == value for key, value in script.items())
            path = traces / name
            if not path.exists():
                save_episode(path, rollout(env, actor, start, seed, q))
            with np.load(path, allow_pickle=False) as ppo:
                assert int(ppo["seed"][0]) == seed and int(ppo["quadrant"][0]) == q
                np.testing.assert_array_equal(ppo["state"][0,0], start)
                other = metrics(ppo, threshold)
            row = {"quadrant": q, "seed": seed}
            for prefix, data in (("script", script), ("ppo", other)):
                row.update({f"{prefix}_{key}": value for key, value in data.items()})
            rows.append(row)
            if len(rows) % 10 == 0:
                print(f"{label}: paired {len(rows)}/{reference['episodes']} starts", flush=True)
    finally:
        env.close()
    assert len({r["seed"] for r in rows}) == 100
    grouped = {q: totals([r for r in rows if r["quadrant"] == q]) for q in (1, 2, 3, 4)}
    assert all(v["episodes"] == 25 for v in grouped.values())
    total = totals(rows)
    assert total["script_finished"] == reference["finished"] and total["script_reached"] == reference["reached"]
    temp = out / "paired-results.csv.tmp"
    with temp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(out / "paired-results.csv")
    save_summary(out / "summary.json", dict(**config, identical_initial_states=len(rows), overall=total, by_quadrant=grouped))
    print(json.dumps(total), flush=True)


if __name__ == "__main__":
    main()

"""Fit and score independently initialized direct RGB PPO and scripted-action BC."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from stable_baselines3 import PPO

from benchmark import write
from delta_control import DeltaXY
from vision_policy import make_camera_policy

ROOT = Path("runs/mujoco-pusht/direct15")
SEED = 75021
DEV = 314000000
HELDOUT = 315000000


def save(model, path):
    pending = path.with_name(path.stem + "-pending.zip")
    model.save(pending)
    pending.replace(path)


def matched_files(split, per_quadrant):
    state = ROOT / "demos" / split
    camera = ROOT / "demos-rgb" / split
    selected = []
    for q in range(1, 5):
        successful = []
        for path in sorted(state.glob(f"q{q}-*.npz")):
            with np.load(path) as d:
                if bool(d["finished"]):
                    successful.append((int(d["seed"]), path))
        chosen = sorted(successful)[:per_quadrant]
        if len(chosen) != per_quadrant:
            raise ValueError(f"Need {per_quadrant} successful {split} demonstrations in quadrant {q}")
        for seed, path in chosen:
            rgb = camera / path.name
            if not rgb.exists():
                raise FileNotFoundError(f"Awaiting RGB replay for {path.name}")
            with np.load(path) as original, np.load(rgb) as replay:
                for key in ("seed", "quadrant", "action", "obs_proprio", "obs_goal"):
                    np.testing.assert_array_equal(original[key], replay[key], err_msg=str(rgb))
                if replay["obs_rgb"].shape != (150, 96, 96, 3) or replay["obs_rgb"].dtype != np.uint8:
                    raise ValueError(f"Incorrect RGB trajectory at {rgb}")
            selected.append((seed, rgb))
    return selected


def batches(paths, rng, batch_size):
    ordering = rng.permutation(len(paths))
    for first in range(0, len(paths), 4):
        group = {key: [] for key in ("rgb", "proprio", "goal", "action")}
        for idx in ordering[first:first + 4]:
            with np.load(paths[idx][1]) as d:
                for key, values in group.items():
                    name = key if key == "action" else "obs_" + key
                    values.append(d[name])
        joined = {key: np.concatenate(values) for key, values in group.items()}
        indices = rng.permutation(len(joined["action"]))
        for start in range(0, len(indices), batch_size):
            take = indices[start:start + batch_size]
            obs = {key: joined[key][take] for key in ("rgb", "proprio", "goal")}
            yield obs, torch.from_numpy(joined["action"][take])


def run_bc_epoch(policy, files, rng, train):
    policy.set_training_mode(train)
    totals = np.zeros(3)
    count = 0
    for obs, y in batches(files, rng, 64):
        with torch.set_grad_enabled(train):
            tensors, _ = policy.obs_to_tensor(obs)
            means = policy.get_distribution(tensors).mode()
            xy = F.mse_loss(means[:, :2], y[:, :2])
            lift = F.binary_cross_entropy_with_logits(means[:, 2], (y[:, 2] > 0).float())
            loss = xy + lift
            if train:
                policy.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.)
                policy.optimizer.step()
        errors = ((means[:, 2] > 0) != (y[:, 2] > 0)).float().mean()
        totals += len(y) * np.array([float(xy.detach()), float(lift.detach()), float(errors)])
        count += len(y)
    return dict(zip(("xy_mse", "lift_loss", "lift_error"), (totals / count).tolist()))


def fit_bc(env, args):
    train = matched_files("train", args.train_per_quadrant)
    valid = matched_files("validation", args.validation_per_quadrant)
    if {s for s, _ in train} & {s for s, _ in valid}:
        raise ValueError("Overlapping trajectory seeds")
    folder = args.output
    checkpoint = folder / "bc.zip"
    manifest = folder / "bc-training.json"
    design = dict(seed=SEED, train=[s for s, _ in train], validation=[s for s, _ in valid],
                  algorithm="offline BC", epochs=args.epochs)
    if manifest.exists():
        old = json.loads(manifest.read_text())
        if old["design"] != design:
            raise ValueError("Use a distinct folder for a different demonstration cohort or budget")
        if checkpoint.exists() and len(old["epochs"]) == args.epochs:
            return
    model = make_camera_policy(env, SEED)
    history = []
    for epoch in range(1, args.epochs + 1):
        t = run_bc_epoch(model.policy, train, np.random.default_rng(SEED + epoch), True)
        v = run_bc_epoch(model.policy, valid, np.random.default_rng(SEED), False)
        history.append(dict(epoch=epoch, train=t, validation=v))
        write(manifest, dict(design=design, epochs=history))
        print(history[-1], flush=True)
    save(model, checkpoint)


def fit_ppo(env, args):
    budget = args.steps
    if budget < 256 or budget % 256:
        raise ValueError("The PPO budget is a positive multiple of 256 transitions")
    path = args.output / "ppo.zip"
    model = PPO.load(path, env=env, device="cpu") if path.exists() else make_camera_policy(env, SEED)
    if model.num_timesteps > budget:
        raise ValueError("Use another output folder for an earlier budget")
    while model.num_timesteps < budget:
        # Independent reset and exploration seeds make block resumption deterministic.
        model.set_random_seed(SEED + model.num_timesteps)
        model.learn(256, reset_num_timesteps=False)
        save(model, path)
        write(args.output / "ppo-training.json", dict(algorithm="reward-only PPO", seed=SEED,
              steps=model.num_timesteps, rollout_size=256, demonstration_count=0))
        print("PPO transitions", model.num_timesteps, flush=True)


def evaluate(env, args):
    checkpoint = args.output / (args.method + ".zip")
    model = PPO.load(checkpoint, device="cpu")
    base = DEV if args.split == "development" else HELDOUT
    rows = []
    for i in range(args.per_quadrant):
        for q in range(1, 5):
            seed = base + 10000*q + i
            env.unwrapped.quadrants = (q,)
            obs, _ = env.reset(seed=seed)
            peak = 0.
            for tick in range(150):
                action, _ = model.predict(obs, deterministic=True)
                obs, _, done, truncated, info = env.step(action)
                if bool(done or truncated) != (tick == 149):
                    raise RuntimeError("Unexpected horizon")
                peak = max(peak, float(info["peak"]))
            rows.append(dict(seed=seed, quadrant=q, reached=peak >= .9, finished=bool(info["success"]),
                             peak=peak, final=float(info["overlap"])))
            write(args.output / f"{args.method}-{args.split}.json",
                  dict(episodes=len(rows), reached=sum(r["reached"] for r in rows),
                       finished=sum(r["finished"] for r in rows), rows=rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    sub = parser.add_subparsers(dest="command", required=True)
    bc = sub.add_parser("bc")
    bc.add_argument("--epochs", type=int, default=12)
    bc.add_argument("--train-per-quadrant", type=int, required=True)
    bc.add_argument("--validation-per-quadrant", type=int, default=1)
    ppo = sub.add_parser("ppo")
    ppo.add_argument("--steps", type=int, required=True)
    score = sub.add_parser("eval")
    score.add_argument("method", choices=("bc", "ppo"))
    score.add_argument("--split", choices=("development", "heldout"), default="development")
    score.add_argument("--per-quadrant", type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    env = DeltaXY("camera")
    try:
        if args.command == "bc":
            if min(args.epochs, args.train_per_quadrant, args.validation_per_quadrant) < 1:
                parser.error("Training needs at least one epoch and one episode per quadrant")
            fit_bc(env, args)
        elif args.command == "ppo":
            fit_ppo(env, args)
        else:
            if args.per_quadrant < 1:
                parser.error("Evaluation needs at least one episode per quadrant")
            evaluate(env, args)
    finally:
        env.close()


if __name__ == "__main__":
    main()

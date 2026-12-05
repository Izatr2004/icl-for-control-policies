"""Distil one frozen teacher at a time; test its student with paired goal contexts."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

from data import ROOT, SPLITS, STATE_DIM, HORIZON, group_path, groups, episode_seed, student_state
from icl_model import Learner

SUPPORT = np.linspace(0, HORIZON - 1, 25, dtype=int)
HISTORY = 4
HALF_RANGE = np.array([.30, .40], dtype=np.float32)
CONFIG = {
    "pilot": dict(width=64, layers=2, heads=4, steps=500, batch=16, train_goals=4, dev_goals=2),
    "matched": dict(width=64, layers=2, heads=4, steps=2000, batch=16, train_goals=24, dev_goals=4),
    "full": dict(width=256, layers=12, heads=8, steps=4000, batch=32, train_goals=24, dev_goals=4),
}
CONDITIONS = ("correct", "wrong", "none", "one")


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def save(path, value):
    tmp = path.with_suffix(".tmp")
    torch.save(value, tmp)
    tmp.replace(path)


def records(teacher, split, per_quadrant=None, data_folder=None):
    items = []
    if data_folder is None and teacher.startswith("camera"):
        data_folder = ROOT/"paired-state"
    for q, i in groups(split):
        if per_quadrant is not None and i >= per_quadrant:
            continue
        path = group_path(teacher, split, q, i)
        if data_folder is not None:
            path = data_folder / teacher / split / path.name
        with np.load(path) as f:
            item = {k: f[k] for k in ("state", "action", "overlap", "goal_xy", "seeds", "finished",
                                       "quadrant", "index", "teacher", "checkpoint_sha256")}
        if (str(item["teacher"]) != teacher or item["state"].shape != (3, HORIZON, STATE_DIM)
                or item["action"].shape != (3, HORIZON, 3) or
                not np.array_equal(item["seeds"], [episode_seed(split, q, i, s) for s in range(3)])):
            raise ValueError(f"Invalid trajectory group {path}")
        items.append(item)
    if len({str(row["checkpoint_sha256"]) for row in items}) != 1:
        raise ValueError("Teacher changed during collection")
    return items


def sample_arrays(items):
    states = np.stack([i["state"] for i in items])
    actions = np.stack([i["action"] for i in items])
    overlap = np.stack([i["overlap"] for i in items])
    success = overlap >= .90
    first = np.where(success.any(axis=-1), success.argmax(axis=-1), HORIZON - 1)
    return states, actions, first


def sample(arrays, rng, batch, k):
    states, actions, first = arrays
    ids = rng.integers(len(states), size=batch)
    order = rng.random((batch, 3)).argsort(axis=1)
    query = order[:, 2]
    # Use separate trajectories for support and query. Give motion before the
    # first success enough weight even when the teacher spends many ticks holding.
    cutoff = first[ids, query]
    t = rng.integers(0, HORIZON, size=batch)
    t = np.where(rng.random(batch) < .65, (rng.random(batch) * (cutoff + 1)).astype(int), t)
    support_s = states[ids[:, None, None], order[:, :k, None], SUPPORT].reshape(batch, -1, STATE_DIM)
    support_a = actions[ids[:, None, None], order[:, :k, None], SUPPORT].reshape(batch, -1, 3)
    past = t[:, None] + np.arange(-HISTORY, 0)
    history_s = states[ids[:, None], query[:, None], past.clip(0)]
    history_a = actions[ids[:, None], query[:, None], past.clip(0)].copy()
    history_a[past < 0] = 0.
    return (np.concatenate((support_s, history_s), axis=1),
            np.concatenate((support_a, history_a), axis=1),
            states[ids, query, t], actions[ids, query, t])


def tensor(value, device):
    return torch.as_tensor(value, dtype=torch.float32, device=device)


def objective(model, batch, mean, scale):
    s, a, q, y = [tensor(x, mean.device) for x in batch]
    out = model((s - mean) / scale, a, (q - mean) / scale)
    tip = q[:, :2] / q.new_tensor(HALF_RANGE)
    xy_loss = F.mse_loss(tip + out[:, :2], y[:, :2])
    lift_loss = F.binary_cross_entropy_with_logits(out[:, 2], (y[:, 2] > 0).float())
    return xy_loss + .15 * lift_loss


def new_model(cfg):
    return Learner(STATE_DIM, 3, **{k: cfg[k] for k in ("width", "layers", "heads")})


def train(source, size, folder, device, chunk=None):
    cfg = CONFIG[size]
    train_rows = records(source, "train", cfg["train_goals"])
    dev_rows = records(source, "validation", cfg["dev_goals"])
    sha = str(train_rows[0]["checkpoint_sha256"])
    if sha != str(dev_rows[0]["checkpoint_sha256"]):
        raise ValueError("Training and validation teacher checkpoints differ")
    training, dev = sample_arrays(train_rows), sample_arrays(dev_rows)
    seed = 1421 if size == "matched" else 8241
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    x = training[0].reshape(-1, STATE_DIM)
    mean = tensor(x.mean(axis=0, dtype=np.float64), device)
    scale = tensor(np.maximum(x.std(axis=0, dtype=np.float64), .01), device)
    model = new_model(cfg).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=1e-4 if size == "full" else 3e-4)
    latest = folder / "resume.pt"
    start, best = 0, float("inf")
    if latest.exists():
        ck = torch.load(latest, map_location=device, weights_only=False)
        if ck["teacher_sha256"] != sha or ck["config"] != cfg:
            raise ValueError("Existing training run has different weights or configuration")
        model.load_state_dict(ck["model"])
        optim.load_state_dict(ck["optimizer"])
        rng.bit_generator.state = ck["rng"]
        start, best = ck["step"], ck["best"]
    interval = cfg["steps"] // 4
    stop = min(cfg["steps"], start + chunk) if chunk else cfg["steps"]
    for step in range(start + 1, stop + 1):
        model.train()
        k = int(rng.choice([0, 1, 2], p=[.1, .15, .75]))
        loss = objective(model, sample(training, rng, cfg["batch"], k), mean, scale)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optim.step()
        if step % interval == 0 or step == stop:
            model.eval()
            val_rng = np.random.default_rng(1901)
            with torch.no_grad():
                val = float(np.mean([objective(model, sample(dev, val_rng, cfg["batch"], 2), mean, scale).item()
                                     for _ in range(12)]))
            weights = dict(model=model.state_dict(), mean=mean, scale=scale, config=cfg,
                           teacher=source, teacher_sha256=sha, step=step, validation_loss=val)
            if step % interval == 0:
                save(folder / f"step-{step}.pt", weights)
            best = min(best, val)
            save(latest, dict(**weights, optimizer=optim.state_dict(), rng=rng.bit_generator.state, best=best))
            print(source, size, step, "development action loss", val, flush=True)
    if stop == cfg["steps"]:
        write(folder / "trained.json", dict(source=source, teacher_sha256=sha, config=cfg,
              train_groups=len(train_rows), train_episodes=3 * len(train_rows),
              train_teacher_finishes=int(training_finish_count(train_rows)), validation_groups=len(dev_rows)))


def training_finish_count(items):
    return sum(np.count_nonzero(i["finished"]) for i in items)


def load(path):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = new_model(ck["config"]).eval()
    model.load_state_dict(ck["model"])
    return model, ck


def wrong_context(items, row):
    same = sorted((x for x in items if x["quadrant"] == row["quadrant"]), key=lambda x: int(x["index"]))
    if len(same) < 2:
        raise ValueError("Wrong-goal control requires at least two goals per quadrant")
    idx = next(i for i, x in enumerate(same) if x["index"] == row["index"])
    return same[(idx + 1) % len(same)]


@torch.inference_mode()
def rollout(env, model, ck, row, source, split, condition):
    q, i = int(row["quadrant"]), int(row["index"])
    seed = episode_seed(split, q, i, 3)
    k = {"none": 0, "one": 1, "correct": 2, "wrong": 2}[condition]
    x = tensor(source["state"][:k, SUPPORT].reshape(1, -1, STATE_DIM), "cpu")
    a = tensor(source["action"][:k, SUPPORT].reshape(1, -1, 3), "cpu")
    mean, scale = ck["mean"], ck["scale"]
    cache = model.cache_context((x - mean) / scale, a)
    sim = env.unwrapped
    sim.quadrants = (q,)
    env.reset(seed=seed, options={"goal_xy": row["goal_xy"]})
    recent = np.repeat(student_state(sim)[None], HISTORY, axis=0)
    previous = np.zeros((HISTORY, 3), np.float32)
    peak = 0.
    for t in range(HORIZON):
        features = student_state(sim)
        query = tensor(features[None], "cpu")
        pred = model.predict_query(cache, (tensor(recent[None], "cpu") - mean) / scale,
                                   tensor(previous[None], "cpu"), (query - mean) / scale)[0].numpy()
        action = np.r_[np.clip(features[:2] / HALF_RANGE + pred[:2], -1, 1),
                       1. if pred[2] > 0 else -1.].astype(np.float32)
        recent[:-1], previous[:-1] = recent[1:].copy(), previous[1:].copy()
        recent[-1], previous[-1] = features, action
        _, _, term, trunc, info = env.step(action)
        peak = max(peak, float(info["peak"]))
        if bool(term or trunc) != (t == HORIZON - 1):
            raise RuntimeError("Incorrect physical horizon")
    return dict(seed=seed, quadrant=q, index=i, condition=condition, k=k, support_seeds=source["seeds"][:k].tolist(),
                support_finished=int(source["finished"][:k].sum()), reached=peak >= .90,
                finished=bool(info["success"]), peak=peak, final=float(info["overlap"]))


def score(items, source, split, checkpoint, output, conditions):
    # The learner environment supplies torch/transformers. Add the existing
    # MuJoCo installation after those paths so its CPU torch cannot shadow them.
    sys.path.append(str(Path(".local/mujoco-oc/venv/lib/python3.11/site-packages").resolve()))
    from control import SharedXY
    model, ck = load(checkpoint)
    if ck["teacher"] != source or any(str(r["checkpoint_sha256"]) != ck["teacher_sha256"] for r in items):
        raise ValueError("Rollout data and training checkpoint have different teachers")
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    rows = []
    if output.exists():
        report = json.loads(output.read_text())
        if report["checkpoint_sha256"] != digest:
            raise ValueError("Evaluation checkpoint changed")
        rows = report["rows"]
    done = {(r["quadrant"], r["index"], r["condition"]) for r in rows}
    env = SharedXY(True, "state")
    try:
        for row in items:
            for cond in conditions:
                if (int(row["quadrant"]), int(row["index"]), cond) in done:
                    continue
                support = wrong_context(items, row) if cond == "wrong" else row
                rows.append(rollout(env, model, ck, row, support, split, cond))
                write(output, dict(checkpoint_sha256=digest, teacher=source, split=split, rows=rows))
    finally:
        env.close()
    return rows


def select(source, size, folder):
    dev = records(source, "validation", 2)
    rankings = []
    for f in sorted(folder.glob("step-*.pt")):
        rows = score(dev, source, "validation", f, folder / f"dev-{f.stem}.json", ["correct"])
        ck = torch.load(f, map_location="cpu", weights_only=True)
        rankings.append(((sum(r["finished"] for r in rows), sum(r["reached"] for r in rows),
                          float(np.mean([r["peak"] for r in rows])), -ck["validation_loss"]), f))
    if len(rankings) != 4:
        raise RuntimeError("Expected four training checkpoints before selecting")
    key, best = max(rankings, key=lambda x: x[0])
    write(folder / "selection.json", dict(checkpoint=best.name, rank=list(key),
          sha256=hashlib.sha256(best.read_bytes()).hexdigest(), dev_episodes=len(dev)))


def test(source, folder):
    spec = json.loads((folder / "selection.json").read_text())
    path = folder / spec["checkpoint"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != spec["sha256"]:
        raise ValueError("Selected weights changed")
    for split in ("test-in", "test-q4"):
        items = records(source, split)
        rows = score(items, source, split, path, folder / f"{split}.json", CONDITIONS)
        by = {c: {r["seed"]: r for r in rows if r["condition"] == c} for c in CONDITIONS}
        assert all(len(x) == len(items) and x.keys() == by["correct"].keys() for x in by.values())
        counts = {c: {m: sum(r[m] for r in results.values()) for m in ("finished", "reached")}
                  for c, results in by.items()}
        effects = {}
        for c in ("wrong", "none"):
            effects[c] = {}
            for m in ("finished", "reached"):
                delta = np.array([int(row[m]) - int(by[c][seed][m]) for seed, row in by["correct"].items()])
                effects[c][m] = dict(net_percentage_points=100 * float(delta.mean()),
                                     correct_only=int((delta > 0).sum()), control_only=int((delta < 0).sum()))
        write(folder / f"{split}-summary.json", dict(episodes_per_condition=len(items), counts=counts,
                                                      correct_minus_control=effects))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("train", "select", "test"))
    p.add_argument("source", choices=("state-ppo", "state-bc", "camera-ppo", "camera-bc"))
    p.add_argument("size", choices=tuple(CONFIG))
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--chunk", type=int, help="Return the compute slot after this many training updates")
    args = p.parse_args()
    torch.set_num_threads(1)
    folder = ROOT / "student" / args.source / args.size
    folder.mkdir(parents=True, exist_ok=True)
    if args.stage == "train":
        if args.chunk is not None and args.chunk < 1:
            p.error("--chunk must be positive")
        train(args.source, args.size, folder, args.device, args.chunk)
    elif args.stage == "select":
        select(args.source, args.size, folder)
    else:
        test(args.source, folder)

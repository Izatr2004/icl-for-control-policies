"""Compare explicit-goal control with goal inference on matched Push-T resets."""
import argparse
import json
from pathlib import Path

import numpy as np
from pusht_vargoal import EPISODE_STEPS
import torch

from collect_variable_goals import hide_goal
from icl_model import Learner
from pusht_state_ppo import load_actor, make_env
from pusht_state_bc import load_policy
from run_icl import Teacher, groups, support


def oracle_features(state, goal, mean, scale):
    goal = torch.as_tensor(goal, dtype=state.dtype, device=state.device)
    return torch.cat(((state - mean) / scale, (5 * goal).expand(*state.shape[:-1], 2)), dim=-1)


def load_transformer(path, size, device):
    model = Learner(size, 7).to(device)
    model.load_state_dict(torch.load(path, weights_only=True, map_location=device)["model"])
    return model.eval()


def fit_oracle(train, val, mean, scale, device, args):
    by_type = list(groups(train).values())
    model = Learner(30, 7).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    rng = np.random.default_rng(args.seed)
    best = float("inf")
    path = args.output / "oracle.pt"

    def forward(features):
        return model(features.unsqueeze(1)[:, :0], features.new_empty(len(features), 0, 7), features)

    def samples(teacher, count, source):
        episode = source.integers(len(teacher.states), size=count)
        step = source.integers(teacher.states.shape[1], size=count)
        state = torch.as_tensor(teacher.states[episode, step], device=device)
        action = torch.as_tensor(teacher.actions[episode, step], device=device)
        return oracle_features(state, teacher.goal, mean, scale), action

    for update in range(1, args.updates + 1):
        model.train()
        pairs = [samples(pool[rng.integers(len(pool))], 1, rng)
                 for pool in (by_type[i] for i in rng.integers(len(by_type), size=32))]
        x, y = (torch.cat(values) for values in zip(*pairs))
        loss = (forward(x) - y).square().mean()
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if update % 500 == 0 or update == args.updates:
            model.eval()
            with torch.no_grad():
                fixed = np.random.default_rng(12345)
                errors = [(forward(x) - y).square().mean().item()
                          for x, y in (samples(t, 64, fixed) for t in val)]
            error = float(np.mean(errors))
            print(f"Oracle update {update}: validation MSE {error:.6f}", flush=True)
            if error < best:
                best = error
                torch.save({"model": model.state_dict(), "update": update, "validation_mse": best}, path)
    return load_transformer(path, 30, device)


@torch.inference_mode()
def compare(args, population, model, oracle, baseline, mean, scale, checkpoints):
    env = make_env(args.envs)
    device = mean.device
    rng = np.random.default_rng(81503)
    actors = {"ppo": load_actor(checkpoints["ppo"], device=device),
              "bc": load_policy(checkpoints["bc"], device=device)}
    starts_by_goal = {}
    results = []
    try:
        for task in population:
            key = tuple(task.goal)
            if key not in starts_by_goal:
                starts_by_goal[key] = rng.integers(0, 2**31 - 1, size=args.envs).tolist()
            starts = starts_by_goal[key]
            context, actions = support(task, rng, 8, np.full(args.envs, -1))
            context = torch.as_tensor(context, device=device)
            actions = torch.as_tensor(actions, device=device)
            context_norm = (context - mean) / scale
            estimate = 5 * context[:, 7, 21:23]
            empty_actions = actions[:, :0]
            options = {"goal_xy": task.goal}
            first = None
            for name in ("teacher", "true_goal_transformer", "demonstrations_transformer",
                         "empty_transformer", "true_goal_mlp", "estimated_goal_mlp"):
                obs, _ = env.reset(seed=starts, options=options)
                if first is None:
                    first = obs.clone()
                else:
                    torch.testing.assert_close(obs, first, atol=1e-5, rtol=1e-5)
                ever = torch.zeros(args.envs, dtype=torch.bool, device=device)
                peak = torch.zeros(args.envs, device=device)
                for _ in range(EPISODE_STEPS):
                    state = hide_goal(obs)
                    normalized = (state - mean) / scale
                    if name == "teacher":
                        action = actors[task.kind].act(obs)
                    elif name == "true_goal_transformer":
                        x = oracle_features(state, task.goal, mean, scale)
                        action = oracle(x.unsqueeze(1)[:, :0], empty_actions, x)
                    elif name == "demonstrations_transformer":
                        action = model(context_norm, actions, normalized)
                    elif name == "empty_transformer":
                        action = model(context_norm[:, :0], empty_actions, normalized)
                    elif name == "true_goal_mlp":
                        action = baseline(oracle_features(state, task.goal, mean, scale))
                    else:
                        action = baseline(torch.cat((normalized, estimate), dim=-1))
                    obs, _, _, _, info = env.step(action.clamp(-1, 1))
                    success = info["success"]
                    ever |= success
                    peak = torch.maximum(peak, env.unwrapped.pseudo_render_intersection())
                row = dict(split=task.split, quadrant=task.quadrant, goal=task.goal, teacher=task.kind,
                           condition=name, episodes=args.envs, once=int(ever.sum()),
                           end=int(success.sum()), peak_overlap=float(peak.mean()))
                print(json.dumps(row), flush=True)
                results.append(row)
                (args.output / "results.json").write_text(json.dumps(results, indent=2))
    finally:
        env.close()


def main(args):
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    args.output.mkdir(exist_ok=True, parents=True)
    manifest = json.loads(args.manifest.read_text())
    teachers = [Teacher.load(row) for row in manifest if row["split"] != "test_ood"]
    train = [t for t in teachers if t.split == "train"]
    val = [t for t in teachers if t.split == "validation"]
    selected = []
    for split in ("train", "test_id"):
        for quadrant in (1, 2, 3):
            group = [t for t in teachers if t.split == split and t.quadrant == quadrant]
            selected.extend(next(t for t in group if t.kind == kind) for kind in ("ppo", "bc"))
    checkpoint = torch.load(args.demo_run / "best.pt", weights_only=True, map_location=device)
    mean, scale = checkpoint["mean"], checkpoint["scale"]
    if args.fit_only:
        fit_oracle(train, val, mean, scale, device, args)
        (args.output / "oracle-complete").touch()
        return
    model = load_transformer(args.demo_run / "best.pt", 28, device)
    if (args.output / "oracle-complete").exists():
        oracle = load_transformer(args.output / "oracle.pt", 30, device)
    else:
        oracle = fit_oracle(train, val, mean, scale, device, args)
    from torch import nn

    baseline = nn.Sequential(nn.Linear(30, 256), nn.ReLU(), nn.Linear(256, 256),
                             nn.ReLU(), nn.Linear(256, 7)).to(device).eval()
    baseline.load_state_dict(torch.load(args.demo_run / "goal_baseline.pt", weights_only=True))
    checkpoints = {row["type"]: row["checkpoint"] for row in manifest}
    compare(args, selected, model, oracle, baseline, mean, scale, checkpoints)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("demo_run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--fit-only", action="store_true")
    parser.add_argument("--updates", type=int, default=4000)
    parser.add_argument("--envs", type=int, default=16)
    main(parser.parse_args())

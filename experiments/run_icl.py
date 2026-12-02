"""Train and evaluate one mixed-teacher numerical ICL learner per seed."""
import argparse
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from transformers import __version__ as transformers_version

from icl_model import Learner

CONTEXTS = (0, 1, 2, 4, 8)
SNIPPET = 8


@dataclass
class Teacher:
    name: str
    kind: str
    split: str
    states: np.ndarray
    actions: np.ndarray
    starts: np.ndarray
    success_once: np.ndarray
    success_end: np.ndarray
    goal: tuple | None = None
    quadrant: int | None = None
    success_steps: np.ndarray | None = None

    @classmethod
    def load(cls, row):
        batches = sorted(Path(row["data"]).glob("batch-*.npz"))
        keys = ("state", "action", "starts", "success_once", "success_end")
        goal = row.get("goal")
        if goal is not None:
            keys += ("success",)
        columns = {key: [] for key in keys}
        for batch in batches:
            with np.load(batch) as dat:
                for key in keys:
                    columns[key].append(dat[key])
        if not batches:
            raise ValueError(f"No rollout batches for {row['name']}")
        arrays = [np.concatenate(columns[key]) for key in keys]
        if len(arrays[0]) < 9:
            raise ValueError(f"Expected at least nine episodes for {row['name']}")
        return cls(row["name"], row["type"], row["split"], *arrays[:5],
                   goal=goal, quadrant=row.get("quadrant"),
                   success_steps=arrays[5] if goal is not None else None)


def support(teacher, rng, count, query_indices, reserved=0):
    episodes, horizon, state_dim = teacher.states.shape
    actions_dim = teacher.actions.shape[-1]
    batch = len(query_indices)
    if not count:
        return np.empty((batch, 0, state_dim), dtype="float32"), np.empty((batch, 0, actions_dim), dtype="float32")
    indices = np.empty((batch, count), dtype=np.int64)
    for i, query in enumerate(query_indices):
        available = np.arange(reserved, episodes)
        if query >= 0:
            available = available[available != query]
        if teacher.goal is not None:
            successful = available[teacher.success_once[available]]
            if len(successful):
                available = successful
        indices[i] = rng.choice(available, count, replace=len(available) < count)
    if teacher.goal is None:
        start = rng.integers(horizon - SNIPPET + 1, size=(batch, count))
    else:
        success = teacher.success_steps[indices]
        last = np.where(success.any(-1), horizon - success[..., ::-1].argmax(-1), horizon - 1)
        start = np.clip(last - SNIPPET + 1, 0, horizon - SNIPPET)
    time = start[..., None] + np.arange(SNIPPET)
    axes = (indices[..., None], time)
    return (teacher.states[axes].reshape(batch, count * SNIPPET, state_dim),
            teacher.actions[axes].reshape(batch, count * SNIPPET, actions_dim))


def tensors(context, query, mean, scale, device):
    state, action = context
    return tuple(torch.as_tensor(item, dtype=torch.float32, device=device)
                 for item in ((state - mean) / scale, action, (query - mean) / scale))


def groups(teachers):
    result = defaultdict(list)
    for teacher in teachers:
        result[teacher.kind].append(teacher)
    return result


@torch.inference_mode()
def fixed_queries(model, population, mean, scale, device, seed, size):
    model.eval()
    generator = np.random.default_rng(seed)
    results = []
    for teacher in population:
        candidate = next((other for other in population
                          if other.kind == teacher.kind and other.split == teacher.split
                          and other.name != teacher.name), None)
        episode = generator.integers(len(teacher.states), size=size)
        time = generator.integers(teacher.states.shape[1], size=size)
        query = teacher.states[episode, time]
        target = torch.as_tensor(teacher.actions[episode, time], device=device)
        for count in CONTEXTS:
            cases = [("correct" if count else "none", teacher, episode)]
            if count and candidate is not None:
                cases.append(("wrong", candidate, np.full(size, -1)))
            for condition, source, excluded in cases:
                prediction = torch.cat([
                    model(*tensors(support(source, generator, count, excluded[start:start + 32]),
                                   query[start:start + 32], mean, scale, device))
                    for start in range(0, size, 32)
                ])
                mse = (prediction - target).square().mean().item()
                results.append(dict(teacher=teacher.name, type=teacher.kind, snippets=count,
                                    condition=condition, mse=mse, split=teacher.split, quadrant=teacher.quadrant))
    return results


@torch.inference_mode()
def rollouts(model, population, mean, scale, device, seed, size, baseline=None):
    import gymnasium as gym
    from common import CONTROLLER, HORIZON

    variable_goal = population[0].goal is not None
    if variable_goal:
        from collect_variable_goals import hide_goal
        env_id = "PushTVarGoal-v1"
    else:
        from state_ppo import PushTFullStateEnv
        env_id = "PushTFullState-v1"
    env = gym.make(env_id, num_envs=size, obs_mode="state",
                   control_mode=CONTROLLER, sim_backend="physx_cuda")
    results = []
    generator = np.random.default_rng(seed)
    mean = torch.as_tensor(mean, device=device)
    scale = torch.as_tensor(scale, device=device)
    model.eval()
    try:
        for teacher in population:
            wrong = next(other for other in population
                         if other.kind == teacher.kind and other.split == teacher.split
                         and other.name != teacher.name)
            # Reserve the first rollout batch for matched starts and keep it out of support.
            starts = teacher.starts[:size].tolist()
            excluded = np.arange(size)
            reference = dict(teacher_once=float(teacher.success_once[:size].mean()),
                             teacher_end=float(teacher.success_end[:size].mean()))
            for count in CONTEXTS:
                cases = [("correct" if count else "none", teacher, excluded)]
                if count:
                    cases.append(("wrong", wrong, np.full(size, -1)))
                if count and baseline is not None:
                    cases.append(("final_pose_bc", teacher, excluded))
                correct_context = None
                for condition, source, excluded_indices in cases:
                    if condition == "final_pose_bc":
                        state, action = correct_context
                    else:
                        reserved = size if variable_goal and condition == "correct" else 0
                        state, action = support(source, generator, count, excluded_indices, reserved)
                    if condition == "correct":
                        correct_context = state, action
                    state = torch.as_tensor(state, device=device)
                    action = torch.as_tensor(action, device=device)
                    options = {"goal_xy": teacher.goal} if variable_goal else None
                    obs, _ = env.reset(seed=starts, options=options)
                    ever = torch.zeros(size, dtype=torch.bool, device=device)
                    overlap = torch.zeros(size, device=device)
                    for _ in range(HORIZON):
                        query = hide_goal(obs) if variable_goal else obs
                        query = (query - mean) / scale
                        if condition == "final_pose_bc":
                            estimate = state[:, SNIPPET - 1, 21:23] * 5
                            prediction = baseline(torch.cat((query, estimate), dim=-1))
                        else:
                            prediction = model((state - mean) / scale, action, query)
                        obs, _, _, _, info = env.step(prediction.clamp(-1, 1))
                        success = info["success"]
                        ever |= success
                        overlap = torch.maximum(overlap, env.unwrapped.pseudo_render_intersection())
                    results.append(dict(teacher=teacher.name, type=teacher.kind, snippets=count,
                                        condition=condition, split=teacher.split, quadrant=teacher.quadrant,
                                        success_once=ever.float().mean().item(),
                                        success_end=success.float().mean().item(),
                                        peak_overlap=overlap.mean().item(), **reference))
    finally:
        env.close()
    return results


def fit_goal_baseline(training, mean, scale, device, rng):
    from torch import nn

    inputs, labels = [], []
    for teacher in training:
        states = teacher.states.reshape(-1, mean.size)
        goals = np.repeat(np.asarray(teacher.goal, dtype=np.float32)[None], len(states), axis=0)
        inputs.append(np.concatenate(((states - mean) / scale, 5 * goals), axis=-1))
        labels.append(teacher.actions.reshape(len(states), -1))
    x, y = (torch.as_tensor(np.concatenate(parts), device=device) for parts in (inputs, labels))
    baseline = nn.Sequential(nn.Linear(x.shape[-1], 256), nn.ReLU(),
                             nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, y.shape[-1])).to(device)
    optimizer = torch.optim.AdamW(baseline.parameters(), lr=3e-4)
    for _ in range(2500):
        indices = rng.integers(len(x), size=256)
        loss = (baseline(x[indices]) - y[indices]).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return baseline.eval()


def main(args):
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device(args.device)
    manifest = json.loads(args.manifest.read_text())
    if len({row["name"] for row in manifest}) != len(manifest):
        raise ValueError("Teacher names must be unique across splits")
    teachers = [Teacher.load(row) for row in manifest]
    variable_goal = teachers[0].goal is not None
    training = [teacher for teacher in teachers if teacher.split == "train"]
    validation = [teacher for teacher in teachers if teacher.split == "validation"]
    testing = [teacher for teacher in teachers if teacher.split.startswith("test")]
    if variable_goal:
        if any(teacher.states.shape[-1] != 28 for teacher in teachers):
            raise ValueError("Variable-goal inputs must have exactly 28 goal-blind fields")
        if any((teacher.quadrant == 4) != (teacher.split == "test_ood") for teacher in teachers):
            raise ValueError("Q4 goals belong exclusively to the OOD split")
    types = groups(training)
    if (len(types) < 2 or set(groups(validation)) != set(types) or set(groups(testing)) != set(types)
            or any(len(group) < 2 for group in groups(testing).values())):
        raise ValueError("Need two or more types and two test teachers per type")
    state_data = np.concatenate([teacher.states.reshape(-1, teacher.states.shape[-1])
                                 for teacher in training])
    mean = state_data.mean(0)
    scale = state_data.std(0).clip(1e-6)
    model = Learner(mean.size, training[0].actions.shape[-1]).to(device)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output / "best.pt"
    protocol = dict(
        manifest=manifest, seed=args.seed, snippets=list(CONTEXTS), steps_per_snippet=SNIPPET,
        learning_rate=3e-4, updates=args.updates, batch_size=args.batch_size,
        torch=torch.__version__, transformers=transformers_version,
        controller="pd_joint_delta_pos", action_bounds=[-1, 1],
        state_fields=["agent", "extra.tcp_pose", "extra.goal_pos", "extra.obj_pose", "extra.sim_state"],
        state_dim=mean.size, action_dim=training[0].actions.shape[-1],
    )
    if variable_goal:
        protocol["state_fields"] = ["agent.qpos", "agent.qvel", "extra.tcp_pose", "extra.obj_pose"]
    (args.output / "config.json").write_text(json.dumps(protocol, indent=2))
    best = float("inf")
    kinds = sorted(types)
    for step in range(1, args.updates + 1):
        model.train()
        count = int(rng.choice(CONTEXTS))
        states, actions, queries, targets = [], [], [], []
        for _ in range(args.batch_size):
            population = types[kinds[rng.integers(len(kinds))]]
            teacher = population[rng.integers(len(population))]
            index = rng.integers(len(teacher.states), size=1)
            time = rng.integers(teacher.states.shape[1], size=1)
            context = support(teacher, rng, count, index)
            states.append(context[0][0])
            actions.append(context[1][0])
            queries.append(teacher.states[index[0], time[0]])
            targets.append(teacher.actions[index[0], time[0]])
        optimizer.zero_grad()
        predict = model(*tensors((np.array(states), np.array(actions)), np.array(queries), mean, scale, device))
        prediction_loss = (predict - torch.as_tensor(np.array(targets), device=device)).square().mean()
        prediction_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == args.updates or step % args.validate_every == 0:
            scores = fixed_queries(model, validation, mean, scale, device, seed=12345, size=64)
            loss = np.mean([row["mse"] for row in scores if row["condition"] == "correct"])
            print(f"Update {step}: validation MSE {loss:.6f}", flush=True)
            if loss < best:
                best = loss
                torch.save({"model": model.state_dict(), "mean": torch.from_numpy(mean),
                            "scale": torch.from_numpy(scale), "protocol": json.dumps(protocol), "update": step}, checkpoint)
    model.load_state_dict(torch.load(checkpoint, weights_only=True)["model"])
    fixed = fixed_queries(model, testing, mean, scale, device, seed=54321, size=256)
    scores = dict(fixed_queries=fixed, closed_loop=[], validation_mse=best, **protocol)
    out = args.output / "results.json"
    out.write_text(json.dumps(scores, indent=2))
    if args.rollout_envs:
        baseline = fit_goal_baseline(training, mean, scale, device, rng) if variable_goal else None
        if baseline is not None:
            torch.save(baseline.state_dict(), args.output / "goal_baseline.pt")
        scores["closed_loop"] = rollouts(model, testing, mean, scale, device, seed=789,
                                         size=args.rollout_envs, baseline=baseline)
        out.write_text(json.dumps(scores, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--updates", type=int, default=4000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--validate-every", type=int, default=500)
    parser.add_argument("--rollout-envs", type=int, default=8)
    main(parser.parse_args())

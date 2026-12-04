"""Behavioral cloning with red-block geometry measured from the RGB camera."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from common import CONTROLLER, ENV_ID, HORIZON
from camera_bc import policy_inputs


def geometry(rgb):
    """Image-space mask moments, from RGB alone."""
    r, g, b = rgb.to(torch.int16).unbind(-1)
    mask = ((r - g > 45) & (r - b > 45)).float()
    area = mask.sum((-2, -1)).clamp_min(1)
    coords = torch.arange(128, device=rgb.device) / 64 - 1
    center_x = (mask.sum(-2) * coords).sum(-1) / area
    center_y = (mask.sum(-1) * coords).sum(-1) / area
    x = (coords - center_x[..., None])[..., None, :] * 8
    y = (coords - center_y[..., None])[..., :, None] * 8
    values = [center_x, center_y, area.log()]
    for a, b in ((2, 0), (1, 1), (0, 2), (3, 0), (2, 1), (1, 2), (0, 3)):
        values.append((mask * x.pow(a) * y.pow(b)).sum((-2, -1)) / area)
    return torch.stack(values, dim=-1)


class GeometryPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.pose = nn.Sequential(nn.Linear(10, 128), nn.SiLU(), nn.Linear(128, 128),
                                  nn.SiLU(), nn.Linear(128, 4))
        self.actor = nn.Sequential(nn.Linear(21 + 30 + 12, 256), nn.SiLU(),
                                   nn.Linear(256, 256), nn.SiLU(),
                                   nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, 7), nn.Tanh())
        self.register_buffer("feature_mean", torch.zeros(10))
        self.register_buffer("feature_scale", torch.ones(10))
        self.register_buffer("robot_mean", torch.zeros(21))
        self.register_buffer("robot_scale", torch.ones(21))

    def forward(self, features, proprio):
        normalized = (features - self.feature_mean) / self.feature_scale
        pose = self.pose(normalized)
        inputs = torch.cat((normalized.flatten(-2), pose.flatten(-2),
                            (proprio - self.robot_mean) / self.robot_scale), dim=-1)
        return self.actor(inputs), pose[:, 0]


@torch.no_grad()
def load_data(paths):
    columns = [[] for _ in range(4)]
    for path in paths:
        with np.load(path) as d:
            rgb = torch.from_numpy(d["rgb"])
            episodes, steps = rgb.shape[:2]
            moments = torch.cat([geometry(batch) for batch in rgb.flatten(0, 1).split(256)])
            moments = moments.reshape(episodes, steps, -1)
            moment_history = torch.stack([moments[:, (torch.arange(steps) - n).clamp_min(0)]
                                          for n in (0, 1, 4)], dim=2)
            obj = d["state"][..., 24:31]
            w, x, y, z = np.moveaxis(obj[..., 3:], -1, 0)
            coordinates = np.stack((5 * obj[..., 0], 5 * obj[..., 1],
                                    1 - 2 * (y ** 2 + z ** 2), 2 * (w * z + x * y)), axis=-1)
            for column, values in zip(columns, (moment_history, torch.from_numpy(d["proprio"]),
                                               torch.from_numpy(d["expert_action"]), torch.from_numpy(coordinates))):
                column.append(values.flatten(0, 1))
    return TensorDataset(*(torch.cat(col) for col in columns))


def run_epoch(model, loader, optimizer=None):
    model.train(optimizer is not None)
    totals = torch.zeros(2)
    with torch.set_grad_enabled(optimizer is not None):
        for features, proprio, actions, target_pose in loader:
            prediction, pose = model(features, proprio)
            errors = [F.mse_loss(prediction, actions), F.mse_loss(pose, target_pose)]
            if optimizer is not None:
                optimizer.zero_grad()
                (errors[0] + errors[1] * 0.25).backward()
                optimizer.step()
            totals += torch.tensor([error.detach().item() for error in errors]) * len(features)
    return (totals / len(loader.dataset)).tolist()


def train(args):
    torch.manual_seed(args.seed)
    paths = sorted({path for directory in args.data for path in directory.glob("batch-*.npz")})
    np.random.default_rng(args.seed).shuffle(paths)
    count = max(1, len(paths) // 8)
    train_set, val_set = load_data(paths[count:]), load_data(paths[:count])
    model = GeometryPolicy()
    moments = train_set.tensors[0][:, 0]
    robots = train_set.tensors[1]
    model.feature_mean.copy_(moments.mean(0))
    model.feature_scale.copy_(moments.std(0).clamp_min(0.01))
    model.robot_mean.copy_(robots.mean(0))
    model.robot_scale.copy_(robots.std(0).clamp_min(0.02))
    optimizer = torch.optim.AdamW(model.parameters(), lr=7e-4)
    training = DataLoader(train_set, batch_size=256, shuffle=True)
    validation = DataLoader(val_set, batch_size=256)
    best = float("inf")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(args.epochs):
        run_epoch(model, training, optimizer)
        action_error, pose_error = run_epoch(model, validation)
        print(f"Epoch {epoch + 1}: action MSE={action_error:.5f}, pose MSE={pose_error:.5f}", flush=True)
        if action_error < best:
            best = action_error
            torch.save(dict(model=model.state_dict(), seed=args.seed,
                            validation_batches=list(map(str, paths[:count]))), args.output)


@torch.inference_mode()
def evaluate(args):
    import gymnasium as gym
    import mani_skill.envs

    model = GeometryPolicy().cuda().eval()
    model.load_state_dict(torch.load(args.checkpoint, weights_only=True)["model"])
    env = gym.make(ENV_ID, max_episode_steps=HORIZON, num_envs=args.envs, obs_mode="rgb", control_mode=CONTROLLER,
                   sim_backend="physx_cuda")
    once, end = [], []
    try:
        for batch in range(args.batches):
            start = args.seed + batch * args.envs
            obs, _ = env.reset(seed=list(range(start, start + args.envs)))
            ever = torch.zeros(args.envs, dtype=torch.bool, device="cuda")
            rgb, proprio = policy_inputs(obs)
            features = geometry(rgb)
            history = [features] * 4
            for _ in range(HORIZON):
                sequence = torch.stack((features, history[-1], history[0]), dim=1)
                command = model(sequence, proprio)[0]
                history = [*history[1:], features]
                obs, _, _, _, info = env.step(command)
                rgb, proprio = policy_inputs(obs)
                features = geometry(rgb)
                success = info["success"]
                ever |= success
            once.extend(ever.cpu().tolist())
            end.extend(success.cpu().tolist())
    finally:
        env.close()
    print(f"Episodes: {len(once)}; success-once: {np.mean(once):.1%}; success-at-end: {np.mean(end):.1%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("train")
    fit.add_argument("output", type=Path)
    fit.add_argument("data", nargs="+", type=Path)
    fit.add_argument("--epochs", type=int, default=60)
    fit.add_argument("--seed", type=int, default=11)
    test = commands.add_parser("evaluate")
    test.add_argument("checkpoint", type=Path)
    test.add_argument("--seed", type=int, default=1001)
    test.add_argument("--envs", type=int, default=10)
    test.add_argument("--batches", type=int, default=10)
    args = parser.parse_args()
    (train if args.command == "train" else evaluate)(args)

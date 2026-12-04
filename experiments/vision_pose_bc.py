"""Camera BC with an auxiliary object pose target and short visual history."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from camera_bc import policy_inputs
from common import CONTROLLER, ENV_ID, HORIZON


class PosePolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.vision = nn.Sequential(
            nn.Conv2d(3, 16, 5, stride=2, padding=2), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, stride=2, padding=1), nn.ReLU(),
        )
        self.pose = nn.Sequential(nn.Flatten(), nn.Linear(32 * 8 * 8, 128),
                                  nn.ReLU(), nn.Linear(128, 4))
        self.actor = nn.Sequential(nn.Linear(21 + 8, 256), nn.SiLU(),
                                   nn.Linear(256, 256), nn.SiLU(),
                                   nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, 7), nn.Tanh())
        self.register_buffer("proprio_mean", torch.zeros(21))
        self.register_buffer("proprio_scale", torch.ones(21))

    def estimate(self, rgb):
        image = rgb.permute(0, 3, 1, 2).float() / 255
        return self.pose(self.vision(F.avg_pool2d(image, 2)))

    def forward(self, rgb, prev_rgb, proprio):
        pose, previous = self.estimate(torch.cat((rgb, prev_rgb))).chunk(2)
        features = torch.cat((pose, (pose - previous) * 4,
                              (proprio - self.proprio_mean) / self.proprio_scale), dim=-1)
        return self.actor(features), pose, previous


def dataset(paths):
    columns = [[] for _ in range(4)]
    for path in paths:
        with np.load(path) as batch:
            rgb = batch["rgb"]
            state = batch["state"]
            # Full-state Push-T layout starts with qpos, qvel, TCP pose,
            # goal position, then the T pose as XYZ and a WXYZ quaternion.
            obj = state[..., 24:31]
            q = obj[..., 3:]
            x, y = obj[..., 0], obj[..., 1]
            orientation = np.stack((1 - 2 * (q[..., 2] ** 2 + q[..., 3] ** 2),
                                    2 * (q[..., 0] * q[..., 3] + q[..., 1] * q[..., 2])), axis=-1)
            pose = np.concatenate(((5 * x)[..., None], (5 * y)[..., None], orientation), axis=-1)
            arrays = (rgb, batch["proprio"], batch["expert_action"], pose)
            for column, values in zip(columns, arrays):
                column.append(torch.from_numpy(values))
    rgb, proprio, actions, pose = tuple(torch.cat(column) for column in columns)
    index = torch.cartesian_prod(torch.arange(len(rgb)), torch.arange(rgb.shape[1]))
    return TensorDataset(index), (rgb, proprio, actions, pose)


def score(model, batch, arrays, device):
    episode, time = batch[0].T
    prev = (time - 3).clamp_min(0)
    rgb, proprio, acts, pose = arrays
    prediction, current, previous = model(rgb[episode, time].to(device), rgb[episode, prev].to(device),
                                          proprio[episode, time].to(device))
    action_loss = F.mse_loss(prediction, acts[episode, time].to(device))
    pose_loss = (F.mse_loss(current, pose[episode, time].to(device)) +
                 F.mse_loss(previous, pose[episode, prev].to(device))) / 2
    return action_loss, pose_loss


def train(args):
    torch.manual_seed(args.seed)
    paths = sorted({path for directory in args.data for path in directory.glob("batch-*.npz")})
    rng = np.random.default_rng(args.seed)
    rng.shuffle(paths)
    if len(paths) < 2:
        raise ValueError("Need at least two rollout batches")
    held_out = max(1, len(paths) // 8)
    valid, valid_arrays = dataset(paths[:held_out])
    train_data, train_arrays = dataset(paths[held_out:])
    train_batches = DataLoader(train_data, batch_size=args.batch_size, shuffle=True)
    valid_batches = DataLoader(valid, batch_size=args.batch_size)
    device = torch.device(args.device)
    model = PosePolicy().to(device)
    if args.initialize:
        model.load_state_dict(torch.load(args.initialize, weights_only=True, map_location=device)["model"])
    else:
        proprio = train_arrays[1].flatten(0, 1)
        model.proprio_mean.copy_(proprio.mean(0))
        model.proprio_scale.copy_(proprio.std(0).clamp_min(0.02))
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    best = float("inf")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(args.epochs):
        model.train()
        for batch in train_batches:
            optimizer.zero_grad()
            action_loss, pose_loss = score(model, batch, train_arrays, device)
            (action_loss + args.pose_weight * pose_loss).backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            errors = np.asarray([tuple(loss.item() * len(batch[0]) for loss in
                                       score(model, batch, valid_arrays, device)) for batch in valid_batches])
        action_error, pose_error = errors.sum(axis=0) / len(valid)
        print(f"Epoch {epoch + 1}: action MSE={action_error:.5f}, pose MSE={pose_error:.5f}", flush=True)
        if action_error < best:
            best = action_error
            torch.save(dict(model=model.state_dict(), seed=args.seed,
                            validation_batches=list(map(str, paths[:held_out]))), args.output)


@torch.inference_mode()
def evaluate(args):
    import gymnasium as gym
    import mani_skill.envs

    model = PosePolicy().cuda().eval()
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
            frames = [rgb] * 3
            for _ in range(HORIZON):
                command = model(rgb, frames.pop(0), proprio)[0]
                frames.append(rgb)
                obs, _, _, _, info = env.step(command)
                rgb, proprio = policy_inputs(obs)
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
    fit.add_argument("--initialize", type=Path)
    fit.add_argument("--device", default="cpu")
    fit.add_argument("--epochs", type=int, default=15)
    fit.add_argument("--batch-size", type=int, default=128)
    fit.add_argument("--seed", type=int, default=11)
    fit.add_argument("--pose-weight", type=float, default=0.5)
    test = commands.add_parser("evaluate")
    test.add_argument("checkpoint", type=Path)
    test.add_argument("--seed", type=int, default=1001)
    test.add_argument("--envs", type=int, default=10)
    test.add_argument("--batches", type=int, default=3)
    args = parser.parse_args()
    (train if args.command == "train" else evaluate)(args)

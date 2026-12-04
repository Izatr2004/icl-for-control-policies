"""Single-frame RGB + proprioception behavioral cloning for Push-T."""
import argparse
import json
from bisect import bisect_right
from itertools import accumulate
from pathlib import Path

import h5py
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from common import CAMERA, CONTROLLER, ENV_ID, HORIZON


def policy_inputs(obs):
    rgb = torch.as_tensor(obs["sensor_data"][CAMERA]["rgb"])
    state = torch.cat([
        torch.as_tensor(obs["agent"]["qpos"]),
        torch.as_tensor(obs["agent"]["qvel"]),
        torch.as_tensor(obs["extra"]["tcp_pose"]),
    ], dim=-1)
    return rgb, state


class Demonstrations(Dataset):
    def __init__(self, path, episode_ids):
        self.file = h5py.File(path, "r")
        self.episodes = [self.file[f"traj_{episode}"] for episode in episode_ids]
        lengths = []
        for episode in self.episodes:
            actions = episode["actions"]
            rgb = episode[f"obs/sensor_data/{CAMERA}/rgb"]
            if actions.shape[1:] != (7,) or rgb.shape != (len(actions) + 1, 128, 128, 3):
                raise ValueError(f"Unexpected observation/action shape in {episode.name}")
            for field in ("agent/qpos", "agent/qvel", "extra/tcp_pose"):
                if episode[f"obs/{field}"].shape != (len(actions) + 1, 7):
                    raise ValueError(f"Unexpected {field} shape in {episode.name}")
            lengths.append(len(actions))
        self.ends = list(accumulate(lengths))

    def __len__(self):
        return self.ends[-1]

    def __getitem__(self, index):
        episode_index = bisect_right(self.ends, index)
        step = index - (self.ends[episode_index - 1] if episode_index else 0)
        episode = self.episodes[episode_index]
        obs = episode["obs"]
        rgb = torch.from_numpy(obs[f"sensor_data/{CAMERA}/rgb"][step])
        state = np.concatenate([
            obs["agent/qpos"][step], obs["agent/qvel"][step], obs["extra/tcp_pose"][step],
        ])
        return rgb, state, np.clip(episode["actions"][step], -1, 1)


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.camera = nn.Sequential(
            nn.Conv2d(3, 32, 5, stride=4), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2), nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=2), nn.ReLU(),
            nn.Flatten(),
        )
        self.actor = nn.Sequential(
            nn.Linear(64 * 7 * 7 + 21, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 7), nn.Tanh(),
        )

    def forward(self, rgb, state):
        features = self.camera(rgb.permute(0, 3, 1, 2).float() / 255)
        return self.actor(torch.cat((features, state.float()), dim=-1))


def mse(model, batch, device):
    rgb, state, action = (value.to(device) for value in batch)
    return nn.functional.mse_loss(model(rgb, state), action.float())


def train(args, model, device):
    metadata = json.loads(args.demo.with_suffix(".json").read_text())
    env = metadata["env_info"]
    if env["env_id"] != ENV_ID or env["env_kwargs"].get("control_mode") != CONTROLLER:
        raise ValueError(f"Expected {ENV_ID} demonstrations with {CONTROLLER}")
    episode_ids = [episode["episode_id"] for episode in metadata["episodes"]]
    if len(episode_ids) < 2:
        raise ValueError("Need at least two demonstration episodes for a held-out split")
    np.random.default_rng(args.seed).shuffle(episode_ids)
    validation_count = max(1, len(episode_ids) // 10)
    validation_ids = episode_ids[:validation_count]
    train_ids = episode_ids[validation_count:]
    validation = DataLoader(Demonstrations(args.demo, validation_ids), batch_size=args.batch_size)
    training = DataLoader(Demonstrations(args.demo, train_ids), batch_size=args.batch_size, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    best_loss = float("inf")
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(args.epochs):
        model.train()
        for batch in training:
            optimizer.zero_grad()
            loss = mse(model, batch, device)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            validation_loss = sum(
                mse(model, batch, device).item() * len(batch[0]) for batch in validation
            ) / len(validation.dataset)
        print(f"Epoch {epoch + 1}: held-out action MSE {validation_loss:.6f}", flush=True)
        if validation_loss < best_loss:
            best_loss = validation_loss
            torch.save({
                "model": model.state_dict(), "seed": args.seed, "demo": str(args.demo),
                "train_episode_ids": train_ids, "validation_episode_ids": validation_ids,
            }, args.checkpoint)


@torch.inference_mode()
def evaluate(args, model, device):
    import gymnasium as gym
    import mani_skill.envs  # Registers PushT-v1.

    model.load_state_dict(torch.load(args.checkpoint, map_location=device)["model"])
    model.eval()
    env = gym.make(
        ENV_ID, max_episode_steps=HORIZON, obs_mode="rgb", control_mode=CONTROLLER, sim_backend=args.sim_backend,
    )
    successes_once = successes_at_end = 0
    total_return = 0.0
    try:
        for seed in range(args.seed, args.seed + args.episodes):
            obs, _ = env.reset(seed=seed)
            success_once = False
            for _ in range(HORIZON):
                action = model(*(value.to(device) for value in policy_inputs(obs)))
                obs, reward, _, truncated, info = env.step(action.to(env.unwrapped.device))
                success = bool(info["success"].item())
                success_once |= success
                total_return += reward.item()
                if bool(truncated.item()):
                    break
            successes_once += success_once
            successes_at_end += success
    finally:
        env.close()
    print(f"Episodes: {args.episodes}; success-once: {successes_once / args.episodes:.1%}; "
          f"success-at-end: {successes_at_end / args.episodes:.1%}; "
          f"mean return: {total_return / args.episodes:.3f}")


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("train")
    fit.add_argument("demo", type=Path)
    fit.add_argument("checkpoint", type=Path)
    fit.add_argument("--seed", type=int, default=1)
    fit.add_argument("--epochs", type=positive_int, default=10)
    fit.add_argument("--batch-size", type=positive_int, default=128)
    test = commands.add_parser("evaluate")
    test.add_argument("checkpoint", type=Path)
    test.add_argument("--seed", type=int, default=1001)
    test.add_argument("--episodes", type=positive_int, default=100)
    test.add_argument("--sim-backend", choices=["physx_cpu", "physx_cuda"], default="physx_cuda")
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    model = Policy().to(device)
    if args.command == "train":
        train(args, model, device)
    else:
        evaluate(args, model, device)


if __name__ == "__main__":
    main()

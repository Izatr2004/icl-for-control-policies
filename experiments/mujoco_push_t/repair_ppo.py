"""Warm-start PPO with successful scripted strokes and a reset curriculum."""
import argparse
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.distributions import DiagGaussianDistribution

from collect import ScriptedPushT
from env import TARGET_YAW, PushT

STATE_SPEC = mujoco.mjtState.mjSTATE_INTEGRATION


def make_demonstrations(path, count):
    env = PushT()
    states, actions, physics, goals, overlaps = [], [], [], [], []
    try:
        for i in range(count):
            env.quadrants = (i % 4 + 1,)
            seed = 80001 + i
            obs, info = env.reset(seed=seed)
            oracle = ScriptedPushT(env, seed + 1)
            episode = []
            for _ in range(env.horizon):
                action = np.clip(oracle.act(obs, env.get_reset_info()), -1, 1)
                snapshot = np.empty(mujoco.mj_stateSize(env.model, STATE_SPEC))
                mujoco.mj_getState(env.model, env.data, snapshot, STATE_SPEC)
                episode.append((obs, action, snapshot, env.overlap))
                obs, _, _, _, info = env.step(action)
                if info["success"]:
                    for state, cmd, saved, overlap in episode:
                        states.append(state)
                        actions.append(cmd)
                        physics.append(saved)
                        goals.append(env.goal_xy.copy())
                        overlaps.append(overlap)
                    break
    finally:
        env.close()
    if not states:
        raise RuntimeError("No successful scripted demonstrations")
    np.savez_compressed(path, states=states, actions=actions, physics=physics, goals=goals, overlaps=overlaps)
    print(f"Collected {len(states)} steps from scripted episodes that reached the goal", flush=True)


class Curriculum(gym.Wrapper):
    def __init__(self, env, demos):
        super().__init__(env)
        self.demos = demos
        self.fraction = 0.
        self.min_overlap = .6

    def metrics(self):
        env = self.unwrapped
        xy, yaw = env.block_pose
        tip = env.tip
        pose = 2 * env.overlap - 2 * np.linalg.norm(xy - env.goal_xy) - .25 * (1 - np.cos(yaw - TARGET_YAW))
        reach = np.linalg.norm(np.r_[tip[:2] - xy, max(0., tip[2] - .035)])
        return pose, reach

    def reset(self, **kwargs):
        env = self.unwrapped
        obs, info = self.env.reset(**kwargs)
        if env.np_random.random() < self.fraction:
            eligible = np.flatnonzero((self.demos["overlaps"] >= self.min_overlap)
                                      & (self.demos["overlaps"] < .88))
            if len(eligible):
                i = env.np_random.choice(eligible)
                self.env.reset(options={"goal_xy": self.demos["goals"][i]})
                mujoco.mj_setState(env.model, env.data, self.demos["physics"][i], STATE_SPEC)
                mujoco.mj_forward(env.model, env.data)
                env._elapsed_steps = 0
                env.post_step()
                obs, info = env.compute_observation(), env.get_step_info()
        self.previous_pose, self.previous_reach = self.metrics()
        return obs, info

    def step(self, action):
        obs, _, terminated, truncated, info = self.env.step(action)
        pose, reach = self.metrics()
        reward = (12 * (pose - self.previous_pose) + 2 * (self.previous_reach - reach)
                  + .2 * self.unwrapped.overlap + 2 * info["success"])
        self.previous_pose, self.previous_reach = pose, reach
        return obs, float(reward), terminated, truncated, info


def camera_observations(demos):
    env = PushT(modality="camera")
    try:
        env.reset(seed=0)
        rows = {key: [] for key in ("rgb", "proprio", "goal")}
        for state, xy in zip(demos["physics"], demos["goals"]):
            mujoco.mj_setState(env.model, env.data, state, STATE_SPEC)
            mujoco.mj_forward(env.model, env.data)
            env.goal_xy = xy
            obs = env.compute_observation()
            for key in rows:
                rows[key].append(obs[key])
        return {key: np.stack(value) for key, value in rows.items()}
    finally:
        env.close()


def warm_start(model, obs, targets, epochs, seed):
    rng = np.random.default_rng(seed)
    optimizer = torch.optim.Adam(model.policy.parameters(), lr=3e-4)
    model.policy.set_training_mode(True)
    if isinstance(obs, dict):
        obs = dict(obs)
        obs["rgb"] = np.moveaxis(obs["rgb"], -1, 1)
    for epoch in range(epochs):
        losses = []
        for ids in np.array_split(rng.permutation(len(targets)), max(1, len(targets)//128)):
            batch = {key: value[ids] for key, value in obs.items()} if isinstance(obs, dict) else obs[ids]
            inputs, _ = model.policy.obs_to_tensor(batch)
            distribution = model.policy.get_distribution(inputs)
            if not isinstance(distribution, DiagGaussianDistribution):
                raise TypeError("Expected a Gaussian joint-delta policy")
            loss = torch.nn.functional.mse_loss(distribution.distribution.mean, torch.as_tensor(targets[ids], dtype=torch.float32))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        print(f"Warm start epoch {epoch + 1}: MSE {np.mean(losses):.5f}", flush=True)


def train(args):
    data = args.out.parent / "successful-strokes.npz"
    if not data.exists():
        make_demonstrations(data, args.demonstrations)
    with np.load(data) as handle:
        demos = dict(handle)
    env = Curriculum(PushT(modality=args.modality), demos)
    camera = args.modality == "camera"
    try:
        model = PPO("MultiInputPolicy" if camera else "MlpPolicy", env,
                    n_steps=1024, batch_size=128, n_epochs=5, target_kl=.03,
                    learning_rate=1e-4, gamma=.995, seed=args.seed, device="cpu", verbose=1,
                    policy_kwargs={"log_std_init": -1.7, "net_arch": [128, 128]})
        obs = camera_observations(demos) if camera else demos["states"]
        warm_start(model, obs, demos["actions"], epochs=args.epochs, seed=args.seed)
        model.save(args.out / "warm")
        callback = CheckpointCallback(25_000, str(args.out / "checkpoints"))
        for fraction, threshold, part in ((.85, .60, .25), (.65, .30, .25), (.30, .05, .25), (0., 0., .25)):
            env.fraction, env.min_overlap = fraction, threshold
            print(f"Reset curriculum: {fraction:.0%} from demonstrations, minimum overlap {threshold}", flush=True)
            model.learn(total_timesteps=max(1024, round(args.steps * part)),
                        reset_num_timesteps=False, callback=callback)
            model.save(args.out / f"stage-{fraction:.2f}.zip")
        model.save(args.out / "ppo")
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--modality", choices=("state", "camera"), default="state")
    parser.add_argument("--steps", type=int, default=400_000)
    parser.add_argument("--demonstrations", type=int, default=160)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--seed", type=int, default=71001)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    train(args)

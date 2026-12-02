"""PPO on bounded Cartesian stick deltas, executed by the OCBench joint controller."""
import argparse
import json
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback

from env import CENTER, PushT, TARGET_YAW


class StickControl(gym.Wrapper):
    """Hold each Cartesian command for five 50 Hz steps."""

    def __init__(self, modality):
        super().__init__(PushT(modality=modality))
        self.curriculum_fraction = 0.
        self.guidance = 0.
        self.push_steps = 0
        self.action_space = gym.spaces.Box(-1., 1., (3,), dtype=np.float32)
        if modality == "state":
            self.observation_space = gym.spaces.Box(-np.inf, np.inf, (8,), dtype=np.float32)

    def observe(self, obs):
        e = self.unwrapped
        if e.modality == "camera":
            return obs
        xy, yaw = e.block_pose
        return np.r_[5 * (e.tip[:2] - xy), 10 * e.tip[2],
                     5 * (e.goal_xy - xy), np.sin(yaw), np.cos(yaw),
                     5 * (xy[0] - CENTER[0])].astype(np.float32)

    def potential(self):
        e = self.unwrapped
        xy, yaw = e.block_pose
        direction = e.goal_xy - xy
        distance = np.linalg.norm(direction)
        behind = xy - .065 * direction / max(distance, .001)
        reach = np.linalg.norm(e.tip - np.r_[behind, .022])
        return 2 * e.overlap - 4 * distance - .3 * (1 - np.cos(yaw - TARGET_YAW)) - 1.5 * reach

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        env = self.unwrapped
        if self.curriculum_fraction and env.np_random.random() < self.curriculum_fraction:
            direction = env.np_random.uniform(-np.pi, np.pi)
            offset = env.np_random.uniform(.025, .075) * np.array([np.cos(direction), np.sin(direction)])
            xy = env.goal_xy + offset
            if np.linalg.norm(xy - env.tip[:2]) > .15:
                yaw = TARGET_YAW + env.np_random.uniform(-.55, .55)
                env.data.joint("push_t_joint").qpos[:] = [*xy, .021, np.cos(yaw/2), 0, 0, np.sin(yaw/2)]
                mujoco.mj_forward(env.model, env.data)
                env._elapsed_steps = 0
                env.post_step()
                obs, info = env.compute_observation(), env.get_step_info()
        self.push_steps = 0
        self.previous = self.potential()
        return self.observe(obs), info

    def step(self, action):
        e = self.unwrapped
        # Neutral vertical action commands contact height. Positive values permit lifting.
        target = np.r_[e.tip[:2] + .045 * action[:2], .022 + .065 * max(0., action[2])]
        target = np.clip(target, [.18, -.37, .018], [.69, .37, .105])
        progress_reward = 0.
        if self.guidance:
            xy, yaw = e.block_pose
            direction = e.goal_xy - xy
            direction /= max(np.linalg.norm(direction), .001)
            side = np.array([-direction[1], direction[0]])
            # An off-center force creates a moment about the block center.
            angle = np.angle(np.exp(1j * (TARGET_YAW - yaw)))
            behind = xy - .10 * direction - .05 * np.tanh(2 * angle) * side
            if self.push_steps == 0 and np.linalg.norm(e.tip[:2] - behind) < .035:
                self.push_steps = 6
            if self.push_steps:
                waypoint = np.r_[e.tip[:2] + .04 * direction, .023]
                self.push_steps -= 1
            else:
                waypoint = np.r_[behind, .068 if np.linalg.norm(e.tip[:2] - behind) > .055 else .023]
            previous_distance = np.linalg.norm(e.tip - waypoint)
        peak = 0.
        for _ in range(5):
            joints = e.joint_position_action(target, 0., .8)
            obs, _, term, trunc, info = self.env.step(joints)
            peak = max(peak, info["overlap"])
            if term or trunc:
                break
        if self.guidance:
            progress_reward = self.guidance * (previous_distance - np.linalg.norm(e.tip - waypoint))
        potential = self.potential()
        reward = progress_reward + 10 * (potential - self.previous) + .25 * info["overlap"] + 3 * info["success"]
        self.previous = potential
        info["peak_within_command"] = peak
        return self.observe(obs), float(reward), term, trunc, info


def run(args):
    env = StickControl(args.modality)
    try:
        if args.command == "train":
            model = PPO("MultiInputPolicy" if args.modality == "camera" else "MlpPolicy", env,
                        n_steps=512, batch_size=128, n_epochs=6, gamma=.98,
                        learning_rate=.0003, target_kl=.025, device="cpu", verbose=1,
                        policy_kwargs=dict(net_arch=[128, 128], log_std_init=-.6), seed=args.seed)
            if args.checkpoint:
                model = PPO.load(args.checkpoint, device="cpu", env=env)
            stages = (.85, .6, .3, 0.) if args.curriculum else (0.,)
            callback = CheckpointCallback(10000, str(args.out/"checkpoints"))
            for fraction in stages:
                env.curriculum_fraction = fraction
                env.guidance = 15 * fraction if args.stroke_guidance else 0.
                model.learn(args.steps // len(stages), reset_num_timesteps=False, callback=callback)
                model.save(args.out / f"step-{model.num_timesteps}.zip")
            model.save(args.out/"ppo.zip")
        else:
            model = PPO.load(args.checkpoint, device="cpu", env=env)
            rows = []
            for q in range(1, 5):
                env.unwrapped.quadrants = (q,)
                for i in range(args.episodes):
                    seed = args.seed + q * 10000 + i
                    obs, _ = env.reset(seed=seed)
                    peak = 0.
                    while True:
                        obs, _, term, trunc, info = env.step(model.predict(obs, deterministic=True)[0])
                        peak = max(peak, info["peak_within_command"])
                        if term or trunc:
                            break
                    rows.append(dict(seed=seed, quadrant=q, peak_overlap=peak,
                                     success_once=peak>=.9, success_end=info["success"]))
            (args.out/"evaluation.json").write_text(json.dumps(rows, indent=2))
            print(sum(r["success_end"] for r in rows), "finished out of", len(rows), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("train", "eval"))
    p.add_argument("out", type=Path)
    p.add_argument("--modality", choices=("state","camera"), default="state")
    p.add_argument("--stroke-guidance", action="store_true", help="Shape early curriculum rewards for approach and push progress.")
    p.add_argument("--curriculum", action="store_true", help="Mix in shorter translation and rotation errors during training.")
    p.add_argument("--steps", type=int, default=100000)
    p.add_argument("--seed", type=int, default=71001)
    p.add_argument("--episodes", type=int, default=25)
    p.add_argument("--checkpoint", type=Path)
    args=p.parse_args()
    if args.command == "eval" and not args.checkpoint:
        p.error("evaluation requires --checkpoint")
    args.out.mkdir(parents=True, exist_ok=True)
    run(args)

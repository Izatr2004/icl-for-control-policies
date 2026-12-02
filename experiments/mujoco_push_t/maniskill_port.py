"""Variable-goal state PPO with the ManiSkill Push-T task contract on a UR5e."""
import argparse
import copy
import json
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from env import CENTER, SIGNS, TARGET_YAW, PushT, footprint

BATCH = 256 * 100
UPDATES = 50_000_000 // BATCH


class StatePushT(PushT):
    def __init__(self, training=False):
        super().__init__(horizon=100)
        self.set_timesteps(physics_timestep=.01, control_timestep=.05)
        self.training = training
        self.arm_library = None

    def add_objects(self, arena):
        super().add_objects(arena)
        for i, fraction in enumerate((4/7, 3/7)):
            geom = arena.find("geom", f"t_part_{i}")
            geom.mass = .8 * fraction
            geom.friction = (3., .004, .0001)

    def build_library(self):
        rng = np.random.default_rng(0)
        poses, tips = [], []
        for _ in range(3000):
            # Translate ManiSkill's tip workspace by +0.596 m in world x.
            desired = rng.uniform([.236, -.30, .024], [.596, .30, .024])
            self.data.qpos[self._arm_joint_ids] = self._home_qpos
            mujoco.mj_forward(self.model, self.data)
            for _ in range(12):
                if np.linalg.norm(self.tip - desired) < .003:
                    break
                cmd = self.joint_position_action(desired, 0., .8)
                delta = self.unnormalize_action(cmd)[:6]
                self.data.qpos[self._arm_joint_ids] += delta
                mujoco.mj_forward(self.model, self.data)
            if np.linalg.norm(self.tip - desired) < .01:
                poses.append(self.data.qpos[self._arm_joint_ids].copy())
                tips.append(self.tip[:2])
            if len(poses) == 600:
                return np.array(poses), np.array(tips)
        raise RuntimeError(f"Only {len(poses)} reachable UR5e stick starts")

    def initialize_episode(self):
        if self.arm_library is None:
            self.arm_library = self.build_library()
        rng = self.np_random
        q = rng.choice(self.quadrants)
        self.goal_xy = (CENTER + SIGNS[q-1] * rng.uniform([.02,.03],[.10,.20])
                        if self._explicit_goal is None else np.asarray(self._explicit_goal))
        self.goal_shape = footprint(self.goal_xy, TARGET_YAW)
        while True:
            xy = rng.uniform([.296,-.28],[.576,.28])
            if .08 <= np.linalg.norm(xy-self.goal_xy) <= .30:
                break
        yaw = rng.uniform(0, 2*np.pi)
        self.data.joint("push_t_joint").qpos[:] = [*xy,.021,np.cos(yaw/2),0,0,np.sin(yaw/2)]
        self.data.mocap_pos[self.goal_mocap] = [*self.goal_xy,.001]
        self.data.mocap_quat[self.goal_mocap] = [np.cos(TARGET_YAW/2),0,0,np.sin(TARGET_YAW/2)]
        poses, tips = self.arm_library
        candidates = np.flatnonzero(np.linalg.norm(tips-xy,axis=1) >= .15)
        self.data.qpos[self._arm_joint_ids] = poses[rng.choice(candidates)] + rng.normal(0,.02,6)
        mujoco.mj_forward(self.model,self.data)
        self.set_control(np.zeros(6))
        self.pre_step()
        self._elapsed_steps = 0
        self.post_step()

    @property
    def observation_space(self):
        return gym.spaces.Box(-np.inf, np.inf, (29,), dtype=np.float32)

    @property
    def action_space(self):
        return gym.spaces.Box(-1, 1, (6,), dtype=np.float32)

    def set_control(self, action):
        target = self.data.qpos[self._arm_joint_ids] + .1 * np.clip(action, -1, 1)
        ids = self._arm_actuator_ids
        self.data.ctrl[ids] = np.clip(target, *self.model.actuator_ctrlrange[ids].T)
        self.data.ctrl[self._gripper_actuator_ids] = 255 * .8

    def compute_observation(self):
        quat = np.empty(4)
        mujoco.mju_mat2Quat(quat, self.data.site_xmat[self._pinch_site_id])
        return np.r_[self.data.qpos[self._arm_joint_ids], self.data.qvel[self._arm_joint_ids],
                     self.tip, quat, self.goal_xy, .001, self.data.joint("push_t_joint").qpos].astype(np.float32)

    def compute_reward(self):
        if self._success:
            return 1.
        xy, yaw = self.block_pose
        distance = np.linalg.norm(xy-self.goal_xy)
        reach = np.linalg.norm(self.tip-self.data.joint("push_t_joint").qpos[:3])
        rotation = .5 * ((1 + np.cos(yaw-TARGET_YAW))/2)**2
        translation = .5 * (1-np.tanh(5*distance))**2
        return (rotation + translation + np.sqrt(1-np.tanh(5*reach))/20) / 3

    def truncate_episode(self):
        # SB3 bootstraps at truncation, as the ManiSkill runner does at partial resets.
        return super().truncate_episode() or (self.training and self._success)


def vector_env(n, training):
    # All slots use the same immutable robot model and independent MuJoCo state.
    prototype = StatePushT(training)
    prototype.reset(seed=0)
    def make():
        env = copy.copy(prototype)
        env._data = mujoco.MjData(prototype.model)
        env._np_random = None
        return env
    return DummyVecEnv([make for _ in range(n)])


def evaluate(model, env, seed):
    rows = []
    for q in range(1, 5):
        env.set_attr("quadrants", (q,))
        env.seed(seed + 1000*q)
        obs = env.reset()
        reached = np.zeros(env.num_envs, dtype=bool)
        for _ in range(100):
            obs, _, _, info = env.step(model.predict(obs, deterministic=True)[0])
            end = np.array([x["success"] for x in info])
            reached |= end
        rows.append(dict(quadrant=q, episodes=env.num_envs, reached=int(reached.sum()), finished=int(end.sum())))
    return rows


def train(out):
    env = vector_env(256, True)
    latest = out/"latest.zip"
    try:
        model = (PPO.load(latest, env=env, device="cpu") if latest.exists() else PPO(
            "MlpPolicy", env, n_steps=100, batch_size=800, n_epochs=8, gamma=.99, gae_lambda=.9,
            learning_rate=.0003, target_kl=.1/1.5, clip_range=.2, vf_coef=.25, ent_coef=0.,
            policy_kwargs=dict(net_arch=[256,256,256], log_std_init=-.5,
                               activation_fn=torch.nn.Tanh), seed=21, device="cpu", verbose=1))
        if not latest.exists():
            with torch.no_grad():
                model.policy.action_net.weight.mul_(np.sqrt(2))
        for end in [*range(1, UPDATES, 25), UPDATES]:
            remaining = end*BATCH-model.num_timesteps
            if remaining <= 0:
                continue
            model.learn(remaining, reset_num_timesteps=False)
            checkpoint = out/f"update-{end:04}.zip"
            model.save(out/"pending.zip")
            (out/"pending.zip").replace(checkpoint)
            # Atomic latest pointer allows restarting after a host interruption.
            link = out/"latest-new"
            link.unlink(missing_ok=True)
            link.symlink_to(checkpoint.name)
            link.replace(latest)
            print(f"Saved {checkpoint} at {model.num_timesteps} transitions",flush=True)
    finally:
        env.close()


def select(out):
    env = vector_env(100, False)
    try:
        rows = []
        for path in sorted(out.glob("update-*.zip"))[-10:]:
            model = PPO.load(path, device="cpu")
            rows.append(dict(checkpoint=path.name, validation=evaluate(model, env, 1001)))
        def rank(row):
            reached = [q["reached"] for q in row["validation"]]
            return min(reached), sum(reached), row["checkpoint"]
        best = max(rows, key=rank)
        model = PPO.load(out/best["checkpoint"], device="cpu")
        result = dict(candidates=rows, selected=best["checkpoint"], test=evaluate(model, env, 5001))
        (out/"selection.json").write_text(json.dumps(result,indent=2))
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("train","select"))
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    (train if args.command == "train" else select)(args.out)

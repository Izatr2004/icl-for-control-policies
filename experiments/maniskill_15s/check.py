"""Verify teacher inputs, shared resets, and timeout at exactly 15 seconds."""
import json
import sys
from pathlib import Path

import gymnasium as gym
import torch
from mani_skill.utils import gym_utils
from mani_skill.utils.wrappers.flatten import FlattenRGBDObservationWrapper

from task import ENV_ID, STEPS

if __name__ == "__main__":
    report = {}
    starts = None
    for mode in ("state", "rgb"):
        env = gym.make(ENV_ID, obs_mode=mode, num_envs=4, sim_backend="physx_cuda",
                       control_mode="pd_joint_delta_pos")
        try:
            base = env.unwrapped
            assert base.control_freq == 20 and gym_utils.find_max_episode_steps_value(env) == STEPS
            raw, _ = env.reset(seed=21)
            start = torch.cat((base.agent.robot.get_qpos(), base.tee.pose.raw_pose, base.goal_tee.pose.p), dim=1)
            if mode == "rgb":
                assert torch.allclose(start, starts, atol=1e-4)
                assert set(raw["extra"]) == {"tcp_pose", "goal_xy"}
                assert set(raw["agent"]) == {"qpos", "qvel"}
                assert torch.equal(raw["extra"]["goal_xy"], base.goal_tee.pose.p[:, :2])
                env = FlattenRGBDObservationWrapper(env, rgb=True, depth=False, state=True)
                obs, _ = env.reset(seed=21)
                assert obs["state"].shape == (4, 23) and obs["rgb"].shape == (4, 64, 64, 3)
                assert obs["rgb"].max() > obs["rgb"].min()
                shape = {k: list(v.shape[1:]) for k, v in obs.items()}
            else:
                assert raw.shape == (4, 31)
                starts = start.clone()
                shape = list(raw.shape[1:])
            action = torch.zeros((4, 7), device=base.device)
            for step in range(1, STEPS + 1):
                _, _, _, truncated, _ = env.step(action)
                assert torch.all(truncated == (step == STEPS))
            report[mode] = dict(observation=shape, horizon_steps=STEPS, control_hz=base.control_freq)
        finally:
            env.close()
    Path(sys.argv[1]).write_text(json.dumps(report, indent=2))
    print(report, flush=True)

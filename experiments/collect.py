"""Collect aligned RGB, privileged observations and executed actions."""
import argparse
import runpy
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from mani_skill.utils import common

from camera_bc import Policy, policy_inputs
from state_ppo import PushTFullStateEnv
from common import CONTROLLER, HORIZON

PPO = Path(__file__).resolve().parents[1] / ".local/ManiSkill/examples/baselines/ppo/ppo.py"


def privileged(env):
    return common.flatten_state_dict({
        "agent": env.agent.get_proprioception(),
        "extra": {
            "tcp_pose": env.agent.tcp.pose.raw_pose,
            "goal_pos": env.goal_tee.pose.p,
            "obj_pose": env.tee.pose.raw_pose,
            "sim_state": env.get_state(),
        },
    }, use_torch=True, device=env.device)


@torch.inference_mode()
def collect(args):
    env = gym.make("PushTFullState-v1", num_envs=args.envs,
                   control_mode=CONTROLLER, obs_mode="rgb" if args.rgb or args.student else "state",
                   sim_backend="physx_cuda")
    base = env.unwrapped
    state_dim = privileged(base).shape[-1]
    from types import SimpleNamespace
    spaces = SimpleNamespace(single_observation_space=gym.spaces.Box(-np.inf, np.inf, (state_dim,)),
                             single_action_space=base.single_action_space)
    expert = runpy.run_path(str(PPO))["Agent"](spaces).to(base.device)
    expert.load_state_dict(torch.load(args.expert, map_location=base.device, weights_only=True))
    expert.eval()
    student = None
    if args.student:
        if args.geometry_student:
            from geometry_bc import GeometryPolicy, geometry
            student = GeometryPolicy().to(base.device).eval()
        elif args.pose_student:
            from vision_pose_bc import PosePolicy
            student = PosePolicy().to(base.device).eval()
        else:
            student = Policy().to(base.device).eval()
        student.load_state_dict(torch.load(args.student, map_location=base.device, weights_only=True)["model"])
    args.output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    success_once = success_end = 0
    total = 0
    try:
        for batch in range(args.batches):
            seeds = rng.integers(0, 2**31 - 1, size=args.envs).tolist()
            obs, _ = env.reset(seed=seeds)
            ever = torch.zeros(args.envs, dtype=torch.bool, device=base.device)
            records = {}
            history = []
            for step in range(HORIZON):
                states = privileged(base) if isinstance(obs, dict) else obs
                expert_action = expert.get_action(states, deterministic=True).clamp(-1, 1)
                record = {"state": states, "expert_action": expert_action}
                action = expert_action
                if isinstance(obs, dict):
                    rgb, proprio = policy_inputs(obs)
                    if args.rgb:
                        record.update(rgb=rgb, proprio=proprio)
                    if student is not None:
                        use_expert = torch.rand((args.envs, 1), device=base.device) < args.mix
                        if args.geometry_student:
                            features = geometry(rgb)
                            if not history:
                                history = [features] * 4
                            sequence = torch.stack((features, history[-1], history.pop(0)), dim=1)
                            history.append(features)
                            student_action = student(sequence, proprio)[0]
                        elif args.pose_student:
                            if not history:
                                history = [rgb] * 3
                            student_action = student(rgb, history.pop(0), proprio)[0]
                            history.append(rgb)
                        else:
                            student_action = student(rgb, proprio)
                        action = torch.where(use_expert, expert_action, student_action)
                record["action"] = action
                for key, value in record.items():
                    records.setdefault(key, []).append(value.cpu().numpy().copy())
                obs, _, _, _, info = env.step(action)
                success = info["success"]
                ever |= success
            success_once += ever.sum().item()
            success_end += success.sum().item()
            total += args.envs
            np.savez(args.output / f"batch-{batch:04d}.npz",
                     **{key: np.stack(values, axis=1) for key, values in records.items()},
                     starts=np.asarray(seeds), success_once=ever.cpu().numpy(),
                     success_end=success.cpu().numpy())
            print(f"{total} episodes: success once {success_once / total:.1%}, end {success_end / total:.1%}", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("expert", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--student", type=Path)
    architecture = parser.add_mutually_exclusive_group()
    architecture.add_argument("--pose-student", action="store_true")
    architecture.add_argument("--geometry-student", action="store_true")
    parser.add_argument("--rgb", action="store_true")
    parser.add_argument("--envs", type=int, default=16)
    parser.add_argument("--batches", type=int, default=8)
    parser.add_argument("--seed", type=int, default=31415)
    parser.add_argument("--mix", type=float, default=0)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    collect(args)

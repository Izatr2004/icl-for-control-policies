"""Synchronous multi-GPU continuation of the goal-visible 15-second camera PPO."""
import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import random
import sys
from time import perf_counter

import gymnasium as gym
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from mani_skill.utils.wrappers.flatten import FlattenRGBDObservationWrapper
from mani_skill.vector.wrappers.gymnasium import ManiSkillVectorEnv

from branch_ppo import BASELINE, BATCH, save_report
from neil_camera_15s import NEIL_15S_ENV_ID, STAGES, STEPS
from task import BRANCH_ENV_ID

sys.path.insert(0, str(BASELINE.resolve()))
from ppo_rgb import Agent, Args, DictArray

ROLLOUT = 100
ENVS = BATCH // ROLLOUT
MINIBATCHES = 32
EPOCHS = 8
EVAL_ENVS = 64


class CameraAgent(Agent):
    def forward(self, observations, actions):
        return self.get_action_and_value(observations, actions)


def make_env(count, device, *, partial_reset, evaluation=False, env_id=NEIL_15S_ENV_ID):
    env = gym.make(env_id, num_envs=count, obs_mode="rgb", render_mode="all",
                   sim_backend=f"physx_cuda:{device.index}", render_backend=f"sapien_cuda:{device.index}",
                   control_mode="pd_joint_delta_pos", reconfiguration_freq=1 if evaluation else None)
    env = FlattenRGBDObservationWrapper(env, rgb=True, depth=False, state=True)
    return ManiSkillVectorEnv(env, count, ignore_terminations=not partial_reset, record_metrics=True)


def save_pair(model_path, model, optimizer):
    # Publish the model last so a resumable checkpoint always has its matching Adam state.
    optim_path = Path(str(model_path) + ".optim")
    for target, state in ((optim_path, optimizer.state_dict()), (model_path, model.state_dict())):
        temp = Path(str(target) + ".tmp")
        torch.save(state, temp)
        temp.replace(target)


@torch.no_grad()
def evaluate_batch(env, actor, count, device, horizon=STEPS):
    obs, _ = env.reset()
    stats = torch.zeros(4, device=device)
    for _ in range(horizon):
        obs, _, _, _, info = env.step(actor.get_action(obs, deterministic=True))
        if "final_info" in info:
            mask = info["_final_info"]
            ep = info["final_info"]["episode"]
            stats += torch.stack((mask.sum(), ep["success_once"][mask].sum(),
                                  ep["success_at_end"][mask].sum(), ep["return"][mask].sum()))
    dist.all_reduce(stats)
    episodes, reached, finished, returns = stats.tolist()
    if int(episodes) != count:
        raise RuntimeError(f"Expected {count} full {horizon}-step evaluations, received {episodes}")
    return dict(episodes=int(episodes), reached=int(reached), finished=int(finished), mean_return=returns/episodes)


class Rollout:
    def __init__(self, env, count, device):
        shape = (ROLLOUT, count)
        self.obs = DictArray(shape, env.single_observation_space, device=device)
        self.actions = torch.empty((*shape, 7), device=device)
        self.logp, self.rewards, self.values, self.dones, self.final, self.adv = (
            torch.empty(shape, device=device) for _ in range(6))
        self.flat_obs = self.obs.reshape((-1,))
        self.flat_actions = self.actions.flatten(0, 1)
        self.flat_logp = self.logp.flatten()
        self.flat_adv = self.adv.flatten()

    @torch.no_grad()
    def collect(self, env, actor, obs, cfg):
        self.final.zero_()
        for step in range(ROLLOUT):
            self.obs[step] = obs
            action, logp, _, value = actor.get_action_and_value(obs)
            self.actions[step] = action
            self.logp[step] = logp
            self.values[step] = value.flatten()
            obs, reward, term, trunc, info = env.step(action)
            self.dones[step] = term | trunc
            self.rewards[step] = reward.view(-1)
            if "final_info" in info:
                mask = info["_final_info"]
                terminal_obs = {k: v[mask] for k, v in info["final_observation"].items()}
                self.final[step, mask] = actor.get_value(terminal_obs).flatten()
        next_value = actor.get_value(obs).flatten()
        tail = 0
        for t in reversed(range(ROLLOUT)):
            live = 1 - self.dones[t]
            # Match the installed ManiSkill baseline, including its terminal-observation bootstrap.
            delta = self.rewards[t] + cfg.gamma * (live * next_value + self.final[t]) - self.values[t]
            tail = delta + cfg.gamma * cfg.gae_lambda * live * tail
            self.adv[t] = tail
            next_value = self.values[t]
        self.flat_returns = (self.adv + self.values).flatten()
        return obs


def update(model, optimizer, data, rng, device, cfg, world):
    """Each minibatch has equal-size rank shards and one global PPO/Adam step."""
    total_steps = 0
    global_mb = BATCH // MINIBATCHES
    for _ in range(EPOCHS):
        order = torch.from_numpy(rng.permutation(len(data.flat_adv))).to(device).view(MINIBATCHES, -1)
        # Compute global sample means and unbiased SDs once for all minibatches in this epoch.
        advantages = data.flat_adv[order].double()
        moments = torch.stack((advantages.sum(1), advantages.square().sum(1)))
        dist.all_reduce(moments)
        means = moments[0] / global_mb
        stds = torch.sqrt(((moments[1] - moments[0] * means) / (global_mb - 1)).clamp_min(0))
        for j, indices in enumerate(order):
            _, logp, entropy, value = model(data.flat_obs[indices], data.flat_actions[indices])
            logratio = logp - data.flat_logp[indices]
            ratio = logratio.exp()
            kl = ((ratio - 1) - logratio).detach().mean()
            dist.all_reduce(kl)
            if kl.item() / world > cfg.target_kl:
                # Finish DDP's current backward pass without taking an Adam step.
                optimizer.zero_grad(set_to_none=True)
                (logp.sum() * 0 + value.sum() * 0).backward()
                return total_steps
            adv = (data.flat_adv[indices] - means[j].float()) / (stds[j].float() + 1e-8)
            policy_loss = torch.maximum(-adv * ratio, -adv * ratio.clamp(1-cfg.clip_coef, 1+cfg.clip_coef)).mean()
            value_loss = .5 * (value.flatten() - data.flat_returns[indices]).square().mean()
            loss = policy_loss + cfg.vf_coef * value_loss - cfg.ent_coef * entropy.mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            optimizer.step()
            total_steps += 1
    return total_steps


def train_distributed(args):
    rank = int(os.environ["LOCAL_RANK"])
    world = int(os.environ["WORLD_SIZE"])
    if world not in (2, 4) or torch.cuda.device_count() != world:
        raise ValueError("Expected two or four reserved local GPUs")
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group("nccl", timeout=timedelta(minutes=4), device_id=device)
    stage_size, lr, partial = STAGES[args.stage]
    if not (0 <= args.completed < args.completed + args.updates <= stage_size):
        raise ValueError("Update range exceeds this stage")
    seed = 2 + rank * 1_000_003 + args.completed * ENVS
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    rng = np.random.default_rng(seed)
    cfg = Args(gamma=.99, target_kl=.2)
    env_id = BRANCH_ENV_ID if args.horizon == 100 else NEIL_15S_ENV_ID
    train_env = make_env(ENVS // world, device, partial_reset=partial, env_id=env_id)
    eval_env = make_env(EVAL_ENVS // world, device, partial_reset=False, evaluation=True, env_id=env_id)
    try:
        obs, _ = train_env.reset(seed=seed)
        eval_env.reset(seed=seed)
        assert obs["rgb"].shape == (ENVS//world,128,128,3) and obs["state"].shape == (ENVS//world,24)
        actor = CameraAgent(train_env, obs).to(device)
        actor.load_state_dict(torch.load(args.checkpoint, weights_only=True, map_location=device))
        optimizer = torch.optim.Adam(actor.parameters(), lr=lr, eps=1e-5)
        optimizer.load_state_dict(torch.load(str(args.checkpoint)+".optim", weights_only=True, map_location="cpu"))
        for group in optimizer.param_groups:
            group["lr"] = lr
        model = DistributedDataParallel(actor, device_ids=[rank], broadcast_buffers=False, gradient_as_bucket_view=True)
        data = Rollout(train_env, ENVS//world, device)
        goals = [torch.empty(3, device=device) for _ in range(world)]
        dist.all_gather(goals, train_env.unwrapped.goal_tee.pose.p[0].contiguous())
        if len(set(tuple(g.tolist()) for g in goals)) != world:
            raise RuntimeError("Rollout shards sampled duplicate initial goals")
        offset = sum(s[0] for s in STAGES[:args.stage])
        if rank == 0:
            args.out.mkdir(parents=True, exist_ok=True)
            settings = dict(stage=args.stage, completed_updates_at_start=args.completed, updates=args.updates,
                            checkpoint=str(args.checkpoint), world_size=world, device_uuids=os.environ["CUDA_VISIBLE_DEVICES"],
                            global_batch=BATCH, global_minibatch=BATCH//MINIBATCHES, epochs=EPOCHS, gamma=cfg.gamma,
                            lr=lr, horizon=args.horizon, rollout_steps=ROLLOUT, reset_on_success=partial, shard_goals=[g.tolist() for g in goals])
            save_report(args.out/"config.json", settings)
            print(json.dumps(settings), flush=True)
        dist.barrier()
        start = perf_counter()
        for i in range(args.updates):
            completed = args.completed + i
            actor.eval()
            if completed % args.interval == 0:
                metrics = evaluate_batch(eval_env, actor, EVAL_ENVS, device, args.horizon)
                if rank == 0:
                    print(f"{args.horizon // 20}-second evaluation", json.dumps(metrics), flush=True)
            obs = data.collect(train_env, actor, obs, cfg)
            model.train()
            adam_steps = update(model, optimizer, data, rng, device, cfg, world)
            torch.cuda.synchronize(device)
            dist.barrier()
            if rank == 0:
                stage_done = completed+1
                if stage_done % args.interval == 0 or (args.save_chunk and i+1 == args.updates):
                    save_pair(args.out/f"ckpt_{i+2}.pt", actor, optimizer)
                if stage_done == stage_size:
                    save_pair(args.out/"final_ckpt.pt", actor, optimizer)
                elif args.benchmark and i+1 == args.updates:
                    save_pair(args.out/"benchmark.pt", actor, optimizer)
                elapsed = perf_counter()-start
                row = dict(stage=args.stage, stage_updates=stage_done, transitions=(offset+stage_done)*BATCH,
                           measured_updates=i+1, elapsed_s=elapsed, transitions_per_second=(i+1)*BATCH/elapsed,
                           adam_steps=adam_steps)
                save_report(args.out/"progress.json", row)
                print(json.dumps(row), flush=True)
        dist.barrier()
    finally:
        eval_env.close()
        train_env.close()
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stage", type=int, choices=range(len(STAGES)), required=True)
    parser.add_argument("--completed", type=int, required=True)
    parser.add_argument("--updates", type=int, required=True)
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--horizon", type=int, choices=(100, STEPS), default=STEPS)
    parser.add_argument("--interval", type=int, default=5, help="Updates between evaluations and resumable saves")
    parser.add_argument("--save-chunk", action="store_true")
    options = parser.parse_args()
    if options.interval < 1:
        parser.error("--interval must be positive")
    train_distributed(options)

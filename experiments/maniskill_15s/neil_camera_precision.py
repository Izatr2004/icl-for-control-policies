"""PPO correction to the frozen camera actor using the red T's geometry in its own image."""
import json
import math
from pathlib import Path
import time

import torch
from torch import nn
from torch.distributions import Normal
from torch.nn import functional as F

from branch_ppo import save_report
import neil_camera_repair as repair

# Keep the exact parent action at initialization, including the native actuator limits.
class PrecisionActor(nn.Module):
    def __init__(self, env, obs):
        super().__init__()
        self.parent = repair.Agent(env, obs).requires_grad_(False)
        self.actor = self.head(7)
        self.critic = self.head(1)
        self.logstd = nn.Parameter(torch.full((7,), math.log(.18)))
        self.register_buffer("center", torch.zeros(41))
        self.register_buffer("scale", torch.ones(41))
        axis = torch.arange(128, dtype=torch.float32) / 64 - 1
        y, x = torch.meshgrid(axis, axis, indexing="ij")
        terms = [torch.ones_like(x), x, y, x*x, x*y, y*y, x**3, x*x*y, x*y*y, y**3]
        self.register_buffer("basis", torch.stack(terms, -1).reshape(-1, 10), persistent=False)

    @staticmethod
    def head(out):
        net = nn.Sequential(nn.Linear(41, 192), nn.Tanh(), nn.Linear(192, 128), nn.Tanh(), nn.Linear(128, out))
        nn.init.zeros_(net[-1].weight)
        nn.init.zeros_(net[-1].bias)
        return net

    @torch.no_grad()
    def moments(self, rgb):
        # Same red mask and central moments as experiments/geometry_bc.py, formed in one matrix product.
        r, g, b = rgb.to(torch.int16).unbind(-1)
        mask = ((r - g > 45) & (r - b > 45)).flatten(1).float()
        sums = mask @ self.basis
        area = sums[:, 0].clamp_min(1)
        x, y, xx, xy, yy, xxx, xxy, xyy, yyy = (sums[:, 1:] / area[:, None]).unbind(1)
        return torch.stack((x, y, area.log(), 64*(xx-x*x), 64*(xy-x*y), 64*(yy-y*y),
                            512*(xxx-3*x*xx+2*x**3), 512*(xxy-y*xx-2*x*xy+2*x*x*y),
                            512*(xyy-x*yy-2*y*xy+2*x*y*y), 512*(yyy-3*y*yy+2*y**3)), 1)

    @torch.no_grad()
    def features(self, obs):
        prior = self.parent.get_action(obs, deterministic=True).clamp(-1, 1)
        return torch.cat((obs["state"], self.moments(obs["rgb"]), prior), dim=1)

    def policy_value(self, x):
        standardized = ((x-self.center) / self.scale).clamp(-8, 8)
        correction = self.actor(standardized)
        return x[:, -7:] + correction, self.critic(standardized).flatten(), correction

    def get_action(self, obs, deterministic=True):
        mean, _, _ = self.policy_value(self.features(obs))
        return mean if deterministic else Normal(mean, self.logstd.exp()).sample()


@torch.no_grad()
def calibrate(model, env, seed):
    """Normalize inputs on this camera policy's own frames. No action labels or object poses."""
    obs, _ = env.reset(seed=seed)
    features = []
    for t in range(100):
        x = model.features(obs)
        if t % 4 == 0:
            features.append(x)
        obs, _, _, _, _ = env.step(x[:, -7:])
    data = torch.cat(features)
    model.center.copy_(data.mean(0))
    model.scale.copy_(data.std(0).clamp_min(.025))


def precision_reward(native, old_overlap, info, terminal):
    overlap = info["overlap"]
    succeeded = info["success"].float()
    def potential(area):
        return area + 1.5 * area.pow(4)
    progress = repair.GAMMA * potential(overlap) - potential(old_overlap)
    return .12 * native + succeeded + 6.0 * progress + (5.0 * succeeded if terminal else 0.0)


@torch.no_grad()
def collect(model, env, obs, overlap, terminal):
    items = []
    for t in range(repair.ROLLOUT):
        x = model.features(obs)
        mean, value, _ = model.policy_value(x)
        dist = Normal(mean, model.logstd.exp())
        action = dist.sample()
        obs, native, _, trunc, info = env.step(action.clamp(-1, 1))
        reward = precision_reward(native, overlap, info, terminal and t == repair.ROLLOUT-1)
        overlap = info["overlap"]
        items.append((x, action, dist.log_prob(action).sum(-1), value, reward))
    assert bool(trunc.all()) == terminal and not (not terminal and bool(trunc.any()))
    x, act, logp, val, rewards = (torch.stack(column) for column in zip(*items))
    vnext = torch.zeros_like(overlap) if terminal else model.policy_value(model.features(obs))[1]
    tail = 0
    advantages = torch.empty_like(val)
    for t in reversed(range(repair.ROLLOUT)):
        delta = rewards[t] + repair.GAMMA * vnext - val[t]
        tail = delta + repair.GAMMA * repair.LAMBDA * tail
        advantages[t] = tail
        vnext = val[t]
    return obs, overlap, tuple(t.flatten(0, 1) for t in (x, act, logp, advantages, advantages+val))


def update(model, actor_optim, value_optim, data):
    x, act, old_logp, adv, returns = data
    count = 0
    kls = []
    for _ in range(5):
        for ids in torch.randperm(len(x), device=x.device).split(1024):
            mean, value, correction = model.policy_value(x[ids])
            dist = Normal(mean, model.logstd.exp())
            logratio = dist.log_prob(act[ids]).sum(-1) - old_logp[ids]
            ratio = logratio.exp()
            kl = (ratio - 1 - logratio).mean().item()
            if kl > .025:
                break
            a = adv[ids]
            a = (a - a.mean()) / (a.std() + 1e-8)
            pg = torch.maximum(-a * ratio, -a * ratio.clamp(.85, 1.15)).mean()
            actor_optim.zero_grad(set_to_none=True)
            (pg + .007 * correction.square().mean()).backward()
            nn.utils.clip_grad_norm_([*model.actor.parameters(), model.logstd], .5)
            actor_optim.step()
            value_optim.zero_grad(set_to_none=True)
            F.smooth_l1_loss(value, returns[ids]).backward()
            nn.utils.clip_grad_norm_(model.critic.parameters(), 1.)
            value_optim.step()
            kls.append(kl)
            count += 1
        else:
            continue
        break
    # Keep enough optimizer steps per rollout without sacrificing the PPO trust region.
    lr = actor_optim.param_groups[0]["lr"]
    if count < len(x) // 1024:
        lr *= .8
    elif count >= 4 * (len(x) // 1024) and kls and sum(kls) / len(kls) < .008:
        lr *= 1.08
    actor_optim.param_groups[0]["lr"] = max(1e-5, min(2e-4, lr))
    return count


def train(short_first):
    folder = repair.ROOT / "precision"
    folder.mkdir(exist_ok=True)
    source = Path(json.loads((repair.BASE_DIR / "selection.json").read_text())["selected"])
    save_report(folder / "config.json", dict(parent=str(source), parent_frozen=True, actor_input="RGB + same 24 numeric values",
                features="10 RGB mask moments, 24 numeric values, 7 outputs of frozen local camera PPO",
                action_source="original camera PPO plus a PPO-learned continuous correction, on every step",
                seed=repair.TRAIN_SEED, envs=repair.ENVS, rollout=100, max_cycles=repair.MAX_CYCLES,
                training_horizon_steps=100 if short_first else repair.STEPS, evaluation_horizon_steps=repair.STEPS,
                train_reward=".12*native + success + 6*(.99*P(next)-P(prev)) + 5*success_at_deadline, P(o)=o+1.5*o^4",
                labels="On-policy rewards only; camera centroid and shape moments are computed from RGB."))
    torch.set_num_threads(1)
    # Third central moments are sensitive to TF32 rounding.
    torch.backends.cuda.matmul.allow_tf32 = False
    repair.seed(repair.TRAIN_SEED)
    resume = folder / "resume.pt"
    record = torch.load(resume, weights_only=True, map_location="cpu") if resume.exists() else None
    start = record["cycle"] if record else 0
    horizon = 100 if short_first else repair.STEPS
    env = repair.make_env(repair.TRAIN_ENV, repair.ENVS, horizon)
    val = repair.make_env(repair.NEIL_15S_ENV_ID, 32)
    history_file = folder / "history.json"
    hist = json.loads(history_file.read_text()) if history_file.is_file() else []
    best = record["best"] if record else -1
    try:
        init, _ = env.reset(seed=repair.TRAIN_SEED)
        model = PrecisionActor(env, init).cuda()
        aopt = torch.optim.Adam([*model.actor.parameters(), model.logstd], lr=1.5e-4, eps=1e-5)
        vopt = torch.optim.Adam(model.critic.parameters(), lr=7e-4, eps=1e-5)
        if record:
            model.load_state_dict(record["model"])
            aopt.load_state_dict(record["actor_opt"])
            vopt.load_state_dict(record["critic_opt"])
            del record
        else:
            model.parent.load_state_dict(torch.load(source, weights_only=True, map_location="cuda:0"))
            with torch.no_grad():
                untouched = model.parent.get_action(init, deterministic=True).clamp(-1, 1)
                assert torch.equal(model.get_action(init), untouched), "Nonzero correction at initialization"
            calibrate(model, env, repair.TRAIN_SEED+911)
        for cycle in range(start, repair.MAX_CYCLES + 1):
            if cycle % repair.VALIDATE_EVERY == 0:
                metrics = repair.validation(val, model)
                row = dict(cycle=cycle, transitions=cycle*repair.ENVS*repair.STEPS, **metrics)
                hist = [item for item in hist if item["cycle"] < cycle] + [row]
                save_report(history_file, hist)
                print("Precision validation", row, flush=True)
                if metrics["finished_15s"] > best:
                    best = metrics["finished_15s"]
                    repair.checkpoint(folder / "best.pt", model.state_dict())
                    save_report(folder / "best.json", row)
                if best > .8 * metrics["episodes"]:
                    (repair.BASE_DIR / "freeze-requested").touch()
            if (repair.BASE_DIR / "freeze-requested").exists() and (folder / "best.pt").exists():
                break
            if cycle == repair.MAX_CYCLES:
                break
            if not repair.headroom():
                return 75
            repair.seed(repair.TRAIN_SEED + 31 * cycle)
            steps = 0
            tick = time.monotonic()
            for block in range(3):
                if block == 0 or horizon == 100:
                    obs, info = env.reset(seed=repair.TRAIN_SEED + 31 * cycle + block)
                    overlap = info["overlap"]
                obs, overlap, batch = collect(model, env, obs, overlap, horizon == 100 or block == 2)
                steps += update(model, aopt, vopt, batch)
            repair.checkpoint(resume, dict(cycle=cycle+1, best=best, model=model.state_dict(),
                                           actor_opt=aopt.state_dict(), critic_opt=vopt.state_dict()))
            print(f"Precision cycle {cycle+1}  optimizer steps {steps}  lr {aopt.param_groups[0]['lr']:.6g}  "
                  f"seconds {time.monotonic()-tick:.1f}", flush=True)
    finally:
        val.close()
        env.close()
    repair.checkpoint(folder / "selected.pt", torch.load(folder / "best.pt", weights_only=True, map_location="cpu"))
    return 0

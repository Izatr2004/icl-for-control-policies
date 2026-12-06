"""PPO on OCBench block-lite-single (task 1) with per-world random goals, using the MuJoCo Warp
batched env (block-lite-single-task1-v0, 1024 worlds by default).

Same env as collect.py's scripted demos: 10 Hz, joint-delta actions in [-1, 1]^7, 200-step limit,
success = block within 4 cm of the target (episode ends on success). The stock task fixes the target
at (0.425, 0); GoalBlockEnv writes a fresh uniformly drawn goal into each world's target mocap
after every reset (goals within 6 cm of the block's start are redrawn).

Policy input: OCBench's 28-D state observation + (goal - centre) * 10 + (goal - block) * 10 = 32-D.
Reward: success bonus + potential shaping, Phi = -(|tip - block| + 2 |block_xy - goal|), scaled.

Usage (Colab GPU): python ppo.py --out runs/ppo_block --total-steps 100_000_000
Smoke test (CPU warp): python ppo.py --out /tmp/x --nworld 8 --num-steps 8 --total-steps 256 --device cpu
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import ocbench

ENV_ID = 'block-lite-single-task1-v0'
CENTER = np.array([0.425, 0.0])
LO, HI = np.array([0.20, -0.55]), np.array([0.62, 0.55])
CUBE = 0.03
T_MAX = 200
OBS_LIMIT = 1e3  # |raw obs| above this (or non-finite) = physics blow-up; treated as a failed episode


def quadrant(xy):
    dx, dy = xy[..., 0] - CENTER[0], xy[..., 1] - CENTER[1]
    return np.where(dx >= 0, np.where(dy >= 0, 1, 4), np.where(dy >= 0, 2, 3))


class GoalBlockEnv:
    """Batched block env with random per-world goals, step limit and auto-reset."""

    def __init__(self, nworld, seed, success_bonus=10.0, shaping=10.0, w_reach=1.0, w_goal=2.0,
                 w_prec=0.0, prec_scale=0.03, w_reach_prec=0.0, reach_prec_scale=0.03):
        self.env = ocbench.make(ENV_ID, nworld=nworld)
        self.n = nworld
        self.rng = np.random.default_rng(seed)
        self.success_bonus, self.shaping = success_bonus, shaping
        self.w_reach, self.w_goal = w_reach, w_goal
        self.w_prec, self.prec_scale, self.w_reach_prec, self.reach_prec_scale = w_prec, prec_scale, w_reach_prec, reach_prec_scale
        self.goal = np.zeros((nworld, 2))
        self.t = np.zeros(nworld, int)
        self._mid = None
        self.blowups = 0  # worlds reset because the physics blew up

    # ----- goals -----
    def _draw_goals(self, block_xy):
        g = self.rng.uniform(LO, HI, size=block_xy.shape)
        bad = np.linalg.norm(g - block_xy, axis=1) < 0.06
        while bad.any():
            g[bad] = self.rng.uniform(LO, HI, size=(bad.sum(), 2))
            bad = np.linalg.norm(g - block_xy, axis=1) < 0.06
        return g

    def _write_goals(self, ids, goals):
        e = self.env
        wp = e._wp
        if self._mid is None:
            self._mid = int(e._cube_target_mocap_ids[0])
        mocap = e.data.mocap_pos.numpy()
        mocap[ids, self._mid] = np.c_[goals, np.full(len(ids), CUBE)]
        wp.copy(e.data.mocap_pos, wp.array(mocap.astype(np.float32), dtype=wp.vec3f, device=e.data.mocap_pos.device))
        self.goal[ids] = goals
        e._post_step()  # recompute success against the new targets

    # ----- observation / potential -----
    def _obs(self, ob, info):
        bxy = info['privileged/block_0_pos'][:, :2]
        extra = np.c_[(self.goal - CENTER) * 10, (self.goal - bxy) * 10]
        o = np.c_[ob, extra].astype(np.float32)
        # last-line guard: a blown-up world must never reach the running normalizer
        return np.clip(np.nan_to_num(o, nan=0.0, posinf=0.0, neginf=0.0), -OBS_LIMIT, OBS_LIMIT)

    def _phi(self, info):
        b = info['privileged/block_0_pos']
        tip = info['proprio/effector_pos']
        d_reach = np.linalg.norm(tip - b, axis=1)
        d_goal = np.linalg.norm(b[:, :2] - self.goal, axis=1)
        phi = -(self.w_reach * d_reach + self.w_goal * d_goal)
        # sharp terms: almost flat far away, steep in the last few cm (the linear terms give the same reward per cm everywhere)
        phi = phi + self.w_prec * np.exp(-d_goal / self.prec_scale) + self.w_reach_prec * np.exp(-d_reach / self.reach_prec_scale)
        return phi

    def reset(self, seeds=None, goals=None):
        seeds = self.rng.integers(0, 2**31, self.n) if seeds is None else seeds
        ob, info = self.env.reset(seeds=np.asarray(seeds, np.uint32))
        try:  # silence mujoco_warp's per-step "solver iterations limit reached" print (OCBench uses 6 iterations)
            self.env.model.opt.warn_overflow = 0
        except Exception:
            pass
        ids = np.arange(self.n)
        g = self._draw_goals(info['privileged/block_0_pos'][:, :2]) if goals is None else goals
        self._write_goals(ids, g)
        info = self.env.get_info()
        self.t[:] = 0
        self._last_phi = self._phi(info)
        return self._obs(ob, info), info

    def step(self, action):
        ob, _, term, _, info = self.env.step(np.clip(action, -1, 1))
        self.t += 1
        bad = (np.asarray(info['numerical_failure'], bool) | ~np.isfinite(ob).all(1) | (np.abs(ob) > OBS_LIMIT).any(1))
        self.blowups += int(bad.sum())
        success = info['success'].astype(bool) & ~bad
        phi = self._phi(info)
        reward = self.shaping * (phi - self._last_phi) + self.success_bonus * success
        reward = np.where(bad | ~np.isfinite(reward), 0.0, reward)
        term = term.astype(bool) | bad
        trunc = (self.t >= T_MAX) & ~term
        done = term | trunc
        final_obs = self._obs(ob, info)
        q = quadrant(self.goal)
        ep = dict(done=done, success=success & done, quadrant=q, length=self.t.copy())
        if done.any():
            ids = np.flatnonzero(done)
            ob2, info2 = self.env.reset_worlds(ids, seeds=self.rng.integers(0, 2**31, len(ids)).astype(np.uint32))
            self._write_goals(ids, self._draw_goals(info2['privileged/block_0_pos'][ids, :2]))
            info2 = self.env.get_info()
            ob = self.env.compute_state_observation(info2)
            info = info2
            self.t[ids] = 0
            phi = self._phi(info)
        self._last_phi = phi
        return self._obs(ob, info), reward.astype(np.float32), term, trunc, final_obs, ep


class RunningNorm(nn.Module):
    def __init__(self, dim, clip=10.0):
        super().__init__()
        self.register_buffer('mean', torch.zeros(dim))
        self.register_buffer('var', torch.ones(dim))
        self.register_buffer('count', torch.tensor(1e-4))
        self.clip = clip

    @torch.no_grad()
    def update(self, x):
        bm, bv, bc = x.mean(0), x.var(0, unbiased=False), x.shape[0]
        d = bm - self.mean
        tot = self.count + bc
        self.mean += d * bc / tot
        self.var = (self.var * self.count + bv * bc + d**2 * self.count * bc / tot) / tot
        self.count = tot

    def forward(self, x):
        return ((x - self.mean) / torch.sqrt(self.var + 1e-8)).clamp(-self.clip, self.clip)


def mlp(i, o, h, n, out_std):
    layers, d = [], i
    for _ in range(n):
        lin = nn.Linear(d, h)
        nn.init.orthogonal_(lin.weight, np.sqrt(2)); nn.init.zeros_(lin.bias)
        layers += [lin, nn.Tanh()]; d = h
    lin = nn.Linear(d, o)
    nn.init.orthogonal_(lin.weight, out_std); nn.init.zeros_(lin.bias)
    return nn.Sequential(*layers, lin)


class Agent(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden=256, layers=3, init_log_std=-0.5):
        super().__init__()
        self.norm = RunningNorm(obs_dim)
        self.critic = mlp(obs_dim, 1, hidden, layers, 1.0)
        self.actor = mlp(obs_dim, act_dim, hidden, layers, 0.01)
        self.log_std = nn.Parameter(torch.full((act_dim,), float(init_log_std)))

    def value(self, x):
        return self.critic(self.norm(x)).squeeze(-1)

    def dist(self, x):
        mu = self.actor(self.norm(x))
        return torch.distributions.Normal(mu, self.log_std.exp().expand_as(mu))

    def act(self, x, deterministic=False):
        d = self.dist(x)
        return d.mean if deterministic else d.sample()


@torch.no_grad()
def evaluate(env, agent, device, seed, episodes_per_world=1):
    """Deterministic policy on fixed seeds/goals; returns overall and per-quadrant success."""
    rng = np.random.default_rng(seed)
    succ, quads, lens, dists = [], [], [], []
    for _ in range(episodes_per_world):
        seeds = rng.integers(0, 2**31, env.n)
        env.rng = np.random.default_rng(rng.integers(2**31))
        obs, _ = env.reset(seeds=seeds)
        q = quadrant(env.goal)
        done = np.zeros(env.n, bool); ok = np.zeros(env.n, bool); ln = np.full(env.n, T_MAX); dist = np.full(env.n, np.nan)
        for t in range(T_MAX):
            a = agent.act(torch.as_tensor(obs, device=device), deterministic=True).cpu().numpy()
            obs, _, term, trunc, final_obs, ep = env.step(a)
            new = ep['done'] & ~done
            ok |= new & ep['success']
            dist[new] = np.linalg.norm(final_obs[new, 30:32], axis=1) / 10  # (goal - cube) * 10 at episode end
            ln[new] = t + 1
            done |= ep['done']
            if done.all():
                break
        succ.append(ok); quads.append(q); lens.append(ln); dists.append(dist)
    succ, quads, lens, dists = map(np.concatenate, (succ, quads, lens, dists))
    return dict(success=float(succ.mean()), mean_len=float(lens.mean()), n=int(len(succ)),
                within_8cm=float(np.mean(dists <= 0.08)), within_15cm=float(np.mean(dists <= 0.15)),
                median_final_cm=float(np.nanmedian(dists) * 100),
                per_quadrant={int(k): float(succ[quads == k].mean()) for k in range(1, 5)})


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', required=True)
    p.add_argument('--nworld', type=int, default=1024)
    p.add_argument('--num-steps', type=int, default=32, help='rollout length per world per update')
    p.add_argument('--total-steps', type=int, default=100_000_000)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--gamma', type=float, default=0.99)
    p.add_argument('--gae-lambda', type=float, default=0.95)
    p.add_argument('--epochs', type=int, default=5)
    p.add_argument('--minibatches', type=int, default=8)
    p.add_argument('--clip', type=float, default=0.2)
    p.add_argument('--ent-coef', type=float, default=0.0)
    p.add_argument('--vf-coef', type=float, default=0.5)
    p.add_argument('--max-grad-norm', type=float, default=0.5)
    p.add_argument('--hidden', type=int, default=256)
    p.add_argument('--layers', type=int, default=3)
    p.add_argument('--success-bonus', type=float, default=10.0)
    p.add_argument('--shaping', type=float, default=10.0)
    p.add_argument('--w-reach', type=float, default=1.0, help='potential weight on |gripper - cube|')
    p.add_argument('--w-goal', type=float, default=2.0, help='potential weight on |cube_xy - goal|')
    p.add_argument('--init-log-std', type=float, default=-0.5, help='initial policy log std (-0.5 = std 0.61)')
    p.add_argument('--eval-every', type=int, default=50, help='updates between evaluations')
    p.add_argument('--save-every', type=int, default=200)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--resume', default=None)
    p.add_argument('--gate-steps', type=int, default=25_000_000,
                   help='at the first evaluation at or past this many steps, stop if eval success < --gate-success (0 = off)')
    p.add_argument('--gate-success', type=float, default=0.02)
    p.add_argument('--w-prec', type=float, default=0.0, help='potential weight on exp(-|cube - goal| / prec-scale)')
    p.add_argument('--prec-scale', type=float, default=0.03)
    p.add_argument('--w-reach-prec', type=float, default=0.0, help='potential weight on exp(-|gripper - cube| / reach-prec-scale)')
    p.add_argument('--reach-prec-scale', type=float, default=0.03)
    p.add_argument('--lr-schedule', choices=('linear', 'const'), default='linear')
    p.add_argument('--init-from', default=None, help='bc.py checkpoint (--history 0): start the actor and normalizer from BC')
    p.add_argument('--freeze-norm', action='store_true', help='keep the observation normalizer fixed (use with --init-from)')
    p.add_argument('--critic-warmup', type=int, default=0, help='updates that train only the critic (use with --init-from)')
    a = p.parse_args()

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / 'config.json').write_text(json.dumps(vars(a), indent=2))
    torch.manual_seed(a.seed)
    dev = torch.device(a.device)
    env = GoalBlockEnv(a.nworld, a.seed, a.success_bonus, a.shaping, a.w_reach, a.w_goal,
                       a.w_prec, a.prec_scale, a.w_reach_prec, a.reach_prec_scale)
    obs, _ = env.reset()
    obs_dim, act_dim = obs.shape[1], 7
    agent = Agent(obs_dim, act_dim, a.hidden, a.layers, a.init_log_std).to(dev)
    opt = torch.optim.Adam(agent.parameters(), lr=a.lr, eps=1e-5)
    start_update = 0
    if a.init_from and not a.resume:
        bc = torch.load(a.init_from, map_location=dev, weights_only=False)['agent']
        own = agent.state_dict()
        keep = {k: v for k, v in bc.items() if (k.startswith('actor.') or k.startswith('norm.')) and k in own and own[k].shape == v.shape}
        if not any(k.startswith('actor.') for k in keep):
            raise ValueError('BC checkpoint does not match this actor (use bc.py --history 0 with the same --hidden/--layers)')
        agent.load_state_dict(keep, strict=False)
        print(f'initialized {len(keep)} actor/normalizer tensors from {a.init_from}', flush=True)
    if a.resume:
        ck = torch.load(a.resume, map_location=dev, weights_only=False)
        agent.load_state_dict(ck['agent']); opt.load_state_dict(ck['opt']); start_update = ck['update']

    N, T = a.nworld, a.num_steps
    batch = N * T
    updates = a.total_steps // batch
    mb = batch // a.minibatches
    buf_o = torch.zeros((T, N, obs_dim), device=dev)
    buf_a = torch.zeros((T, N, act_dim), device=dev)
    buf_lp = torch.zeros((T, N), device=dev)
    buf_r = torch.zeros((T, N), device=dev)
    buf_d = torch.zeros((T, N), device=dev)
    buf_v = torch.zeros((T, N), device=dev)
    hist_path = out / 'history.jsonl'
    recent_s, recent_l = [], []
    t0 = time.time()
    o = torch.as_tensor(obs, device=dev)
    for upd in range(start_update, updates):
        t_upd = time.time()
        frac = 1.0 - upd / updates
        opt.param_groups[0]['lr'] = a.lr * (frac if a.lr_schedule == 'linear' else 1.0)
        for t in range(T):
            with torch.no_grad():
                if not a.freeze_norm:
                    agent.norm.update(o)
                d = agent.dist(o)
                act = d.sample()
                buf_lp[t] = d.log_prob(act).sum(-1)
                buf_v[t] = agent.value(o)
            buf_o[t], buf_a[t] = o, act
            nobs, r, term, trunc, final_obs, ep = env.step(act.cpu().numpy())
            r = torch.as_tensor(r, device=dev)
            if trunc.any():  # bootstrap time-limit truncations
                with torch.no_grad():
                    fo = torch.as_tensor(final_obs[trunc], device=dev)
                    r[torch.as_tensor(trunc, device=dev)] += a.gamma * agent.value(fo)
            buf_r[t] = r
            buf_d[t] = torch.as_tensor(ep['done'], device=dev, dtype=torch.float32)
            if ep['done'].any():
                recent_s.extend(ep['success'][ep['done']].tolist()); recent_l.extend(ep['length'][ep['done']].tolist())
            o = torch.as_tensor(nobs, device=dev)
        with torch.no_grad():
            nv = agent.value(o)
            adv = torch.zeros_like(buf_r); last = 0
            for t in reversed(range(T)):
                nxt = nv if t == T - 1 else buf_v[t + 1]
                nonterm = 1.0 - buf_d[t]
                delta = buf_r[t] + a.gamma * nxt * nonterm - buf_v[t]
                last = delta + a.gamma * a.gae_lambda * nonterm * last
                adv[t] = last
            ret = adv + buf_v
        bo, ba, blp, badv, bret, bv = (x.reshape(batch, *x.shape[2:]) for x in (buf_o, buf_a, buf_lp, adv, ret, buf_v))
        stats, skipped = [], 0
        for _ in range(a.epochs):
            perm = torch.randperm(batch, device=dev)
            for s in range(0, batch, mb):
                i = perm[s:s + mb]
                d = agent.dist(bo[i])
                lp = d.log_prob(ba[i]).sum(-1)
                ratio = (lp - blp[i]).exp()
                ad = (badv[i] - badv[i].mean()) / (badv[i].std() + 1e-8)
                pg = torch.max(-ad * ratio, -ad * ratio.clamp(1 - a.clip, 1 + a.clip)).mean()
                v = agent.value(bo[i])
                v_clip = bv[i] + (v - bv[i]).clamp(-a.clip, a.clip)
                vl = 0.5 * torch.max((v - bret[i]) ** 2, (v_clip - bret[i]) ** 2).mean()
                ent = d.entropy().sum(-1).mean()
                warm = upd < a.critic_warmup  # critic-only updates first, so a BC-initialized actor isn't pushed by a random critic
                loss = (0.0 if warm else pg - a.ent_coef * ent) + a.vf_coef * vl
                if not torch.isfinite(loss):
                    skipped += 1
                    continue
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), a.max_grad_norm); opt.step()
                with torch.no_grad():
                    stats.append([pg.item(), vl.item(), ent.item(), ((ratio - 1).abs() > a.clip).float().mean().item()])
        steps = (upd + 1) * batch
        st = np.mean(stats, 0) if stats else np.full(4, np.nan)
        row = dict(update=upd + 1, steps=steps, sps=int(batch / (time.time() - t_upd)), wall_min=round((time.time() - t0) / 60, 1),
                   train_success=float(np.mean(recent_s)) if recent_s else None,
                   train_len=float(np.mean(recent_l)) if recent_l else None, episodes=len(recent_s),
                   pg_loss=st[0], v_loss=st[1], entropy=st[2], clipfrac=st[3], std=agent.log_std.exp().mean().item(),
                   reward=buf_r.mean().item(), blowups=env.blowups, skipped_minibatches=skipped)
        env.blowups = 0
        recent_s, recent_l = [], []
        if (upd + 1) % a.eval_every == 0 or upd + 1 == updates:
            row['eval'] = evaluate(env, agent, dev, seed=12345)
            obs, _ = env.reset(); o = torch.as_tensor(obs, device=dev)
        with hist_path.open('a') as f:
            f.write(json.dumps(row) + '\n')
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
        stop = ('eval' in row and a.gate_steps > 0 and steps >= a.gate_steps
                and steps - batch * a.eval_every < a.gate_steps and row['eval']['success'] < a.gate_success)
        if (upd + 1) % a.save_every == 0 or upd + 1 == updates or stop:
            ck = dict(agent=agent.state_dict(), opt=opt.state_dict(), update=upd + 1, obs_dim=obs_dim, act_dim=act_dim,
                      hidden=a.hidden, layers=a.layers, env=ENV_ID)
            torch.save(ck, out / 'last.pt')
            if 'eval' in row:
                torch.save(ck, out / f'ckpt_{upd + 1:06d}.pt')
        if stop:
            msg = (f'EARLY STOP: eval success {row["eval"]["success"]:.3f} < {a.gate_success} at {steps:,} steps '
                   f'(gate {a.gate_steps:,}). Not learning; change reward/hyperparameters instead of training longer.')
            (out / 'early_stop.txt').write_text(msg + '\n')
            print(msg, flush=True)
            return

    (out / 'done.txt').write_text(f'finished {updates * batch:,} steps\n')


if __name__ == '__main__':
    main()

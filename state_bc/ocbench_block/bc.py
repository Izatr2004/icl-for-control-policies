"""Behaviour cloning on the OCBench block-lite-single scripted demos (collect.py), evaluated in the
CPU simulator with random goals.

Input: the same 32-D vector PPO uses (OCBench 28-D state + (goal - centre) * 10 + (goal - cube) * 10),
optionally followed by the previous --history executed actions. Output: the expert's 7 normalized
joint/gripper deltas. Loss: MSE. Steps inside the expert's deliberate-mistake segments are dropped by
default (their target is not in the input).

With --history 0 the network is exactly ppo.Agent's actor (+ its observation normalizer), and the
checkpoint can be loaded by ppo.py to start RL from BC.

--action joint (default): predict the native 7-D joint/gripper deltas.
--action ee: predict the expert's gripper-space command [dx, dy, dz, dyaw, dgripper] (normalized; recorded by
collect.py as `ee_act`) and execute it with the same IK call the expert uses (ee_actions.ee_to_joint), so
joint-space errors don't accumulate. Needs data collected with the current collect.py (--data .../raw_ee).

--chunk K --execute E: predict the next K actions at once (loss masked past the episode end and on
mistake steps) and execute the first E open-loop before predicting again (ACT-style chunking), so the
policy commits to a whole descend -> close -> lift sequence instead of deciding every step.

--arch resmlp: the OCBench paper's BC network (impls/agents/bc.py): residual MLP with layer norm. Their
block-lite-single-task1 BC uses 8 x 1024, lr 1e-4 (constant), batch 1024, chunk 3, 2M steps, successful
episodes only; that recipe is `--arch resmlp --hidden 1024 --layers 8 --lr 1e-4 --lr-schedule const --chunk 3
--execute 3 --success-only`. Long runs: --device cuda, --save-every / automatic resume from last.pt,
--eval-every for periodic simulator evaluation (best.pt keeps the best success rate).

Usage:
  python bc.py --out runs/bc_mlp --history 0
  python bc.py --out runs/bc_hist8 --history 8
  python bc.py --out runs/bc_ee --action ee --data ../../data/ocbench-block/raw_ee
"""
import argparse
import json
import time
import multiprocessing as mp
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from ppo import CENTER, CUBE, HI, LO, T_MAX, Agent

DATA = Path(__file__).resolve().parents[2] / 'data' / 'ocbench-block' / 'raw'
ACT_DIM = {'joint': 7, 'ee': 5}
ENV_ID = 'block-cpu-lite-single-task1-v0'


def policy_input(ob, goal, block_xy, prev_actions):
    x = np.r_[ob, (goal - CENTER) * 10, (goal - block_xy) * 10]
    return np.r_[x, prev_actions.ravel()].astype(np.float32)


def load(files, history, drop_mistakes, action='joint', chunk=1, success_only=False):
    xs, ys, ms = [], [], []
    n_ep = n_drop = 0
    for f in files:
        with np.load(f, allow_pickle=True) as z:  # npz decompresses on every access: read each array once
            d = {k: z[k] for k in ('obs', 'act', 'block', 'mistake', 'goal', 'ep_len', 'ep_start', 'ep_obs_start', 'success')}
            if action == 'ee':
                d['act'] = z['ee_act']
        for e in range(len(d['ep_len'])):
            if success_only and not d['success'][e]:
                continue
            L, s, so = int(d['ep_len'][e]), int(d['ep_start'][e]), int(d['ep_obs_start'][e])
            obs, act = d['obs'][so:so + L], d['act'][s:s + L]
            blk, mis, goal = d['block'][so:so + L, :2], d['mistake'][s:s + L], d['goal'][e]
            prev = np.zeros((L, history, act.shape[1]), np.float32)
            for k in range(1, history + 1):  # prev[t, k-1] = action at t-k
                prev[k:, k - 1] = act[:-k]
            x = np.c_[obs, np.tile((goal - CENTER) * 10, (L, 1)), (goal - blk) * 10, prev.reshape(L, -1)].astype(np.float32)
            keep = ~mis if drop_mistakes else np.ones(L, bool)
            D = act.shape[1]
            yc = np.zeros((L, chunk, D), np.float32); mc = np.zeros((L, chunk), np.float32)
            for k in range(chunk):  # yc[t, k] = action at t+k (masked past the end / on mistake steps)
                yc[:L - k, k] = act[k:]
                mc[:L - k, k] = keep[k:]
            xs.append(x[keep]); ys.append(yc[keep].reshape(-1, chunk * D)); ms.append(mc[keep])
            n_ep += 1; n_drop += int((~keep).sum())
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(ms), n_ep, n_drop


class MLP(nn.Module):
    """Generic actor for --history > 0 (same body as ppo.Agent's actor)."""

    def __init__(self, in_dim, hidden, layers, out_dim=7, dropout=0.0):
        super().__init__()
        from ppo import RunningNorm, mlp
        self.norm = RunningNorm(in_dim)
        self.actor = mlp(in_dim, out_dim, hidden, layers, 0.01)
        if dropout > 0:  # dropout after every hidden activation
            mods = []
            for mod in self.actor:
                mods.append(mod)
                if isinstance(mod, nn.Tanh):
                    mods.append(nn.Dropout(dropout))
            self.actor = nn.Sequential(*mods)

    def forward(self, x):
        return self.actor(self.norm(x))


class ResMLP(nn.Module):
    """OCBench-style residual MLP: input projection, `layers` blocks h += GELU(Linear(LayerNorm(h))), LayerNorm, head."""

    def __init__(self, in_dim, hidden, layers, out_dim, dropout=0.0):
        super().__init__()
        from ppo import RunningNorm
        self.norm = RunningNorm(in_dim)
        self.inp = nn.Linear(in_dim, hidden)
        self.blocks = nn.ModuleList(nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden), nn.GELU(),
                                                  nn.Dropout(dropout)) for _ in range(layers))
        self.out = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, out_dim))
        nn.init.zeros_(self.out[1].weight); nn.init.zeros_(self.out[1].bias)
        self.actor = nn.ModuleList([self.inp, self.blocks, self.out])  # trainable part (norm is fitted, not trained)

    def forward(self, x):
        h = self.inp(self.norm(x))
        for b in self.blocks:
            h = h + b(h)
        return self.out(h)


def build(in_dim, history, hidden, layers, action='joint', chunk=1, dropout=0.0, arch='mlp'):
    if arch == 'resmlp':
        m = ResMLP(in_dim, hidden, layers, ACT_DIM[action] * chunk, dropout)
        return m, m.forward
    if history == 0 and action == 'joint' and chunk == 1 and dropout == 0:
        agent = Agent(in_dim, 7, hidden, layers)
        return agent, (lambda x: agent.actor(agent.norm(x)))
    m = MLP(in_dim, hidden, layers, ACT_DIM[action] * chunk, dropout)
    return m, m.forward


# ----------------------------- simulator evaluation -----------------------------
_W = {}


def _init(ck_path, execute=None, ensemble=None):
    import gymnasium as gym
    import ocbench  # noqa: F401
    torch.set_num_threads(1)
    ck = torch.load(ck_path, map_location='cpu', weights_only=False)
    action = ck.get('action', 'joint')
    chunk = ck.get('chunk', 1)
    execute = execute or ck.get('execute', 1)
    model, fwd = build(ck['in_dim'], ck['history'], ck['hidden'], ck['layers'], action, chunk, ck.get('dropout', 0.0), ck.get('arch', 'mlp'))
    model.load_state_dict(ck['model']); model.eval()
    _W.update(env=gym.make(ENV_ID), fwd=fwd, history=ck['history'], action=action, chunk=chunk, execute=execute,
              ensemble=ensemble)


def episode_setup(env, idx, seed):
    rng = np.random.default_rng([seed, idx])
    q = idx % 4 + 1
    sx, sy = [(1, 1), (-1, 1), (-1, -1), (1, -1)][q - 1]
    lo = np.where([sx > 0, sy > 0], CENTER, LO); hi = np.where([sx > 0, sy > 0], HI, CENTER)
    for _ in range(100):
        goal = rng.uniform(lo, hi)
        ob, info = env.reset(seed=int(rng.integers(2**31)),
                             options={'task_info': dict(task_name='move', goal_xyzs=np.array([[*goal, CUBE]]))})
        if np.linalg.norm(info['privileged/block_0_pos'][:2] - goal) >= 0.06:
            return q, goal, ob, info


def _rollout(args):
    idx, seed = args
    env, fwd, H, action = _W['env'], _W['fwd'], _W['history'], _W['action']
    from ee_actions import ee_to_joint
    q, goal, ob, info = episode_setup(env, idx, seed)
    d0 = np.linalg.norm(info['privileged/block_0_pos'][:2] - goal)
    prev = np.zeros((H, ACT_DIM[action]), np.float32)
    maxz, succ = 0.0, False
    D, queue, K, m = ACT_DIM[action], [], _W['chunk'], _W['ensemble']
    past = []  # temporal ensembling: (time predicted, chunk)
    for t in range(T_MAX):
        if m is not None:  # ACT temporal ensembling: predict every step, average all chunks covering t
            x = policy_input(ob, goal, info['privileged/block_0_pos'][:2], prev)
            with torch.no_grad():
                past.append((t, np.clip(fwd(torch.as_tensor(x)[None])[0].numpy(), -1, 1).reshape(K, D)))
            past = [(t0, c) for t0, c in past if t - t0 < K]
            preds = np.stack([c[t - t0] for t0, c in past])  # oldest first
            w = np.exp(-m * np.arange(len(preds)))  # ACT: oldest prediction weighted most
            a = (w[:, None] * preds).sum(0) / w.sum()
        else:
            if not queue:  # predict a chunk, execute its first `execute` actions open-loop
                x = policy_input(ob, goal, info['privileged/block_0_pos'][:2], prev)
                with torch.no_grad():
                    c = np.clip(fwd(torch.as_tensor(x)[None])[0].numpy(), -1, 1).reshape(K, D)
                queue = list(c[:_W['execute']])
            a = queue.pop(0)
        if H:
            prev = np.r_[a[None], prev[:-1]]
        ob, _, term, trunc, info = env.step(ee_to_joint(env, a) if action == 'ee' else a)
        maxz = max(maxz, info['privileged/block_0_pos'][2])
        succ |= bool(info['success'])
        if term or trunc:
            break
    df = np.linalg.norm(info['privileged/block_0_pos'][:2] - goal)
    return dict(idx=idx, q=q, success=succ, length=t + 1, lifted=bool(maxz > CUBE + 0.02), d0=float(d0), dfinal=float(df))


def _expert_init():
    import gymnasium as gym
    import ocbench  # noqa: F401
    from ocbench.oracles import BlockController
    env = gym.make(ENV_ID)
    _W.update(env=env, ctrl=BlockController(env))


def _expert_rollout(args):
    idx, seed = args
    env, ctrl = _W['env'], _W['ctrl']
    np.random.seed(seed * 100_000 + idx)
    q, goal, ob, info = episode_setup(env, idx, seed)
    ctrl.reset(ob, info); succ = False
    for t in range(T_MAX):
        ob, _, term, trunc, info = env.step(ctrl.select_action(ob, info))
        succ |= bool(info['success'])
        if term or trunc:
            break
    return dict(idx=idx, q=q, success=succ, length=t + 1)


def summarize(rows):
    s = np.array([r['success'] for r in rows]); q = np.array([r['q'] for r in rows])
    out = dict(n=len(rows), success=float(s.mean()), per_quadrant={int(k): float(s[q == k].mean()) for k in (1, 2, 3, 4)},
               mean_length=float(np.mean([r['length'] for r in rows])))
    if 'dfinal' in rows[0]:
        d0 = np.array([r['d0'] for r in rows]); df = np.array([r['dfinal'] for r in rows])
        out.update(lifted=float(np.mean([r['lifted'] for r in rows])), median_start_cm=float(np.median(d0) * 100),
                   median_final_cm=float(np.median(df) * 100), closer_than_start=float((df < d0).mean()))
    return out


def evaluate(ck_path, episodes, seed, workers, execute=None, ensemble=None):
    with mp.get_context('spawn').Pool(workers, initializer=_init, initargs=(str(ck_path), execute, ensemble)) as pool:
        rows = pool.map(_rollout, [(i, seed) for i in range(episodes)])
    return summarize(rows), rows


def eval_only(argv):
    """python bc.py eval CKPT [--execute E] [--ensemble M] [--episodes N] [--seed S] [--workers W] [--save PATH]"""
    p = argparse.ArgumentParser(prog='bc.py eval')
    p.add_argument('ckpt')
    p.add_argument('--execute', type=int, default=None, help='override the trained execute length')
    p.add_argument('--ensemble', type=float, default=None, help='ACT temporal ensembling with weight exp(-m * i)')
    p.add_argument('--episodes', type=int, default=200)
    p.add_argument('--seed', type=int, default=2026)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--save', default=None)
    a = p.parse_args(argv)
    t0 = time.time()
    res, rows = evaluate(a.ckpt, a.episodes, a.seed, a.workers, a.execute, a.ensemble)
    res.update(execute=a.execute, ensemble=a.ensemble, ckpt=a.ckpt, seconds=round(time.time() - t0))
    print(json.dumps(res), flush=True)
    if a.save:
        Path(a.save).write_text(json.dumps(dict(res, rows=rows), indent=1))


def main():
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == 'eval':
        return eval_only(sys.argv[2:])
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', required=True)
    p.add_argument('--history', type=int, default=0, help='previous executed actions in the input')
    p.add_argument('--action', choices=('joint', 'ee'), default='joint')
    p.add_argument('--data', default=str(DATA), help='folder with train_s*.npz and val.npz')
    p.add_argument('--keep-mistakes', action='store_true', help='train on mistake segments too')
    p.add_argument('--chunk', type=int, default=1, help='actions predicted per query')
    p.add_argument('--dropout', type=float, default=0.0)
    p.add_argument('--weight-decay', type=float, default=0.0, help='AdamW weight decay')
    p.add_argument('--execute', type=int, default=1, help='actions of each chunk executed before re-predicting')
    p.add_argument('--arch', choices=('mlp', 'resmlp'), default='mlp')
    p.add_argument('--success-only', action='store_true', help='train only on episodes the expert completed')
    p.add_argument('--lr-schedule', choices=('cosine', 'const'), default='cosine')
    p.add_argument('--device', default='auto', help="'auto' = cuda if available")
    p.add_argument('--log-every', type=int, default=2500)
    p.add_argument('--save-every', type=int, default=0, help='write last.pt (with optimizer state) every N iters; resumes from it')
    p.add_argument('--eval-every', type=int, default=0, help='simulator evaluation every N iters (0 = only at the end)')
    p.add_argument('--mid-eval-episodes', type=int, default=200)
    p.add_argument('--hidden', type=int, default=256)
    p.add_argument('--layers', type=int, default=3)
    p.add_argument('--iters', type=int, default=50_000)
    p.add_argument('--batch', type=int, default=1024)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--eval-episodes', type=int, default=200)
    p.add_argument('--eval-seed', type=int, default=2026)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--expert-reference', action='store_true', help='also run the scripted expert on the eval starts')
    p.add_argument('--seed', type=int, default=0)
    a = p.parse_args()

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / 'config.json').write_text(json.dumps(vars(a), indent=2))
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = torch.device('cuda' if a.device == 'auto' and torch.cuda.is_available() else ('cpu' if a.device == 'auto' else a.device))
    t0 = time.time()
    data = Path(a.data)
    assert 1 <= a.execute <= a.chunk
    X, Y, M, n_ep, n_drop = load(sorted(data.glob('train_s*.npz')), a.history, not a.keep_mistakes, a.action, a.chunk,
                                 a.success_only)
    Xv, Yv, Mv, _, _ = load([data / 'val.npz'], a.history, not a.keep_mistakes, a.action, a.chunk, a.success_only)
    D = ACT_DIM[a.action]
    print(f'train {len(X)} steps from {n_ep} episodes ({n_drop} mistake steps dropped); val {len(Xv)} steps; '
          f'input {X.shape[1]}-D; device {dev}; {time.time() - t0:.0f}s', flush=True)

    model, fwd = build(X.shape[1], a.history, a.hidden, a.layers, a.action, a.chunk, a.dropout, a.arch)
    norm = model.norm
    norm.mean.copy_(torch.as_tensor(X.mean(0))); norm.var.copy_(torch.as_tensor(X.var(0))); norm.count.fill_(len(X))
    model.to(dev)
    params = list(model.actor.parameters())
    print(f'{sum(p.numel() for p in params) / 1e6:.2f}M parameters', flush=True)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.weight_decay)
    sched = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.iters) if a.lr_schedule == 'cosine'
             else torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.0))
    Xt, Yt, Mt, Xvt, Yvt, Mvt = (torch.as_tensor(v).to(dev) for v in (X, Y, M, Xv, Yv, Mv))
    meta = dict(in_dim=X.shape[1], history=a.history, hidden=a.hidden, layers=a.layers, env=ENV_ID, action=a.action,
                chunk=a.chunk, execute=a.execute, dropout=a.dropout, arch=a.arch)

    def checkpoint(path, it, extra=None):
        sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        ck = dict(meta, model=sd, iter=it, **(extra or {}))
        if a.history == 0 and a.action == 'joint' and a.chunk == 1 and a.dropout == 0 and a.arch == 'mlp':
            ck.update(agent=sd, obs_dim=X.shape[1], act_dim=7)  # ppo.py-compatible (critic untrained)
        tmp = Path(str(path) + '.tmp'); torch.save(ck, tmp); tmp.replace(path)

    def masked_mse(pred, y, m):  # mean over valid (step, dim) entries
        e = ((pred - y) ** 2).reshape(len(y), a.chunk, D).mean(-1)
        return (e * m).sum() / m.sum().clamp_min(1)
    hist, start, best_sr = [], 1, -1.0
    if (out / 'last.pt').exists() and a.save_every:  # resume
        ck = torch.load(out / 'last.pt', map_location=dev, weights_only=False)
        if 'opt' in ck and ck['iter'] < a.iters:
            model.load_state_dict(ck['model']); opt.load_state_dict(ck['opt']); sched.load_state_dict(ck['sched'])
            start, best_sr = ck['iter'] + 1, ck.get('best_sr', -1.0)
            if (out / 'history.json').exists():
                hist = json.loads((out / 'history.json').read_text())
            print(f'resumed from iter {ck["iter"]}', flush=True)
    for it in range(start, a.iters + 1):
        i = torch.randint(0, len(Xt), (a.batch,), device=dev)
        model.train()
        loss = masked_mse(fwd(Xt[i]), Yt[i], Mt[i])
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        if it % a.log_every == 0 or it == a.iters:
            model.eval()
            with torch.no_grad():
                pv = torch.cat([fwd(Xvt[j:j + 65536]) for j in range(0, len(Xvt), 65536)])
                vl = masked_mse(pv, Yvt, Mvt).item()
                p0, y0 = pv[:, :D], Yvt[:, :D]  # R^2 of the first (immediately executed) action
                per_dim = (((p0 - y0) ** 2).mean(0) / y0.var(0).clamp_min(1e-8)).cpu()
            row = dict(iter=it, train_mse=loss.item(), val_mse=vl, val_r2=(1 - per_dim).tolist(), sec=round(time.time() - t0))
            if a.eval_every and it % a.eval_every == 0 and it < a.iters:
                checkpoint(out / 'eval_tmp.pt', it)
                res, _ = evaluate(out / 'eval_tmp.pt', a.mid_eval_episodes, a.eval_seed + 1, a.workers)
                row['sim'] = res
                if res['success'] > best_sr:
                    best_sr = res['success']; (out / 'eval_tmp.pt').replace(out / 'best.pt')
            hist.append(row)
            print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items()
                              if k not in ('val_r2', 'sim')}),
                  '| val R2 per dim', np.round(1 - per_dim.numpy(), 3).tolist(),
                  *(['| sim success', row['sim']['success'], 'median final cm', round(row['sim']['median_final_cm'], 1)]
                    if 'sim' in row else []), flush=True)
            (out / 'history.json').write_text(json.dumps(hist, indent=1))
        if a.save_every and it % a.save_every == 0 and it < a.iters:
            checkpoint(out / 'last.pt', it, dict(opt=opt.state_dict(), sched=sched.state_dict(), best_sr=best_sr))
    (out / 'history.json').write_text(json.dumps(hist, indent=1))
    model.eval()
    checkpoint(out / 'last.pt', a.iters)

    res, rows = evaluate(out / 'last.pt', a.eval_episodes, a.eval_seed, a.workers)
    result = dict(bc=res)
    print('BC rollout:', json.dumps(res), flush=True)
    if (out / 'best.pt').exists():  # best checkpoint by periodic simulator eval, re-evaluated on the final starts
        rb, _ = evaluate(out / 'best.pt', a.eval_episodes, a.eval_seed, a.workers)
        rb['iter'] = int(torch.load(out / 'best.pt', map_location='cpu', weights_only=False)['iter'])
        result['bc_best'] = rb
        print('BC rollout (best.pt):', json.dumps(rb), flush=True)
    if a.expert_reference:
        with mp.get_context('spawn').Pool(a.workers, initializer=_expert_init) as pool:
            ex = summarize(pool.map(_expert_rollout, [(i, a.eval_seed) for i in range(a.eval_episodes)]))
        result['expert'] = ex
        print('expert on same starts:', json.dumps(ex), flush=True)
    (out / 'evaluation.json').write_text(json.dumps(dict(result, rows=rows), indent=1))
    print(f'done in {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()

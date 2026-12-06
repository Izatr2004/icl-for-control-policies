"""In-context imitation (ICL) transformer for OCBench block-lite-single (task 1) with random goals.

A GPT-2-style transformer sees k scripted demonstrations of moving the cube to one hidden goal, then controls the
robot from a new start. It never sees the goal: its states are the plain 28-D OCBench observation, which contains
no goal (checked: two resets with the same seed and different goals give identical observations). The goal can only
be inferred from where the cube ends up in the demonstrations.

Data: collect.py episodes with gripper-space actions (`ee_act`), grouped by goal (4 demos per goal, different
starts). Train: train_s*.npz (16K episodes, 4,000 goals). Validation: valfresh_s*.npz (seed 2, 100 goals; the old
val.npz duplicates training episodes). Test: test_s*.npz (seed 3, 200 goals), used only for the final evaluation.

Prompt: [s_1, a_1, ..., s_N, a_N, s_q] -> the next `chunk` actions from s_q. Each support demo contributes P
(state, action) pairs at evenly spaced steps from its first state to its final state (after the last action, cube
at the goal; its action token is zero), so N = k * P. Auxiliary goal head (training signal only, never an input):
predicts the goal from the query token for k >= 1 (weight --goal-aux); validation reports the goal error in cm.
Both follow Izat's MuJoCo Push-T ICL work (izat/mujoco-push-t, experiments/mujoco_push_t/direct15), whose student
estimates the goal from the demos' end states. Support demos are
successful episodes of the query's goal; the query state comes from a different successful episode of that goal.
Loss: MSE on the chunk, masked past the episode end and on the expert's deliberate-mistake steps.

Closed-loop evaluation (CPU MuJoCo, block-cpu-lite-single-task1-v0): for each test goal, new starts drawn with a
fixed seed. The support prefix is encoded once per episode (KV cache); a chunk is predicted every `execute` steps
and run through the expert's IK (ee_actions.ee_to_joint). Conditions: k = 0..4 correct-goal demos, wrong-goal demos
(success still measured against the true goal), the goal-conditioned BC teacher (upper reference, it sees the goal)
and the scripted expert, all on the same starts.

Usage:
  python icl.py train --out runs/icl_v1 [--iters 200000 --batch 256 --chunk 3 --device cuda]
  python icl.py eval --ckpt runs/icl_v1/best.pt --out runs/icl_v1/closed_loop.json [--bc-ckpt BC.pt --expert]
"""
import argparse
import json
import math
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from ppo import CENTER, CUBE, T_MAX

DATA = Path(__file__).resolve().parents[2] / 'data' / 'ocbench-block' / 'raw_ee'
ENV_ID = 'block-cpu-lite-single-task1-v0'
D_S, D_A = 28, 5
EVAL_SEED_BASE = 9_000_000


def quadrant(xy):
    dx, dy = np.asarray(xy) - CENTER
    return 1 if dx >= 0 and dy >= 0 else 2 if dx < 0 and dy >= 0 else 3 if dx < 0 else 4


# ----------------------------------------------------------------------------- data
class Demos:
    """Episodes grouped by goal, padded to T_MAX steps.

    obs [G, E, T+1, 28] (state before each action, then the final state), act [G, E, T+1, 5] (zero after the end) (normalized gripper-space command),
    valid [G, E, T] (step exists and is not inside a deliberate mistake), length [G, E], ok [G, E] (successful),
    goal [G, 2], quad [G].
    """

    def __init__(self, obs, act, valid, length, ok, goal, quad):
        self.obs, self.act, self.valid, self.length, self.ok, self.goal, self.quad = obs, act, valid, length, ok, goal, quad
        self.G, self.E, self.T = obs.shape[:3]

    @classmethod
    def load(cls, files):
        groups = {}
        for f in files:
            with np.load(f, allow_pickle=True) as z:
                d = {k: z[k] for k in ('obs', 'ee_act', 'mistake', 'ep_len', 'ep_start', 'ep_obs_start', 'goal', 'goal_id',
                                       'success')}
                seed = int(z['meta'].item()['seed'])
            for e in range(len(d['ep_len'])):
                L, s, so = int(d['ep_len'][e]), int(d['ep_start'][e]), int(d['ep_obs_start'][e])
                groups.setdefault((seed, int(d['goal_id'][e])), []).append(dict(
                    obs=d['obs'][so:so + L + 1], act=d['ee_act'][s:s + L], mistake=d['mistake'][s:s + L], L=L,
                    ok=bool(d['success'][e]), goal=d['goal'][e]))
        keys = sorted(groups)
        G, E = len(keys), max(len(v) for v in groups.values())
        obs = np.zeros((G, E, T_MAX + 1, D_S), np.float32); act = np.zeros((G, E, T_MAX + 1, D_A), np.float32)
        valid = np.zeros((G, E, T_MAX + 1), bool); length = np.ones((G, E), np.int64); ok = np.zeros((G, E), bool)
        goal = np.zeros((G, 2), np.float32)
        for g, key in enumerate(keys):
            for e, ep in enumerate(groups[key]):
                L = ep['L']
                obs[g, e, :L + 1], act[g, e, :L] = ep['obs'], ep['act']
                valid[g, e, :L] = ~ep['mistake']; length[g, e] = L; ok[g, e] = ep['ok']
            goal[g] = groups[key][0]['goal']
        quad = np.array([quadrant(x) for x in goal])
        return cls(*(torch.as_tensor(x) for x in (obs, act, valid, length, ok, goal, quad)))

    def to(self, device):
        return Demos(*(x.to(device) for x in (self.obs, self.act, self.valid, self.length, self.ok, self.goal, self.quad)))

    def state_stats(self):
        m = self.valid & self.ok[:, :, None]
        x = self.obs[m]
        return x.mean(0), x.std(0).clamp_min(1e-3)

    def support_steps(self, length, P):
        """[..., P] evenly spaced step indices from 0 to length (first state and final state always included)."""
        frac = torch.linspace(0, 1, P, device=length.device)
        return (length[..., None].float() * frac).round().long()

    def support(self, gi, episodes, P):
        """States/actions of episodes [B, k] of goals gi [B], P points each -> [B, k*P, d]."""
        B, k = episodes.shape
        if k == 0:
            dev = self.obs.device
            return torch.zeros(B, 0, D_S, device=dev), torch.zeros(B, 0, D_A, device=dev)
        steps = self.support_steps(self.length[gi[:, None], episodes], P)  # [B, k, P]
        idx = (gi[:, None, None], episodes[:, :, None], steps)
        return self.obs[idx].reshape(B, k * P, D_S), self.act[idx].reshape(B, k * P, D_A)

    def order(self, gi, generator):
        """[B, E] episode order per goal: successful episodes first, random within."""
        r = torch.rand(len(gi), self.E, generator=generator, device=self.obs.device)
        return (r + 2 * self.ok[gi].float()).argsort(dim=1, descending=True)

    def eligible(self, k):
        """Goals with at least k + 1 successful demos (k support + 1 query)."""
        return torch.nonzero(self.ok.sum(1) >= k + 1).squeeze(1)

    def sample(self, batch, k, P, chunk, generator, wrong_goal=False):
        """Prompts with k support demos. With wrong_goal=True the support comes from another goal and the
        query/labels are identical to the wrong_goal=False draw from the same generator state."""
        dev = self.obs.device
        pool = self.eligible(k)
        gi = pool[torch.randint(len(pool), (batch,), generator=generator, device=dev)]
        order = self.order(gi, generator)
        gw = pool[torch.randint(len(pool), (batch,), generator=generator, device=dev)]
        gw = torch.where(gw == gi, pool[(torch.searchsorted(pool, gi) + 1) % len(pool)], gw)
        order_w = self.order(gw, generator)
        qe = order[:, k]
        L = self.length[gi, qe]
        t = (torch.rand(batch, generator=generator, device=dev) * L).long()
        steps = (t[:, None] + torch.arange(chunk, device=dev)).clamp_max(self.T - 1)
        within = (t[:, None] + torch.arange(chunk, device=dev)) < L[:, None]
        labels = self.act[gi[:, None], qe[:, None], steps]                       # [B, chunk, 5]
        mask = (self.valid[gi[:, None], qe[:, None], steps] & within).float()   # [B, chunk]
        query = self.obs[gi, qe, t]
        sg, so = (gw, order_w) if wrong_goal else (gi, order)
        s, a = self.support(sg, so[:, :k], P)
        return s, a, query, labels, mask, (self.goal[gi] - torch.as_tensor(CENTER, dtype=torch.float32, device=dev)) * 10


# ----------------------------------------------------------------------------- model
class ICLTransformer(nn.Module):
    """GPT-2 backbone with linear state/action encoders and a chunk head read at the query token."""

    def __init__(self, state_mean, state_scale, chunk=3, n_layer=8, n_embd=256, n_head=8, n_positions=512, dropout=0.0):
        super().__init__()
        from transformers import GPT2Config, GPT2Model
        self.hparams = dict(chunk=chunk, n_layer=n_layer, n_embd=n_embd, n_head=n_head, n_positions=n_positions,
                            dropout=dropout)
        cfg = GPT2Config(vocab_size=1, n_positions=n_positions, n_embd=n_embd, n_layer=n_layer, n_head=n_head,
                         n_inner=4 * n_embd, activation_function='gelu_new', resid_pdrop=dropout, embd_pdrop=dropout,
                         attn_pdrop=dropout, layer_norm_epsilon=1e-5, initializer_range=0.02, use_cache=False,
                         bos_token_id=None, eos_token_id=None)
        self.backbone = GPT2Model(cfg)
        self.state_encoder = nn.Linear(D_S, n_embd)
        self.action_encoder = nn.Linear(D_A, n_embd)
        self.head = nn.Linear(n_embd, chunk * D_A)
        self.goal_head = nn.Linear(n_embd, 2)  # auxiliary: (goal - centre) * 10, training signal only
        self.register_buffer('state_mean', torch.as_tensor(state_mean, dtype=torch.float32))
        self.register_buffer('state_scale', torch.as_tensor(state_scale, dtype=torch.float32))

    def _s(self, s):
        return self.state_encoder((s - self.state_mean) / self.state_scale)

    def _prompt(self, support_s, support_a):
        B, N = support_s.shape[:2]
        return torch.stack([self._s(support_s), self.action_encoder(support_a)], 2).reshape(B, 2 * N, self.hparams['n_embd'])

    def forward(self, support_s, support_a, query_s, with_goal=False):
        """support [B, N, d] (N may be 0), query_s [B, 28] -> [B, chunk * 5] (and the goal estimate [B, 2])."""
        x = torch.cat([self._prompt(support_s, support_a), self._s(query_s)[:, None]], 1)
        if x.shape[1] > self.hparams['n_positions']:
            raise ValueError(f'prompt of {x.shape[1]} tokens exceeds n_positions')
        h = self.backbone(inputs_embeds=x).last_hidden_state[:, -1]
        return (self.head(h), self.goal_head(h)) if with_goal else self.head(h)

    @torch.no_grad()
    def prefix(self, support_s, support_a):
        """Encode the support once; returns (past_key_values, n_tokens) for query()."""
        if support_s.shape[1] == 0:
            return None, 0
        out = self.backbone(inputs_embeds=self._prompt(support_s, support_a), use_cache=True)
        past = out.past_key_values
        if hasattr(past, 'to_legacy_cache'):
            past = past.to_legacy_cache()
        return tuple(tuple(t for t in layer) for layer in past), 2 * support_s.shape[1]

    @torch.no_grad()
    def query(self, prefix, query_s):
        """Same output as forward() for the support encoded in `prefix`; the prefix is not modified."""
        past, n = prefix
        x = self._s(query_s)[:, None]
        if past is None:
            h = self.backbone(inputs_embeds=x).last_hidden_state[:, -1]
        else:
            pos = torch.full((x.shape[0], 1), n, dtype=torch.long, device=x.device)
            h = self.backbone(inputs_embeds=x, past_key_values=past, position_ids=pos, use_cache=True).last_hidden_state[:, -1]
        return self.head(h)


def save_ckpt(path, model, extra=None):
    tmp = Path(str(path) + '.tmp')
    torch.save(dict(hparams=model.hparams, state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()},
                    **(extra or {})), tmp)
    tmp.replace(path)


def load_model(path, device='cpu'):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    m = ICLTransformer(torch.zeros(D_S), torch.ones(D_S), **ck['hparams'])
    m.load_state_dict(ck['state_dict'])
    return m.to(device).eval(), ck


# ----------------------------------------------------------------------------- training
def masked_mse(pred, labels, mask):
    e = ((pred.float().clamp(-1, 1).reshape(labels.shape) - labels) ** 2).mean(-1)
    return (e * mask).sum() / mask.sum().clamp_min(1)


@torch.no_grad()
def offline_eval(model, demos, ks, P, chunk, batches=4, batch=512, seed=0):
    """Teacher-forced chunk MSE per k: correct-goal vs wrong-goal support on the same queries."""
    model.eval()
    dev = demos.obs.device
    out = {}
    for k in ks:
        row = {}
        for cond in (('none',) if k == 0 else ('correct', 'wrong')):
            g = torch.Generator(device=dev).manual_seed(seed + 1000 * k)
            tot = gerr = 0.0
            for _ in range(batches):
                s, a, q, y, m, gt = demos.sample(batch, k, P, chunk, g, wrong_goal=cond == 'wrong')
                with torch.autocast('cuda', dtype=torch.bfloat16, enabled=dev.type == 'cuda'):
                    pred, gp = model(s, a, q, with_goal=True)
                tot += masked_mse(pred, y, m).item()
                gerr += ((gp.float() - gt).norm(dim=-1) * 10).median().item()  # cm (targets are scaled by 10/m)
            row[cond] = tot / batches
            row[cond + '_goal_cm'] = gerr / batches
        out[str(k)] = row
    model.train()
    return out


def train(a):
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / 'config.json').write_text(json.dumps(vars(a), indent=2))
    dev = torch.device('cuda' if a.device == 'auto' and torch.cuda.is_available() else ('cpu' if a.device == 'auto' else a.device))
    torch.manual_seed(a.seed)
    t0 = time.time()
    data = Path(a.data)
    tr = Demos.load(sorted(data.glob(a.train_glob)))
    va = Demos.load(sorted(data.glob(a.val_glob)))
    mean, scale = tr.state_stats()
    tr, va = tr.to(dev), va.to(dev)
    print(f'train {tr.G} goals x {tr.E} demos ({int(tr.ok.sum())} successful), val {va.G} goals; '
          f'prompt up to {2 * max(a.ks) * a.points + 1} tokens; device {dev}; {time.time() - t0:.0f}s', flush=True)
    model = ICLTransformer(mean, scale, a.chunk, a.n_layer, a.n_embd, a.n_head, a.n_positions, a.dropout).to(dev)
    print(f'{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters', flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)

    def lr_at(it):
        if it < a.warmup:
            return a.lr * (it + 1) / a.warmup
        p = min(1.0, (it - a.warmup) / max(1, a.iters - a.warmup))
        return a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))

    start, best, hist = 1, float('inf'), []
    if (out / 'last.pt').exists():
        ck = torch.load(out / 'last.pt', map_location=dev, weights_only=False)
        if 'opt' in ck and ck['iter'] < a.iters:
            model.load_state_dict(ck['state_dict']); opt.load_state_dict(ck['opt'])
            start, best = ck['iter'] + 1, ck['best']
            hist = json.loads((out / 'history.json').read_text()) if (out / 'history.json').exists() else []
            print(f'resumed from iter {ck["iter"]}', flush=True)
    gen = torch.Generator(device=dev).manual_seed(a.seed * 7919 + start)
    ks, run = list(a.ks), 0.0
    for it in range(start, a.iters + 1):
        for grp in opt.param_groups:
            grp['lr'] = lr_at(it)
        k = ks[it % len(ks)]
        s, ac, q, y, m, gt = tr.sample(a.batch, k, a.points, a.chunk, gen)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=dev.type == 'cuda'):
            pred, gp = model(s, ac, q, with_goal=True)
        loss = masked_mse(pred, y, m)
        if k > 0 and a.goal_aux > 0:
            loss = loss + a.goal_aux * ((gp.float() - gt) ** 2).mean()
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        run += loss.item() if it % 50 == 0 else 0.0
        if it % a.log_every == 0 or it == a.iters:
            ev = offline_eval(model, va, [0] + [x for x in ks if x], a.points, a.chunk)
            kmax = str(max(ks))
            row = dict(iter=it, train_mse=run / max(1, a.log_every // 50), val=ev, lr=lr_at(it), sec=round(time.time() - t0))
            run = 0.0
            hist.append(row)
            vk = ev[kmax]['correct'] if kmax != '0' else ev['0']['none']
            if vk < best:
                best = vk
                save_ckpt(out / 'best.pt', model, dict(iter=it, val=ev, points=a.points))
            print(json.dumps(dict(iter=it, train=round(row['train_mse'], 5), sec=row['sec'],
                                  **{f'val_k{kk}': {c: round(v, 5) for c, v in r.items()} for kk, r in ev.items()})), flush=True)
            (out / 'history.json').write_text(json.dumps(hist, indent=1))
        if a.save_every and it % a.save_every == 0 and it < a.iters:
            ck = dict(iter=it, best=best, opt=opt.state_dict(), points=a.points)
            save_ckpt(out / 'last.pt', model, ck)
    save_ckpt(out / 'last.pt', model, dict(iter=a.iters, best=best, points=a.points))
    print(f'done in {time.time() - t0:.0f}s', flush=True)


# ----------------------------------------------------------------------------- closed-loop evaluation
_W = {}


def _eval_init(cfg):
    import gymnasium as gym
    import ocbench  # noqa: F401
    torch.set_num_threads(1)
    _W['cfg'] = cfg
    _W['env'] = gym.make(ENV_ID)
    _W['test'] = Demos.load([Path(f) for f in cfg['test_files']])
    if cfg.get('ckpt'):
        _W['icl'], _ = load_model(cfg['ckpt'])
    if cfg.get('bc_ckpt'):
        import bc
        ck = torch.load(cfg['bc_ckpt'], map_location='cpu', weights_only=False)
        model, fwd = bc.build(ck['in_dim'], ck['history'], ck['hidden'], ck['layers'], ck.get('action', 'joint'),
                              ck.get('chunk', 1), ck.get('dropout', 0.0), ck.get('arch', 'mlp'))
        model.load_state_dict(ck['model']); model.eval()
        _W['bc'] = (fwd, ck)
    if cfg.get('expert'):
        from ocbench.oracles import BlockController
        _W['expert'] = BlockController(_W['env'])


def start_state(env, goal, g, j):
    """Reset to goal with a new start for (test goal g, start j); the cube must start >= 6 cm from the goal."""
    task = dict(task_name='move', goal_xyzs=np.array([[*goal, CUBE]]))
    for r in range(100):
        ob, info = env.reset(seed=EVAL_SEED_BASE + g * 1000 + j * 10 + r, options={'task_info': task})
        if np.linalg.norm(info['privileged/block_0_pos'][:2] - goal) >= 0.06:
            return ob, info
    raise RuntimeError('no valid start')


def _episode(item):
    cond, g, j = item
    from ee_actions import ee_to_joint
    cfg, env, test = _W['cfg'], _W['env'], _W['test']
    goal = test.goal[g].numpy().astype(np.float64)
    ob, info = start_state(env, goal, g, j)
    kind = cond['kind']
    d0 = np.linalg.norm(info['privileged/block_0_pos'][:2] - goal)
    queue, succ, maxz = [], False, 0.0
    if kind == 'icl':
        model = _W['icl']
        gs = g if cond['support'] == 'correct' else (g + 1 + j % (test.G - 1)) % test.G
        okeps = torch.nonzero(test.ok[gs]).squeeze(1)[:cond['k']]
        s, a = test.support(torch.tensor([gs]), okeps[None], cfg['points'])
        prefix = model.prefix(s, a)
        C = model.hparams['chunk']
    elif kind == 'bc':
        fwd, ck = _W['bc']
        C = ck.get('chunk', 1)
    else:
        ctrl = _W['expert']
        np.random.seed(EVAL_SEED_BASE + g * 1000 + j)
        ctrl.reset(ob, info)
    E = cond.get('execute') or (C if kind != 'expert' else 1)
    for t in range(T_MAX):
        if kind == 'expert':
            act = ctrl.select_action(ob, info)
        else:
            if not queue:
                with torch.no_grad():
                    if kind == 'icl':
                        c = model.query(prefix, torch.as_tensor(ob, dtype=torch.float32)[None])[0]
                    else:
                        import bc
                        x = bc.policy_input(ob, goal, info['privileged/block_0_pos'][:2], np.zeros((0, D_A)))
                        c = fwd(torch.as_tensor(x)[None])[0]
                queue = list(np.clip(c.numpy(), -1, 1).reshape(C, D_A)[:E])
            act = ee_to_joint(env, queue.pop(0))
        ob, _, term, trunc, info = env.step(act)
        maxz = max(maxz, info['privileged/block_0_pos'][2])
        succ |= bool(info['success'])
        if term or trunc:
            break
    df = np.linalg.norm(info['privileged/block_0_pos'][:2] - goal)
    return dict(cond=cond['name'], g=g, j=j, q=int(test.quad[g]), success=succ, length=t + 1,
                lifted=bool(maxz > CUBE + 0.02), d0=float(d0), dfinal=float(df))


def summarize(rows):
    s = np.array([r['success'] for r in rows]); q = np.array([r['q'] for r in rows])
    return dict(n=len(rows), success=float(s.mean()), per_quadrant={int(k): float(s[q == k].mean()) for k in (1, 2, 3, 4)},
                lifted=float(np.mean([r['lifted'] for r in rows])), mean_length=float(np.mean([r['length'] for r in rows])),
                median_final_cm=float(np.median([r['dfinal'] for r in rows]) * 100))


def evaluate(a):
    data = Path(a.data)
    test_files = [str(p) for p in sorted(data.glob(a.test_glob))]
    conds = []
    if a.ckpt:
        for k in a.ks:
            conds.append(dict(name=f'icl_k{k}', kind='icl', k=k, support='correct', execute=a.execute))
            if k > 0 and a.wrong_goal:
                conds.append(dict(name=f'icl_k{k}_wronggoal', kind='icl', k=k, support='wrong', execute=a.execute))
    if a.bc_ckpt:
        conds.append(dict(name='bc_goal_given', kind='bc'))
    if a.expert:
        conds.append(dict(name='expert', kind='expert'))
    G = Demos.load([Path(f) for f in test_files]).G
    goals = list(range(min(a.goals, G)))
    cfg = dict(test_files=test_files, ckpt=a.ckpt, bc_ckpt=a.bc_ckpt, expert=a.expert, points=a.points)
    if a.ckpt:
        _, ck = load_model(a.ckpt)
        cfg['points'] = ck.get('points', a.points)
    items = [(c, g, j) for c in conds for g in goals for j in range(a.starts)]
    t0 = time.time()
    with mp.get_context('spawn').Pool(a.workers, initializer=_eval_init, initargs=(cfg,)) as pool:
        rows = pool.map(_episode, items, chunksize=4)
    res = {c['name']: summarize([r for r in rows if r['cond'] == c['name']]) for c in conds}
    for name, r in res.items():
        print(f"{name:22s} success {r['success']:6.1%}  Q {' / '.join(f'{v:.0%}' for v in r['per_quadrant'].values())}  "
              f"lifted {r['lifted']:5.1%}  median final {r['median_final_cm']:5.1f} cm  (n={r['n']})", flush=True)
    out = dict(results=res, goals=len(goals), starts=a.starts, seconds=round(time.time() - t0), ckpt=a.ckpt,
               bc_ckpt=a.bc_ckpt, rows=rows)
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))
    print(f'evaluated {len(rows)} episodes in {time.time() - t0:.0f}s', flush=True)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    t = sub.add_parser('train')
    t.add_argument('--out', required=True)
    t.add_argument('--data', default=str(DATA))
    t.add_argument('--train-glob', default='train_s*.npz')
    t.add_argument('--val-glob', default='valfresh_s*.npz')
    t.add_argument('--ks', type=int, nargs='+', default=[0, 1, 2, 3], help='support demos per prompt (cycled per batch)')
    t.add_argument('--points', type=int, default=16, help='(state, action) pairs kept per support demo')
    t.add_argument('--chunk', type=int, default=3)
    t.add_argument('--n-layer', type=int, default=8)
    t.add_argument('--n-embd', type=int, default=256)
    t.add_argument('--n-head', type=int, default=8)
    t.add_argument('--n-positions', type=int, default=512)
    t.add_argument('--dropout', type=float, default=0.0)
    t.add_argument('--goal-aux', type=float, default=0.1, help='weight of the auxiliary goal-prediction loss (k >= 1)')
    t.add_argument('--iters', type=int, default=200_000)
    t.add_argument('--batch', type=int, default=256)
    t.add_argument('--lr', type=float, default=3e-4)
    t.add_argument('--weight-decay', type=float, default=0.01)
    t.add_argument('--warmup', type=int, default=2000)
    t.add_argument('--log-every', type=int, default=2500)
    t.add_argument('--save-every', type=int, default=5000)
    t.add_argument('--device', default='auto')
    t.add_argument('--seed', type=int, default=0)
    e = sub.add_parser('eval')
    e.add_argument('--ckpt', default='', help='ICL checkpoint (omit to evaluate only --bc-ckpt / --expert)')
    e.add_argument('--bc-ckpt', default='', help='goal-conditioned bc.py checkpoint, evaluated on the same starts')
    e.add_argument('--expert', action='store_true')
    e.add_argument('--data', default=str(DATA))
    e.add_argument('--test-glob', default='test_s*.npz')
    e.add_argument('--ks', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    e.add_argument('--wrong-goal', action=argparse.BooleanOptionalAction, default=True)
    e.add_argument('--points', type=int, default=16)
    e.add_argument('--execute', type=int, default=None, help='actions run per predicted chunk (default: all)')
    e.add_argument('--goals', type=int, default=200)
    e.add_argument('--starts', type=int, default=2, help='closed-loop episodes per test goal and condition')
    e.add_argument('--workers', type=int, default=8)
    e.add_argument('--out', default='')
    a = p.parse_args()
    train(a) if a.cmd == 'train' else evaluate(a)


if __name__ == '__main__':
    main()

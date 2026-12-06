"""In-context imitation (ICL) transformer for OCBench block-lite-single (task 1) with random goals, following the
team specification (PushT_ICL_Transformer_Spec.md, origin/main).

A GPT-2 transformer sees k scripted demonstrations of moving the cube to one hidden goal, then controls the robot
from a new start. It never sees the goal: its states are the plain 28-D OCBench observation, which contains no goal
(two resets with the same seed and different goals give identical observations). The goal can only be inferred from
the demonstrations.

Spec-defined (sections 2-7):
  - backbone: GPT2Model, 12 layers x 256 x 8 heads, n_inner 1024, gelu_new, no dropout, 1024 positions, vocab 1
    with the word embedding frozen; linear state/action encoders and action head with normal(0, 0.02) weights and
    zero biases; native GPT-2 initialization for the backbone
  - tokens [E_s(s_1), E_a(A_1), ..., E_s(s_N), E_a(A_N), E_s(s_q)]; A_i is the chunk of H actions from step i
    (H = 1 primary; H = 8 is the spec's separate chunking experiment); no BOS/EOS/separators; same N in a batch
  - query-only MSE on the H x 5 prediction, before clipping; predictions clipped to [-1, 1] when executed
  - states normalized with training-split mean / max(std, 1e-6); actions are the expert's normalized
    gripper-space commands (`ee_act`, already in [-1, 1]), not normalized again
  - k = 0, 1, 2, 4, 8 support snippets per prompt, varied across batches (including zero context)
  - query and support anchors have at least H valid future actions, within one episode
  - H = 8 is evaluated executing 1 predicted action before replanning (spec section 9)
Choices the spec leaves to us (section 9; recorded in config.json): a snippet is one whole demonstration sampled at
P = 16 evenly spaced anchors from its first to its last valid anchor (k = 8 -> 257 tokens); AdamW lr 1e-4, no weight
decay, 1,000 warmup steps, cosine decay to 0.1x, gradient clipping 1.0, bf16 autocast (as in our Push-T v1); batch
and step count; best.pt = lowest validation MSE at k = 8 with correct-goal demos. Query anchors skip the expert's
deliberate-mistake segments: those detours are driven by the oracle's hidden state, not by the observation (spec
section 7). The query episode is a successful demo; the support order puts the remaining successful demos first.
Departures, off by default and labelled when used: --final-state (add each demo's final state, cube at the goal,
with a zero action token) and --goal-aux (auxiliary goal-estimate head; training signal only). Both come from Izat's
MuJoCo Push-T ICL work. Closed-loop evaluation encodes the fixed support once per episode (KV cache); this gives the
same outputs as the full forward pass (checked to ~1e-7) and only saves time.

Data (collect.py, 9 demos per goal from different starts, gripper-space actions):
  data/ocbench-block/icl9/train_s*.npz  seed 4, 2,000 goals
  data/ocbench-block/icl9/val_s*.npz    seed 5, 100 goals (checkpoint selection)
  data/ocbench-block/icl9/test_s*.npz   seed 6, 200 goals (final offline and closed-loop evaluation only)

Usage:
  python icl.py train --out runs/icl_h1 --horizon 1
  python icl.py offline --ckpt runs/icl_h1/best.pt --out runs/icl_h1/offline_test.json
  python icl.py eval --ckpt runs/icl_h1/best.pt --out runs/icl_h1/closed_loop_test.json [--bc-ckpt BC.pt --expert]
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

DATA = Path(__file__).resolve().parents[2] / 'data' / 'ocbench-block' / 'icl9'
ENV_ID = 'block-cpu-lite-single-task1-v0'
D_S, D_A = 28, 5
EVAL_SEED_BASE = 9_000_000


def quadrant(xy):
    dx, dy = np.asarray(xy) - CENTER
    return 1 if dx >= 0 and dy >= 0 else 2 if dx < 0 and dy >= 0 else 3 if dx < 0 else 4


# ----------------------------------------------------------------------------- data
class Demos:
    """Episodes grouped by goal and padded to T_MAX steps (+ the final state).

    obs [G, E, T+1, 28], act [G, E, T+1, 5] (zero past the end), mistake [G, E, T+1], length [G, E], ok [G, E]
    (successful), goal [G, 2], quad [G]. prepare(H) adds the anchor tables for horizon H.
    """

    def __init__(self, obs, act, mistake, length, ok, goal, quad):
        self.obs, self.act, self.mistake, self.length, self.ok, self.goal, self.quad = obs, act, mistake, length, ok, goal, quad
        self.G, self.E = obs.shape[:2]
        self.H = None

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
        mistake = np.ones((G, E, T_MAX + 1), bool); length = np.ones((G, E), np.int64); ok = np.zeros((G, E), bool)
        goal = np.zeros((G, 2), np.float32)
        for g, key in enumerate(keys):
            for e, ep in enumerate(groups[key]):
                L = ep['L']
                obs[g, e, :L + 1], act[g, e, :L], mistake[g, e, :L] = ep['obs'], ep['act'], ep['mistake']
                length[g, e] = L; ok[g, e] = ep['ok']
            goal[g] = groups[key][0]['goal']
        quad = np.array([quadrant(x) for x in goal])
        return cls(*(torch.as_tensor(x) for x in (obs, act, mistake, length, ok, goal, quad)))

    def to(self, device):
        d = Demos(*(x.to(device) for x in (self.obs, self.act, self.mistake, self.length, self.ok, self.goal, self.quad)))
        if self.H is not None:
            d.prepare(self.H)
        return d

    def prepare(self, H):
        """Anchor tables for horizon H: a query anchor t has t + H <= L and no mistake step in [t, t + H)."""
        self.H = H
        T1 = self.obs.shape[2]
        t = torch.arange(T1, device=self.obs.device)
        clean = ~self.mistake
        win = torch.ones_like(clean)
        for j in range(H):  # all of t..t+H-1 clean
            win &= torch.cat([clean[..., j:], torch.zeros_like(clean[..., :j])], -1)
        self.anchor_ok = win & ((t + H) <= self.length[..., None])
        self.anchor_cum = self.anchor_ok.long().cumsum(-1)
        self.n_anchor = self.anchor_cum[..., -1]
        return self

    def state_stats(self):
        """Training-split statistics over all states the learner can see (spec section 7)."""
        t = torch.arange(self.obs.shape[2], device=self.obs.device)
        x = self.obs[t <= self.length[..., None]]
        return x.mean(0), x.std(0).clamp_min(1e-6)

    def support_steps(self, gi, episodes, P, final_state=False):
        """[B, k, P] evenly spaced support anchors from 0 to L - H (the last anchor with H future actions);
        with final_state the last point is the final state L instead."""
        L = self.length[gi[:, None], episodes]
        last = L if final_state else (L - self.H).clamp_min(0)
        frac = torch.linspace(0, 1, P, device=L.device)
        return (last[..., None].float() * frac).round().long()

    def chunks(self, gi, episodes, steps):
        """Action chunks [B, k, P, H*5] for steps [B, k, P] (zero past the episode end, i.e. only at the final state)."""
        H, T1 = self.H, self.obs.shape[2]
        idx = (steps[..., None] + torch.arange(H, device=steps.device)).clamp_max(T1 - 1)
        a = self.act[gi[:, None, None, None], episodes[:, :, None, None], idx]
        return a.flatten(-2)

    def support(self, gi, episodes, P, final_state=False):
        """States [B, k*P, 28] and action chunks [B, k*P, H*5] of episodes [B, k] of goals gi [B]."""
        B, k = episodes.shape
        dev = self.obs.device
        if k == 0:
            return torch.zeros(B, 0, D_S, device=dev), torch.zeros(B, 0, self.H * D_A, device=dev)
        steps = self.support_steps(gi, episodes, P, final_state)
        s = self.obs[gi[:, None, None], episodes[:, :, None], steps]
        a = self.chunks(gi, episodes, steps)
        return s.reshape(B, k * P, D_S), a.reshape(B, k * P, self.H * D_A)

    def order(self, gi, generator):
        """[B, E] episode order per goal: successful episodes first, random within each group."""
        r = torch.rand(len(gi), self.E, generator=generator, device=self.obs.device)
        return (r + 2 * self.ok[gi].float()).argsort(dim=1, descending=True)

    def sample(self, batch, k, P, generator, wrong_goal=False, final_state=False):
        """One batch with k support demos. The query is a different, successful episode of the same goal at a random
        valid anchor (31% of goals have a failed demo among their 9; at k = 8 it lands in the support, not the query).
        With wrong_goal=True the support comes from another goal; query and labels are identical to the
        wrong_goal=False draw from the same generator state."""
        dev = self.obs.device
        gi = torch.randint(self.G, (batch,), generator=generator, device=dev)
        order = self.order(gi, generator)
        gw = (gi + torch.randint(1, self.G, (batch,), generator=generator, device=dev)) % self.G
        order_w = self.order(gw, generator)
        qe, order = order[:, 0], order[:, 1:]  # query: a successful demo (if any); support: the others, successful first
        n = self.n_anchor[gi, qe].clamp_min(1)
        r = (torch.rand(batch, generator=generator, device=dev) * n).long() + 1           # rank among valid anchors
        t = torch.searchsorted(self.anchor_cum[gi, qe], r[:, None]).squeeze(1)          # step of the r-th anchor
        t = t.clamp_max(self.obs.shape[2] - 1)
        labels = self.chunks(gi, qe[:, None], t[:, None, None]).reshape(batch, self.H, D_A)
        query = self.obs[gi, qe, t]
        sg, so = (gw, order_w) if wrong_goal else (gi, order)
        s, a = self.support(sg, so[:, :k], P, final_state)
        goal_t = (self.goal[gi] - torch.as_tensor(CENTER, dtype=torch.float32, device=dev)) * 10
        return s, a, query, labels, goal_t


# ----------------------------------------------------------------------------- model
class ICLTransformer(nn.Module):
    """Spec section 5: GPT2Model backbone + linear state encoder, action(-chunk) encoder and action head."""

    def __init__(self, state_mean, state_scale, horizon=1, goal_aux=False, n_layer=12, n_embd=256, n_head=8,
                 n_positions=1024):
        super().__init__()
        from transformers import GPT2Config, GPT2Model
        self.hparams = dict(horizon=horizon, goal_aux=goal_aux, n_layer=n_layer, n_embd=n_embd, n_head=n_head,
                            n_positions=n_positions)
        cfg = GPT2Config(vocab_size=1, n_positions=n_positions, n_embd=n_embd, n_layer=n_layer, n_head=n_head,
                         n_inner=4 * n_embd, activation_function='gelu_new', resid_pdrop=0.0, embd_pdrop=0.0,
                         attn_pdrop=0.0, layer_norm_epsilon=1e-5, initializer_range=0.02, scale_attn_weights=True,
                         scale_attn_by_inverse_layer_idx=False, reorder_and_upcast_attn=False,
                         add_cross_attention=False, use_cache=False, bos_token_id=None, eos_token_id=None)
        self.backbone = GPT2Model(cfg)
        self.backbone.wte.weight.requires_grad_(False)
        self.state_encoder = nn.Linear(D_S, n_embd)
        self.action_encoder = nn.Linear(horizon * D_A, n_embd)
        self.action_head = nn.Linear(n_embd, horizon * D_A)
        layers = [self.state_encoder, self.action_encoder, self.action_head]
        if goal_aux:  # departure from the spec (labelled variant only)
            self.goal_head = nn.Linear(n_embd, 2)
            layers.append(self.goal_head)
        for layer in layers:
            nn.init.normal_(layer.weight, mean=0.0, std=0.02)
            nn.init.zeros_(layer.bias)
        self.register_buffer('state_mean', torch.as_tensor(state_mean, dtype=torch.float32))
        self.register_buffer('state_scale', torch.as_tensor(state_scale, dtype=torch.float32))

    def _s(self, s):
        return self.state_encoder((s - self.state_mean) / self.state_scale)

    def _prompt(self, support_s, support_a):
        B, N = support_s.shape[:2]
        return torch.stack([self._s(support_s), self.action_encoder(support_a)], 2).reshape(B, 2 * N, self.hparams['n_embd'])

    def forward(self, support_s, support_a, query_s, with_goal=False):
        """support_s [B, N, 28], support_a [B, N, H*5] (N may be 0), query_s [B, 28] -> [B, H*5] (+ goal [B, 2])."""
        x = torch.cat([self._prompt(support_s, support_a), self._s(query_s)[:, None]], 1)
        if x.shape[1] > self.hparams['n_positions']:
            raise ValueError(f'prompt of {x.shape[1]} tokens exceeds n_positions')
        h = self.backbone(inputs_embeds=x).last_hidden_state[:, -1]
        if with_goal:
            return self.action_head(h), (self.goal_head(h) if self.hparams['goal_aux'] else None)
        return self.action_head(h)

    @torch.no_grad()
    def prefix(self, support_s, support_a):
        """Encode a fixed support once (evaluation speed-up); returns (past_key_values, n_tokens)."""
        if support_s.shape[1] == 0:
            return None, 0
        past = self.backbone(inputs_embeds=self._prompt(support_s, support_a), use_cache=True).past_key_values
        if hasattr(past, 'to_legacy_cache'):
            past = past.to_legacy_cache()
        return tuple(tuple(t for t in layer) for layer in past), 2 * support_s.shape[1]

    @torch.no_grad()
    def query(self, prefix, query_s):
        """Same output as forward() for the support encoded in `prefix`; the prefix is not modified."""
        past, n = prefix
        x = self._s(query_s)[:, None]
        if past is None:
            return self.action_head(self.backbone(inputs_embeds=x).last_hidden_state[:, -1])
        pos = torch.full((x.shape[0], 1), n, dtype=torch.long, device=x.device)
        h = self.backbone(inputs_embeds=x, past_key_values=past, position_ids=pos, use_cache=True).last_hidden_state[:, -1]
        return self.action_head(h)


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
@torch.no_grad()
def offline_eval(model, demos, ks, P, batches=4, batch=512, seed=0, final_state=False):
    """Teacher-forced query MSE per k: correct-goal vs wrong-goal support on identical queries (spec section 8)."""
    model.eval()
    dev = demos.obs.device
    out = {}
    for k in ks:
        row = {}
        for cond in (('none',) if k == 0 else ('correct', 'wrong')):
            g = torch.Generator(device=dev).manual_seed(seed + 1000 * k)
            tot, gerr = 0.0, []
            for _ in range(batches):
                s, a, q, y, gt = demos.sample(batch, k, P, g, wrong_goal=cond == 'wrong', final_state=final_state)
                with torch.autocast('cuda', dtype=torch.bfloat16, enabled=dev.type == 'cuda'):
                    pred, gp = model(s, a, q, with_goal=True)
                tot += nn.functional.mse_loss(pred.float(), y.flatten(1)).item()
                if gp is not None:
                    gerr.append(((gp.float() - gt).norm(dim=-1) * 10).median().item())  # cm (targets are 10/m)
            row[cond] = tot / batches
            if gerr:
                row[cond + '_goal_cm'] = float(np.mean(gerr))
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
    tr = Demos.load(sorted(data.glob(a.train_glob))).prepare(a.horizon)
    va = Demos.load(sorted(data.glob(a.val_glob))).prepare(a.horizon)
    mean, scale = tr.state_stats()
    tr, va = tr.to(dev), va.to(dev)
    print(f'train {tr.G} goals x {tr.E} demos ({int(tr.ok.sum())} successful), val {va.G} goals; H={a.horizon}; '
          f'prompt up to {2 * max(a.ks) * a.points + 1} tokens; device {dev}; {time.time() - t0:.0f}s', flush=True)
    model = ICLTransformer(mean, scale, a.horizon, a.goal_aux > 0).to(dev)
    n_all = sum(p.numel() for p in model.parameters()); n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'{n_all / 1e6:.2f}M parameters ({n_tr / 1e6:.2f}M trainable)', flush=True)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=a.weight_decay)

    def lr_at(it):
        if it < a.warmup:
            return a.lr * (it + 1) / a.warmup
        p = min(1.0, (it - a.warmup) / max(1, a.iters - a.warmup))
        return a.lr * (a.lr_min_frac + (1 - a.lr_min_frac) * 0.5 * (1 + math.cos(math.pi * p)))

    start, best, hist = 1, float('inf'), []
    if (out / 'last.pt').exists():
        ck = torch.load(out / 'last.pt', map_location=dev, weights_only=False)
        if 'opt' in ck and ck['iter'] < a.iters:
            model.load_state_dict(ck['state_dict']); opt.load_state_dict(ck['opt'])
            start, best = ck['iter'] + 1, ck['best']
            hist = json.loads((out / 'history.json').read_text()) if (out / 'history.json').exists() else []
            print(f'resumed from iter {ck["iter"]}', flush=True)
    gen = torch.Generator(device=dev).manual_seed(a.seed * 7919 + start)
    ks, run, nrun = list(a.ks), 0.0, 0
    kmax = str(max(ks))
    extra = dict(points=a.points, final_state=a.final_state)
    for it in range(start, a.iters + 1):
        for grp in opt.param_groups:
            grp['lr'] = lr_at(it)
        k = ks[it % len(ks)]  # same k within a batch, varied across batches (spec section 4)
        s, ac, q, y, gt = tr.sample(a.batch, k, a.points, gen, final_state=a.final_state)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=dev.type == 'cuda'):
            pred, gp = model(s, ac, q, with_goal=True)
        loss = nn.functional.mse_loss(pred.float(), y.flatten(1))  # query-only MSE before clipping (spec section 6)
        if gp is not None and k > 0:
            loss = loss + a.goal_aux * ((gp.float() - gt) ** 2).mean()
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if it % 50 == 0:
            run += loss.item(); nrun += 1
        if it % a.log_every == 0 or it == a.iters:
            ev = offline_eval(model, va, [0] + [x for x in ks if x], a.points, final_state=a.final_state)
            row = dict(iter=it, train_loss=run / max(1, nrun), val=ev, lr=lr_at(it), sec=round(time.time() - t0))
            run, nrun = 0.0, 0
            hist.append(row)
            vk = ev[kmax]['correct'] if kmax != '0' else ev['0']['none']
            if vk < best:
                best = vk
                save_ckpt(out / 'best.pt', model, dict(iter=it, val=ev, **extra))
            print(json.dumps(dict(iter=it, train=round(row['train_loss'], 5), sec=row['sec'],
                                  **{f'val_k{kk}': {c: round(v, 5) for c, v in r.items()} for kk, r in ev.items()})), flush=True)
            (out / 'history.json').write_text(json.dumps(hist, indent=1))
        if a.save_every and it % a.save_every == 0 and it < a.iters:
            save_ckpt(out / 'last.pt', model, dict(iter=it, best=best, opt=opt.state_dict(), **extra))
    save_ckpt(out / 'last.pt', model, dict(iter=a.iters, best=best, **extra))
    print(f'done in {time.time() - t0:.0f}s', flush=True)


def offline(a):
    """Teacher-forced action error on the test split (spec section 8: report action error alongside success)."""
    model, ck = load_model(a.ckpt, 'cuda' if torch.cuda.is_available() and a.device != 'cpu' else 'cpu')
    dev = next(model.parameters()).device
    te = Demos.load(sorted(Path(a.data).glob(a.test_glob))).prepare(model.hparams['horizon']).to(dev)
    ev = offline_eval(model, te, a.ks, ck.get('points', 16), batches=a.batches, final_state=ck.get('final_state', False))
    for k, r in ev.items():
        print(f'k={k}: ' + '  '.join(f'{c} {v:.5f}' for c, v in r.items()), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(dict(test_mse=ev, ckpt=a.ckpt, iter=ck.get('iter')), indent=1))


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
        _W['test'].prepare(_W['icl'].hparams['horizon'])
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


def support_episodes(test, g, k):
    """Deterministic support for test goal g: successful demos first, in collection order."""
    order = torch.argsort((~test.ok[g]).long(), stable=True)
    return order[:k]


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
        s, a = test.support(torch.tensor([gs]), support_episodes(test, gs, cond['k'])[None], cfg['points'],
                            cfg['final_state'])
        prefix = model.prefix(s, a)
        C = model.hparams['horizon']
    elif kind == 'bc':
        fwd, ck = _W['bc']
        C = ck.get('chunk', 1)
    else:
        ctrl = _W['expert']
        np.random.seed(EVAL_SEED_BASE + g * 1000 + j)
        ctrl.reset(ob, info)
        C = 1
    E = cond.get('execute') or (1 if kind == 'icl' else C)  # spec: execute 1 predicted action before replanning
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
    cfg = dict(test_files=test_files, ckpt=a.ckpt, bc_ckpt=a.bc_ckpt, expert=a.expert, points=16, final_state=False)
    if a.ckpt:
        _, ck = load_model(a.ckpt)
        cfg.update(points=ck.get('points', 16), final_state=ck.get('final_state', False))
        tag = f'_exec{a.execute}' if a.execute else ''
        for k in a.ks:
            conds.append(dict(name=f'icl_k{k}{tag}', kind='icl', k=k, support='correct', execute=a.execute))
            if k > 0 and a.wrong_goal:
                conds.append(dict(name=f'icl_k{k}_wronggoal{tag}', kind='icl', k=k, support='wrong', execute=a.execute))
    if a.bc_ckpt:
        conds.append(dict(name='bc_goal_given', kind='bc'))
    if a.expert:
        conds.append(dict(name='expert', kind='expert'))
    G = Demos.load([Path(f) for f in test_files]).G
    goals = list(range(min(a.goals, G)))
    items = [(c, g, j) for c in conds for g in goals for j in range(a.starts)]
    t0 = time.time()
    with mp.get_context('spawn').Pool(a.workers, initializer=_eval_init, initargs=(cfg,)) as pool:
        rows = pool.map(_episode, items, chunksize=4)
    res = {c['name']: summarize([r for r in rows if r['cond'] == c['name']]) for c in conds}
    for name, r in res.items():
        print(f"{name:26s} success {r['success']:6.1%}  Q {' / '.join(f'{v:.0%}' for v in r['per_quadrant'].values())}  "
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
    t.add_argument('--val-glob', default='val_s*.npz')
    t.add_argument('--horizon', type=int, default=1, help='H: actions per token and per prediction (spec: 1 primary, 8 chunking)')
    t.add_argument('--ks', type=int, nargs='+', default=[0, 1, 2, 4, 8], help='support snippets per prompt (spec)')
    t.add_argument('--points', type=int, default=16, help='(state, action-chunk) pairs per snippet (one whole demo)')
    t.add_argument('--final-state', action='store_true', help='DEPARTURE: end each snippet at its final state (zero action)')
    t.add_argument('--goal-aux', type=float, default=0.0, help='DEPARTURE: weight of an auxiliary goal-estimate head')
    t.add_argument('--iters', type=int, default=150_000)
    t.add_argument('--batch', type=int, default=256)
    t.add_argument('--lr', type=float, default=1e-4)
    t.add_argument('--lr-min-frac', type=float, default=0.1)
    t.add_argument('--weight-decay', type=float, default=0.0)
    t.add_argument('--warmup', type=int, default=1000)
    t.add_argument('--log-every', type=int, default=2500)
    t.add_argument('--save-every', type=int, default=5000)
    t.add_argument('--device', default='auto')
    t.add_argument('--seed', type=int, default=0)
    o = sub.add_parser('offline')
    o.add_argument('--ckpt', required=True)
    o.add_argument('--data', default=str(DATA))
    o.add_argument('--test-glob', default='test_s*.npz')
    o.add_argument('--ks', type=int, nargs='+', default=[0, 1, 2, 4, 8])
    o.add_argument('--batches', type=int, default=16)
    o.add_argument('--device', default='auto')
    o.add_argument('--out', default='')
    e = sub.add_parser('eval')
    e.add_argument('--ckpt', default='', help='ICL checkpoint (omit to evaluate only --bc-ckpt / --expert)')
    e.add_argument('--bc-ckpt', default='', help='goal-conditioned bc.py checkpoint, evaluated on the same starts')
    e.add_argument('--expert', action='store_true')
    e.add_argument('--data', default=str(DATA))
    e.add_argument('--test-glob', default='test_s*.npz')
    e.add_argument('--ks', type=int, nargs='+', default=[0, 1, 2, 4, 8])
    e.add_argument('--wrong-goal', action=argparse.BooleanOptionalAction, default=True)
    e.add_argument('--execute', type=int, default=None, help='actions run per prediction (default 1, the spec setting)')
    e.add_argument('--goals', type=int, default=200)
    e.add_argument('--starts', type=int, default=2, help='closed-loop episodes per test goal and condition')
    e.add_argument('--workers', type=int, default=8)
    e.add_argument('--out', default='')
    a = p.parse_args()
    {'train': train, 'offline': offline, 'eval': evaluate}[a.cmd](a)


if __name__ == '__main__':
    main()

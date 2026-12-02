"""In-context goal inference on variable-goal Push-T (Jimmy).

Follows CODEX_CONTEXT.md (variable-goal experiment) and PushT_ICL_Transformer_Spec.md (backbone and
token layout). The learner never sees the goal: a prompt holds demonstrations from ONE expert pushing to
ONE hidden goal, plus a query state from a separate episode with the same expert and goal; the label is the
expert's action at that state. One learner is trained on a balanced mixture of teachers (PPO and distilled
BC); the same frozen checkpoint is evaluated on every teacher.

Data conventions follow Nathan's state_bc/pusht_icl.py (same goal sets, demo seeds, eval seeds, file names and
fields), so demo files collected by either codebase can be used by the other.

Subcommands
  collect  roll out one frozen teacher on the fixed goals of every split -> <out>/<split>_<teacher>.npz
           (every teacher uses the same goals and reset seeds, so starts are matched across teachers)
  train    train on train-split prompts (Q1-Q3 goals) of the given teachers; select on val (Q1-Q3)
  eval     frozen evaluation per teacher: offline action error and closed-loop success with correct-goal,
           wrong-goal and no context, plus the expert itself (true goal) on the same starts

Splits (target positions; starts anywhere, including Q4):
  train Q1-Q3 | val Q1-Q3 (separate goals) | test_in Q1-Q3 (separate goals) | test_q4 Q4

Teachers are given as NAME=KIND:PATH, e.g. ppo=ppo:state_rl/teachers/x.pt, bc=bc:state_bc/teachers/y.pt.
"""
import argparse
import contextlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "state_rl"))
import pusht_vargoal as pv  # noqa: E402  (registers PushTVarGoal-v1)
from pusht_state_ppo import load_actor, make_env  # noqa: E402

OBS_DIM = 31
GOAL_COLS = (21, 22, 23)                                     # extra/goal_pos, removed for the learner
# PUSHT_ICL_KEEP_GOAL=1: the learner also sees the goal (goal-seeing ceiling; train/eval with --ks 0)
KEEP_GOAL = __import__("os").environ.get("PUSHT_ICL_KEEP_GOAL") == "1"
STATE_COLS = tuple(range(OBS_DIM)) if KEEP_GOAL else tuple(i for i in range(OBS_DIM) if i not in GOAL_COLS)
STATE_FIELDS = ["agent/qpos[7]", "agent/qvel[7]", "extra/tcp_pose[7]", "extra/obj_pose[7]"]
ACT_DIM = 7
T_EP = 100

SPLITS = {   # same goal / demo / eval seeds as Nathan's state_bc/pusht_icl.py
    "train":   dict(quadrants=(1, 2, 3), goals=2048, goal_seed=11, demo_seed=1_000_000, eval_seed=7_100_000),
    "val":     dict(quadrants=(1, 2, 3), goals=128, goal_seed=12, demo_seed=2_000_000, eval_seed=7_200_000),
    "test_in": dict(quadrants=(1, 2, 3), goals=128, goal_seed=13, demo_seed=3_000_000, eval_seed=7_300_000),
    "test_q4": dict(quadrants=(4,), goals=128, goal_seed=14, demo_seed=4_000_000, eval_seed=7_400_000),
}


def snippet_steps(T, stride, device=None):
    """Steps kept from each support episode: every stride-th, always including the last (final T pose)."""
    return torch.arange(T - 1, -1, -stride, device=device).flip(0)


def autocast(device, enabled):
    if enabled and device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.float16)
    return contextlib.nullcontext()


# ======================================================================================
# Teachers
# ======================================================================================

def parse_teacher(spec):
    """'name=kind:path' -> (name, kind, path)."""
    name, rest = spec.split("=", 1)
    kind, path = rest.split(":", 1)
    return name, kind, path


def load_teacher(kind, path, device):
    """Return an object with .act(obs [n, 31]) -> actions [n, 7] in [-1, 1] (deterministic)."""
    if kind == "ppo":
        return load_actor(path, device=device)
    if kind == "bc":
        import bc_teacher
        return bc_teacher.load(path, device=device)
    raise ValueError(f"unknown teacher kind {kind}")


# ======================================================================================
# Running jobs: (goal, episode) pairs in batches of the env's size
# ======================================================================================

@torch.no_grad()
def run_jobs(env, job_goals, policy, seed, record=False):
    """Run one 100-step episode per job. job_goals: [J, 2] (cpu). policy(obs, job_idx) -> actions.

    Jobs run in consecutive chunks of env.num_envs (the last chunk is padded, padding discarded). Chunk c
    resets with seed + c, so the same jobs, env size and seed give the same starts whatever the policy
    (ManiSkill seeds torch on reset; goals are given, not sampled).
    """
    u = env.unwrapped
    n = u.num_envs
    J = job_goals.shape[0]
    out = {k: [] for k in ("success_once", "first_success_step", "success_at_end", "final_overlap", "max_overlap",
                           "obs0")}
    if record:
        out["obs"], out["actions"] = [], []
    for c, start in enumerate(range(0, J, n)):
        idx = torch.arange(start, min(start + n, J))
        pad = torch.cat([idx, idx[-1:].expand(n - len(idx))])
        obs, _ = env.reset(seed=seed + c, options=dict(goal_xy=job_goals[pad].to(u.device)))
        assert torch.allclose(obs[:, 21:23].float().cpu(), job_goals[pad], atol=1e-5), "goal not applied"
        out["obs0"].append(obs[:len(idx)].float().cpu())
        so = torch.zeros(n, dtype=torch.bool, device=obs.device)
        first = torch.zeros(n, dtype=torch.long, device=obs.device)
        mx = torch.zeros(n, device=obs.device)
        O, A = [], []
        for t in range(T_EP):
            a = policy(obs.float(), pad.to(obs.device)).float().clamp(-1.0, 1.0)
            if record:
                O.append(obs.float()); A.append(a)
            obs, _, _, _, info = env.step(a)
            s = info["success"].bool()
            first = torch.where((first == 0) & s, torch.full_like(first, t + 1), first)
            so |= s
            ov = u.pseudo_render_intersection().float()
            mx = torch.maximum(mx, ov)
        keep = slice(0, len(idx))
        out["success_once"].append(so[keep].cpu()); out["success_at_end"].append(s[keep].cpu())
        out["first_success_step"].append(first[keep].cpu())
        out["final_overlap"].append(ov[keep].cpu()); out["max_overlap"].append(mx[keep].cpu())
        if record:
            out["obs"].append(torch.stack(O, 1)[keep].cpu()); out["actions"].append(torch.stack(A, 1)[keep].cpu())
    return {k: torch.cat(v) for k, v in out.items()}


# ======================================================================================
# collect
# ======================================================================================

def split_goals(n, quadrants, seed):
    """A split's goal set, reproducible from seed (Nathan's sample_goal_set): CPU, global RNG untouched."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return pv.sample_goals(n, quadrants).float().cpu()


def cmd_collect(args):
    name, kind, path = parse_teacher(args.teacher)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    env = make_env(args.num_envs, sim_backend=args.sim_backend)
    teacher = load_teacher(kind, path, env.unwrapped.device)
    for split in args.splits:
        cfg = SPLITS[split]
        f = out / f"{split}_{name}.npz"
        if f.exists() and not args.overwrite:
            print("exists, skipping:", f, flush=True)
            continue
        n_goals = args.goals or cfg["goals"]
        goals = split_goals(n_goals, cfg["quadrants"], cfg["goal_seed"])
        E = args.episodes
        t0 = time.time()
        r = run_jobs(env, goals.repeat_interleave(E, 0), lambda o, j: teacher.act(o), seed=cfg["demo_seed"],
                     record=True)
        first = r["first_success_step"].reshape(n_goals, E).numpy()
        end = r["success_at_end"].reshape(n_goals, E).numpy()
        np.savez(f, obs=r["obs"].reshape(n_goals, E, T_EP, OBS_DIM).numpy().astype(np.float32),
                 actions=r["actions"].reshape(n_goals, E, T_EP, ACT_DIM).numpy().astype(np.float32),
                 first_success_step=first, success_at_end=end, goal_xy=goals.numpy(),
                 goal_quadrant=pv.quadrant_of(goals).numpy(),
                 final_overlap=r["final_overlap"].reshape(n_goals, E).numpy().astype(np.float32))
        meta = dict(split=split, teacher=name, kind=kind, goals=n_goals, episodes_per_goal=E, steps=T_EP,
                    env_id="PushTVarGoal-v1", quadrants=list(cfg["quadrants"]), goal_seed=cfg["goal_seed"],
                    demo_seed_base=cfg["demo_seed"], num_envs=args.num_envs, noise_std=0.0,
                    success_once=float((first > 0).mean()), success_at_end=float(end.mean()),
                    teacher_checkpoint=path, seconds=round(time.time() - t0, 1))
        f.with_suffix(".json").write_text(json.dumps(meta, indent=2))
        print(f"[{name}] {split:>7}: {n_goals} goals x {E} episodes  success-once {meta['success_once']:.1%}  "
              f"at end {meta['success_at_end']:.1%}  ({meta['seconds']:.0f}s)", flush=True)


# ======================================================================================
# Learner (PushT_ICL_Transformer_Spec.md sections 2, 4-6)
# ======================================================================================

class ICLPolicy(nn.Module):
    def __init__(self, d_s, d_a, H=1, n_positions=1024):
        super().__init__()
        from transformers import GPT2Config, GPT2Model
        self.d_s, self.d_a, self.H = d_s, d_a, H
        self.config = GPT2Config(
            vocab_size=1, n_positions=n_positions, n_embd=256, n_layer=12, n_head=8, n_inner=1024,
            activation_function="gelu_new", resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0,
            layer_norm_epsilon=1e-5, initializer_range=0.02, scale_attn_weights=True,
            scale_attn_by_inverse_layer_idx=False, reorder_and_upcast_attn=False,
            add_cross_attention=False, use_cache=False, bos_token_id=None, eos_token_id=None,
            attn_implementation="sdpa")   # fused causal attention; same math as eager
        self.backbone = GPT2Model(self.config)
        self.backbone.wte.weight.requires_grad_(False)
        self.state_encoder = nn.Linear(d_s, 256)
        self.action_encoder = nn.Linear(H * d_a, 256)
        self.action_head = nn.Linear(256, H * d_a)
        for layer in (self.state_encoder, self.action_encoder, self.action_head):
            nn.init.normal_(layer.weight, mean=0.0, std=0.02)
            nn.init.zeros_(layer.bias)

    def forward(self, support_states, support_actions, query_states):
        """support_states [B,N,d_s], support_actions [B,N,H*d_a] or [B,N,H,d_a], query_states [B,d_s]."""
        B, N = support_states.shape[:2]
        query = self.state_encoder(query_states).unsqueeze(1)
        if N:
            s = self.state_encoder(support_states)
            a = self.action_encoder(support_actions.reshape(B, N, -1))
            tokens = torch.cat((torch.stack((s, a), dim=2).flatten(1, 2), query), dim=1)
        else:
            tokens = query
        if tokens.shape[1] > self.config.n_positions:
            raise ValueError("Context exceeds the configured token budget")
        hidden = self.backbone(inputs_embeds=tokens).last_hidden_state
        return self.action_head(hidden[:, -1]).reshape(B, self.H, self.d_a)


def count_params(m):
    return sum(p.numel() for p in m.parameters()), sum(p.numel() for p in m.parameters() if p.requires_grad)


# ======================================================================================
# Episode banks and prompts (all on the device; no Python loop over examples)
# ======================================================================================

def compute_stats(paths):
    """State mean/std over the train splits of all teachers (one shared normalization)."""
    s, ss, n = 0.0, 0.0, 0
    for p in paths:
        x = np.load(p)["obs"][..., list(STATE_COLS)].reshape(-1, len(STATE_COLS)).astype(np.float64)
        s, ss, n = s + x.sum(0), ss + (x ** 2).sum(0), n + len(x)
    mean = s / n
    std = np.sqrt(np.maximum(ss / n - mean ** 2, 0.0))
    return {"mean": mean.tolist(), "std": np.maximum(std, 1e-6).tolist()}


class Bank:
    """One teacher's split on the device: states without goal fields (normalized), actions, success."""

    def __init__(self, path, device, stats):
        d = np.load(path)
        mean = np.asarray(stats["mean"], np.float32)
        std = np.asarray(stats["std"], np.float32)
        self.states = torch.as_tensor((d["obs"][..., list(STATE_COLS)] - mean) / std, device=device)
        self.actions = torch.as_tensor(d["actions"], device=device)    # already in [-1, 1]; not renormalized
        self.goal_xy = d["goal_xy"]
        self.goal_quadrant = d["goal_quadrant"]
        self.success_np = (d["first_success_step"] > 0) if "first_success_step" in d else d["success_once"]
        self.success = torch.as_tensor(self.success_np, device=device)
        self.n_good = self.success.sum(1)
        self.G, self.E, self.T = self.states.shape[:3]
        self.device = device

    def gather(self, g, sup, qe, qt, ts):
        """g [B], sup [B,k], qe [B], qt [B] (long tensors on device), ts [L] -> support/query tensors."""
        B, k = sup.shape
        L = len(ts)
        if k:
            gi = g[:, None, None].expand(B, k, L)
            ei = sup[:, :, None].expand(B, k, L)
            ti = ts[None, None, :].expand(B, k, L)
            ss = self.states[gi, ei, ti].reshape(B, k * L, -1)
            sa = self.actions[gi, ei, ti].reshape(B, k * L, -1)
        else:
            ss = self.states.new_zeros(B, 0, self.states.shape[-1])
            sa = self.actions.new_zeros(B, 0, self.actions.shape[-1])
        return ss, sa, self.states[g, qe, qt], self.actions[g, qe, qt]


def sample_prompts(bank, B, k, gen, ts):
    """Support: k distinct successful episodes of a random goal; query: a different episode, any step."""
    dev = bank.device
    eligible = torch.nonzero((bank.n_good >= k) & (bank.E > k)).squeeze(1)
    g = eligible[torch.randint(len(eligible), (B,), device=dev, generator=gen)]
    keys = torch.rand(B, bank.E, device=dev, generator=gen)
    keys = torch.where(bank.success[g], keys, keys + 2.0)            # successes sort first, in random order
    sup = keys.argsort(1)[:, :k]
    qkeys = torch.rand(B, bank.E, device=dev, generator=gen)
    if k:
        qkeys = qkeys.scatter(1, sup, 2.0)                          # never the support episodes
    qe = qkeys.argmin(1)
    qt = torch.randint(bank.T, (B,), device=dev, generator=gen)
    return bank.gather(g, sup, qe, qt, ts)


def eval_support_order(bank, n_support_eps, seed):
    """Per goal, a fixed order of episodes < n_support_eps: successful first (random order), then failures."""
    rng = np.random.default_rng(seed)
    order = []
    for g in range(bank.G):
        good = [e for e in rng.permutation(n_support_eps) if bank.success_np[g, e]]
        bad = [e for e in rng.permutation(n_support_eps) if not bank.success_np[g, e]]
        order.append(good + bad)
    return order


def wrong_goal_map(G):
    """Each goal's wrong-goal partner: a different goal of the same split (shift by G // 2)."""
    assert G >= 2, "wrong-goal context needs at least 2 goals in the split"
    return (np.arange(G) + max(1, G // 2)) % G


def context_for_goals(bank, goals, order, k, ts):
    """Support tensors [len(goals), k*L, .] from the first k episodes of each goal's order."""
    dev = bank.device
    sup = torch.as_tensor(np.array([order[g][:k] for g in goals], np.int64).reshape(len(goals), k), device=dev)
    gg = torch.as_tensor(np.asarray(goals, np.int64), device=dev)
    zero = torch.zeros(len(goals), dtype=torch.long, device=dev)
    ss, sa, _, _ = bank.gather(gg, sup, zero, zero, ts)
    return ss, sa


def failed_demo_fraction(bank, order, goals, k):
    """Fraction of context demos that are unsuccessful (only when a goal has fewer than k successes)."""
    if not k:
        return 0.0
    return float(np.mean([[not bank.success_np[g, e] for e in order[g][:k]] for g in goals]))


@torch.no_grad()
def offline_action_error(model, bank, ks, ts, n_support_eps, query_stride, amp, seed=0, chunk=1024):
    """Query-action MSE. Context: first k of each goal's support order (episodes < n_support_eps).
    Queries: every query_stride-th step of episodes >= n_support_eps. All goals batched together."""
    order = eval_support_order(bank, n_support_eps, seed)
    wrong = wrong_goal_map(bank.G)
    goals = list(range(bank.G))
    qsteps = torch.arange(0, bank.T, query_stride, device=bank.device)
    gg = torch.as_tensor(goals, device=bank.device)
    qs = bank.states[gg][:, n_support_eps:][:, :, qsteps].reshape(len(goals), -1, bank.states.shape[-1])
    qa = bank.actions[gg][:, n_support_eps:][:, :, qsteps].reshape(len(goals), -1, ACT_DIM)
    Q = qs.shape[1]
    owner = torch.arange(len(goals), device=bank.device).repeat_interleave(Q)
    qs, qa = qs.reshape(-1, qs.shape[-1]), qa.reshape(-1, ACT_DIM)
    res = {}
    for k in ks:
        for cond in (("correct", "wrong") if k else ("none",)):
            src = goals if cond != "wrong" else [int(wrong[g]) for g in goals]
            ss, sa = context_for_goals(bank, src, order, k, ts)
            se = 0.0
            for i in range(0, len(qs), chunk):
                o = owner[i:i + chunk]
                with autocast(bank.device, amp):
                    p = model(ss[o], sa[o], qs[i:i + chunk])[:, 0]
                se += (p.float() - qa[i:i + chunk]).pow(2).sum().item()
            res[f"{cond}_k{k}"] = {"mse": se / qa.numel(), "goals": len(goals), "queries": int(len(qs))}
    return res


# ======================================================================================
# train
# ======================================================================================

def cmd_train(args):
    torch.manual_seed(args.seed)
    dev = torch.device(args.device)
    amp = args.amp and dev.type == "cuda"
    data, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stats = compute_stats([data / f"train_{t}.npz" for t in args.teachers])
    train = {t: Bank(data / f"train_{t}.npz", dev, stats) for t in args.teachers}
    val = {t: Bank(data / f"val_{t}.npz", dev, stats) for t in args.teachers}
    ts = snippet_steps(T_EP, args.stride, dev)
    assert 2 * max(args.ks) * len(ts) + 1 <= 1024, "context does not fit in 1024 tokens"
    model = ICLPolicy(len(STATE_COLS), ACT_DIM).to(dev)
    total, trainable = count_params(model)
    print(f"params total {total:,} trainable {trainable:,}  teachers {args.teachers}  amp {amp}", flush=True)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    gen = torch.Generator(device=dev); gen.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    step, history, best = 0, [], None
    if args.resume:
        ck = torch.load(args.resume, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["optimizer"]); scaler.load_state_dict(ck["scaler"])
        step, history, best = ck["step"], ck["history"], ck["best"]
        gen.manual_seed(args.seed + step); rng = np.random.default_rng(args.seed + step)
        print(f"resumed at step {step} (model + optimizer + scaler)", flush=True)
    import transformers
    config = {k: v for k, v in vars(args).items() if k != "func"} | {
        "state_cols": list(STATE_COLS), "state_fields": STATE_FIELDS, "removed_goal_cols": list(GOAL_COLS),
        "action": "pd_joint_delta_pos, 7-d, already in [-1, 1]; not renormalized; clipped at execution",
        "pairs_per_demo": len(ts), "params_total": total, "params_trainable": trainable,
        "torch": torch.__version__, "transformers": transformers.__version__,
        "data_meta": {f"{sp}_{t}": json.loads((data / f"{sp}_{t}.json").read_text())
                      for t in args.teachers for sp in ("train", "val") if (data / f"{sp}_{t}.json").exists()}}
    (out / "config.json").write_text(json.dumps(config, indent=2))
    (out / "state_stats.json").write_text(json.dumps(stats))

    def save(path, with_opt):
        blob = {"model": model.state_dict(), "step": step, "config": config, "stats": stats,
                "history": history, "best": best}
        if with_opt:
            blob |= {"optimizer": opt.state_dict(), "scaler": scaler.state_dict()}
        torch.save(blob, path)

    def validate():
        model.eval()
        v = {t: offline_action_error(model, val[t], args.ks, ts, args.n_support_eps, args.val_query_stride, amp)
             for t in args.teachers}
        model.train()
        score = float(np.mean([v[t]["none_k0" if k == 0 else f"correct_k{k}"]["mse"]
                               for t in args.teachers for k in args.select_ks]))
        return v, score

    teachers = list(args.teachers)
    start_step = step

    def lr_at(it):   # Nathan's schedule when --warmup/--lr-min-frac are set; constant otherwise
        if it < args.warmup:
            return args.lr * (it + 1) / args.warmup
        if args.lr_min_frac >= 1.0:
            return args.lr
        prog = min((it - args.warmup) / max(1, args.steps - args.warmup), 1.0)
        return args.lr * (args.lr_min_frac + (1 - args.lr_min_frac) * 0.5 * (1 + np.cos(np.pi * prog)))

    t0 = last_log = time.time()
    loss_sum, loss_n = torch.zeros((), device=dev), 0
    model.train()
    while step < args.steps:
        for group in opt.param_groups:
            group["lr"] = lr_at(step)
        k = int(rng.choice(args.ks))
        # teacher per example, uniform over teachers (balanced mixture regardless of dataset size)
        counts = np.bincount(rng.integers(len(teachers), size=args.batch), minlength=len(teachers))
        parts = [sample_prompts(train[t], int(c), k, gen, ts) for t, c in zip(teachers, counts) if c]
        ss, sa, qs, qa = (torch.cat(x) for x in zip(*parts))
        with autocast(dev, amp):
            pred = model(ss, sa, qs)[:, 0]
        loss = nn.functional.mse_loss(pred.float(), qa)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        scaler.step(opt)
        scaler.update()
        step += 1
        loss_sum += loss.detach(); loss_n += 1
        if time.time() - last_log > 60 or step == args.steps:
            rate = (step - start_step) / (time.time() - t0)
            print(f"step {step}  loss {(loss_sum / loss_n).item():.4f}  lr {opt.param_groups[0]['lr']:.2e}  "
                  f"{rate:.1f} it/s  (ETA {(args.steps - step) / max(rate, 1e-9) / 60:.0f} min)", flush=True)
            last_log = time.time()
        if step % args.eval_every == 0 or step == args.steps:
            tv = time.time()
            v, score = validate()
            history.append({"step": step, "train_loss": (loss_sum / max(loss_n, 1)).item(), "val_select_mse": score,
                            **{f"{t}/{c}": r["mse"] for t in teachers for c, r in v[t].items()}})
            loss_sum, loss_n = torch.zeros((), device=dev), 0
            for t in teachers:
                print(f"[val {t}] step {step}  " + "  ".join(f"{c} {r['mse']:.4f}" for c, r in v[t].items()),
                      flush=True)
            print(f"[val] step {step}  select {score:.4f}  ({time.time() - tv:.0f}s)", flush=True)
            if best is None or score < best["val_select_mse"]:
                best = {"step": step, "val_select_mse": score}
                save(out / "best.pt", with_opt=False)
            save(out / "last.pt", with_opt=True)
            (out / "history.json").write_text(json.dumps(history, indent=2))
        if args.max_minutes and time.time() - t0 > 60 * args.max_minutes:
            print(f"time limit reached at step {step}", flush=True)
            save(out / "last.pt", with_opt=True)
            break
    print("best:", best, flush=True)


# ======================================================================================
# eval
# ======================================================================================

def load_learner(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    model = ICLPolicy(len(STATE_COLS), ACT_DIM).to(device)
    model.load_state_dict(ck["model"])
    return model.eval(), ck


def summarize(r, quads):
    s = {m: r[m].float().mean().item() for m in ("success_once", "success_at_end", "final_overlap", "max_overlap")}
    s["episodes"] = int(len(r["success_once"]))
    for q in sorted(set(quads.tolist())):
        s[f"Q{q}_success_once"] = r["success_once"][quads == q].float().mean().item()
    return s


def cmd_eval(args):
    dev = torch.device(args.device)
    amp = args.amp and dev.type == "cuda"
    model, ck = load_learner(args.learner, dev)
    cfg = ck["config"]
    assert list(cfg["state_cols"]) == list(STATE_COLS), "learner was trained with other state columns (PUSHT_ICL_KEEP_GOAL)"
    nsup, ks = cfg["n_support_eps"], args.ks
    ts = snippet_steps(T_EP, cfg["stride"], dev)
    env = make_env(args.num_envs, sim_backend=args.sim_backend)
    mean = torch.tensor(ck["stats"]["mean"], device=dev)
    std = torch.tensor(ck["stats"]["std"], device=dev)
    sc = torch.tensor(STATE_COLS, device=dev)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results = {"learner": str(args.learner), "learner_step": ck["step"], "trained_on": cfg["teachers"],
               "stride": cfg["stride"], "n_support_eps": nsup, "starts_per_goal": args.starts, "teachers": {}}

    def learner_policy(ss, sa):
        def act(obs, j):
            q = (obs.to(dev)[:, sc] - mean) / std
            with torch.no_grad(), autocast(dev, amp):
                return model(ss[j.to(dev)], sa[j.to(dev)], q)[:, 0].float().to(obs.device)
        return act

    for spec in args.teachers:
        name, kind, path = parse_teacher(spec)
        teacher = load_teacher(kind, path, env.unwrapped.device)
        results["teachers"][name] = {}
        for split in args.splits:
            bank = Bank(Path(args.data) / f"{split}_{name}.npz", dev, ck["stats"])
            order = eval_support_order(bank, nsup, seed=0)
            wrong = wrong_goal_map(bank.G)
            offline = offline_action_error(model, bank, ks, ts, nsup, args.query_stride, amp)
            goals = list(range(min(bank.G, args.goals or bank.G)))
            job_goal_idx = np.repeat(goals, args.starts)
            job_goals = torch.as_tensor(bank.goal_xy[job_goal_idx])
            quads = torch.as_tensor(bank.goal_quadrant[job_goal_idx])
            seed = SPLITS[split]["eval_seed"]                        # same starts for every teacher/condition
            rows = {}
            ref = run_jobs(env, job_goals, lambda o, j: teacher.act(o), seed)
            rows["expert_true_goal"] = summarize(ref, quads)
            for k in ks:
                for cond in (("correct", "wrong") if k else ("none",)):
                    src = job_goal_idx if cond != "wrong" else wrong[job_goal_idx]
                    ss, sa = context_for_goals(bank, src, order, k, ts)
                    r = run_jobs(env, job_goals, learner_policy(ss, sa), seed)
                    assert torch.allclose(r["obs0"], ref["obs0"], atol=1e-4), "starts differ between conditions"
                    s = rows[f"{cond}_k{k}"] = summarize(r, quads)
                    s["gap_to_expert_success_once"] = rows["expert_true_goal"]["success_once"] - s["success_once"]
                    print(f"[{name}] {split:>8} {cond:>7} k={k}  success {s['success_once']:.1%} "
                          f"(at end {s['success_at_end']:.1%})  overlap {s['final_overlap']:.2f}  "
                          f"action MSE {offline[f'{cond}_k{k}']['mse']:.4f}", flush=True)
            print(f"[{name}] {split:>8}  expert (true goal)  success {rows['expert_true_goal']['success_once']:.1%}",
                  flush=True)
            results["teachers"][name][split] = {
                "goals_evaluated": len(goals), "closed_loop": rows, "action_mse": offline,
                "failed_demo_fraction": {f"k{k}": failed_demo_fraction(bank, order, goals, k) for k in ks}}
            (out / "eval_results.json").write_text(json.dumps(results, indent=2))


# ======================================================================================

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    c = sub.add_parser("collect")
    c.add_argument("--teacher", required=True, help="name=kind:path")
    c.add_argument("--out", required=True)
    c.add_argument("--splits", nargs="+", default=list(SPLITS))
    c.add_argument("--episodes", type=int, default=10, help="episodes per goal")
    c.add_argument("--goals", type=int, default=0, help="goals per split (0 = the split's default; tests)")
    c.add_argument("--overwrite", action="store_true")
    c.add_argument("--num-envs", type=int, default=1024)
    c.add_argument("--sim-backend", default="physx_cuda")
    c.set_defaults(func=cmd_collect)

    t = sub.add_parser("train")
    t.add_argument("--data", required=True)
    t.add_argument("--teachers", nargs="+", required=True, help="teacher names: --data/train_<name>.npz")
    t.add_argument("--out", required=True)
    t.add_argument("--steps", type=int, default=50_000)
    t.add_argument("--batch", type=int, default=64)
    t.add_argument("--lr", type=float, default=1e-4)
    t.add_argument("--grad-clip", type=float, default=1.0)
    t.add_argument("--stride", type=int, default=4, help="keep every stride-th step of a demo")
    t.add_argument("--ks", type=int, nargs="+", default=[0, 1, 2, 4, 8], help="demos per prompt")
    t.add_argument("--select-ks", type=int, nargs="+", default=[1, 2, 4, 8])
    t.add_argument("--n-support-eps", type=int, default=8, help="eval: support pool = episodes < this")
    t.add_argument("--warmup", type=int, default=0, help="linear warmup steps (Nathan: 1000)")
    t.add_argument("--lr-min-frac", type=float, default=1.0, help="cosine decay to this fraction (Nathan: 0.1)")
    t.add_argument("--val-query-stride", type=int, default=10)
    t.add_argument("--eval-every", type=int, default=2000)
    t.add_argument("--max-minutes", type=float, default=0)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--amp", type=int, default=1, help="fp16 autocast + grad scaling on CUDA")
    t.add_argument("--resume", default=None)
    t.add_argument("--device", default=dev)
    t.set_defaults(func=cmd_train)

    e = sub.add_parser("eval")
    e.add_argument("--learner", required=True)
    e.add_argument("--teachers", nargs="+", required=True, help="name=kind:path (data: <split>_<name>.npz)")
    e.add_argument("--data", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--splits", nargs="+", default=["val", "test_in", "test_q4"])
    e.add_argument("--goals", type=int, default=0, help="evaluate the first n goals of each split (0 = all)")
    e.add_argument("--ks", type=int, nargs="+", default=[0, 1, 2, 4, 8])
    e.add_argument("--starts", type=int, default=4, help="rollout starts per goal")
    e.add_argument("--query-stride", type=int, default=5, help="offline action error: every n-th query step")
    e.add_argument("--num-envs", type=int, default=512)
    e.add_argument("--sim-backend", default="physx_cuda")
    e.add_argument("--amp", type=int, default=1)
    e.add_argument("--device", default=dev)
    e.set_defaults(func=cmd_eval)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()

"""BC teacher from Izat's scripted MuJoCo Push-T demonstrations (15 s, 750 steps at 50 Hz).

Subcommands:
  pack   collect.py / collect_noisy.py folders (one .npz per episode) -> one transition file per split
  train  MLP behaviour cloning (run 4 recipe: 2 x 256 ReLU, tanh output, MSE, Adam 3e-4 cosine, batch 1024), with
         optional trimming after first success, action history inputs and action chunks
  eval   closed-loop rollouts in Izat's PushT env, per quadrant, in parallel CPU workers

Observation = Izat's state observation: env.state() (41: qpos, qvel, act) + env.goal_obs() (2), i.e. exactly what
PushT(modality="state") returns. Actions are the script's 7 normalized commands in [-1, 1].

Run 2 options (defaults reproduce run 1):
  --trim-margin M   train only on steps up to first success + M (run 1: -1 = keep all 750 steps)
  --history K       also input the K previously executed actions, most recent first (zeros before the episode start)
  --chunk H         predict the next H actions; at test time execute the first --execute E, then predict again

Run 3 (DART data from collect_noisy.py): --selection all keeps noisy episodes that failed (their clean labels still
show how to recover); --val-selection success_end keeps validation on the clean successful episodes, as in run 2.
Episodes that never reach success keep all their steps when trimming.
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

OBS_DIM, ACT_DIM = 43, 7


# ----------------------------------------------------------------------------------------------------------------- pack
def pack(args):
    files = []
    for folder in args.folders:
        files += sorted(Path(folder).glob("q*-*.npz"))
    if not files:
        raise SystemExit("no q*-*.npz episode files found")
    obs, act, exe, ovl, ep_ids, steps = [], [], [], [], [], []
    meta = {k: [] for k in ("quadrant", "seed", "success_end", "success_once", "peak_overlap", "goal_obs", "source",
                            "noise_std")}
    manifests = {}
    for e, path in enumerate(files):
        folder = path.parent
        if folder not in manifests:
            rows = json.loads((folder / "manifest.json").read_text())["episodes"]
            manifests[folder] = {(r["quadrant"], i): r for q in (1, 2, 3, 4)
                                 for i, r in enumerate([r for r in rows if r["quadrant"] == q])}
        q, index = int(path.stem[1]), int(path.stem.split("-")[1])
        row = manifests[folder][(q, index)]
        with np.load(path) as d:
            assert bool(d["success_end"]) == row["success_end"], path
            n = len(d["action"])
            obs.append(np.column_stack((d["state"], np.broadcast_to(d["goal"], (n, 2)))).astype(np.float32))
            a = np.clip(d["action"], -1, 1).astype(np.float32)
            act.append(a)
            exe.append(np.clip(d["executed"], -1, 1).astype(np.float32) if "executed" in d.files else a)
            ovl.append(d["overlap"].astype(np.float16))
            ep_ids.append(np.full(n, e, np.int32))
            steps.append(np.arange(n, dtype=np.int16))
            meta["goal_obs"].append(d["goal"].astype(np.float32))
            meta["noise_std"].append(float(d["noise_std"]) if "noise_std" in d.files else 0.0)
        for k in ("quadrant", "seed", "success_end", "success_once", "peak_overlap"):
            meta[k].append(row[k])
        meta["source"].append(f"{folder.name}/{path.name}")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, obs=np.concatenate(obs), actions=np.concatenate(act), executed=np.concatenate(exe),
                        overlap=np.concatenate(ovl), episode_ids=np.concatenate(ep_ids), steps=np.concatenate(steps),
                        ep_quadrant=np.array(meta["quadrant"], np.int8), ep_seed=np.array(meta["seed"], np.int64),
                        ep_success_end=np.array(meta["success_end"]), ep_success_once=np.array(meta["success_once"]),
                        ep_peak_overlap=np.array(meta["peak_overlap"], np.float32),
                        ep_noise_std=np.array(meta["noise_std"], np.float32),
                        ep_goal_obs=np.stack(meta["goal_obs"]), ep_source=np.array(meta["source"]))
    se = np.array(meta["success_end"])
    print(f"packed {len(files)} episodes ({se.sum()} success_end), {sum(len(a) for a in act)} transitions -> {out} "
          f"({out.stat().st_size / 1e6:.0f} MB)")


# ---------------------------------------------------------------------------------------------------------------- model
def make_model(hidden, in_dim=OBS_DIM, out_dim=ACT_DIM):
    import torch
    from torch import nn

    class Policy(nn.Module):
        def __init__(self):
            super().__init__()
            layers, width = [], in_dim
            for h in hidden:
                layers += [nn.Linear(width, h), nn.ReLU()]
                width = h
            self.net = nn.Sequential(*layers, nn.Linear(width, out_dim), nn.Tanh())
            self.register_buffer("mean", torch.zeros(in_dim))
            self.register_buffer("std", torch.ones(in_dim))

        def forward(self, x):
            return self.net((x - self.mean) / self.std)

    return Policy()


def model_from_checkpoint(ck):
    k, h = ck.get("history", 0), ck.get("chunk", 1)
    model = make_model(ck["hidden"], OBS_DIM + ACT_DIM * k, ACT_DIM * h)
    model.load_state_dict(ck["model"])
    return model.eval()


class Split:
    """Transitions of one split with episode bounds, for history and chunk lookups on the training device."""

    def __init__(self, path, selection, trim_margin, dev):
        import torch
        d = np.load(path)
        ep = d["episode_ids"]
        keep_ep = np.ones(len(d["ep_success_end"]), bool) if selection == "all" else d[f"ep_{selection}"].astype(bool)
        n = len(ep)
        starts = np.r_[0, np.flatnonzero(np.diff(ep)) + 1]
        ends = np.r_[starts[1:], n]
        start_of = np.repeat(starts, ends - starts)
        end_of = np.repeat(ends, ends - starts)
        step = np.arange(n) - start_of
        keep = keep_ep[ep]
        self.first_success = np.full(len(starts), -1)
        if trim_margin >= 0:
            ov = d["overlap"].astype(np.float32)
            limit = np.empty(n, np.int64)
            for s, e in zip(starts, ends):
                hit = np.flatnonzero(ov[s:e] >= .90)
                fs = int(hit[0]) if len(hit) else e - s
                self.first_success[ep[s]] = fs
                limit[s:e] = fs + trim_margin
            keep &= step <= limit
        self.episodes, self.keep_count = int(keep_ep.sum()), int(keep.sum())
        self.total_count = int(keep_ep[ep].sum())
        t = lambda a, dt=None: torch.as_tensor(a, dtype=dt, device=dev)  # noqa: E731
        self.obs, self.act = t(d["obs"]), t(d["actions"])
        self.exe = t(d["executed"] if "executed" in d.files else d["actions"])
        self.start, self.end = t(start_of, torch.long), t(end_of, torch.long)
        self.idx = t(np.flatnonzero(keep), torch.long)

    def features(self, i, history):
        import torch
        parts = [self.obs[i]]
        for j in range(1, history + 1):
            src = i - j
            valid = (src >= self.start[i]).unsqueeze(1)
            parts.append(torch.where(valid, self.exe[src.clamp_min(0)], torch.zeros_like(self.exe[i])))
        return torch.cat(parts, 1)

    def targets(self, i, chunk):
        import torch
        return torch.cat([self.act[torch.minimum(i + h, self.end[i] - 1)] for h in range(chunk)], 1)


# ---------------------------------------------------------------------------------------------------------------- train
def train(args):
    import torch
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tr = Split(args.train, args.selection, args.trim_margin, dev)
    va = Split(args.val, args.val_selection or args.selection, args.trim_margin, dev)
    print(f"train: {tr.episodes} episodes, {tr.keep_count} of {tr.total_count} transitions kept "
          f"(trim margin {args.trim_margin}) | val: {va.episodes} episodes, {va.keep_count} transitions | "
          f"history {args.history}, chunk {args.chunk} (execute {args.execute}) | {dev}", flush=True)
    hidden = [int(h) for h in args.hidden.split(",")]
    in_dim, out_dim = OBS_DIM + ACT_DIM * args.history, ACT_DIM * args.chunk
    model = make_model(hidden, in_dim, out_dim).to(dev)
    sample = tr.idx[torch.randperm(len(tr.idx), device=dev)[:200_000]]
    feats = tr.features(sample, args.history)
    model.mean.copy_(feats.mean(0))
    model.std.copy_(feats.std(0).clamp_min(args.std_floor))
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: 0.5 * (1 + math.cos(math.pi * min(i, args.iters) / args.iters)))
    config = dict(vars(args), hidden=hidden, train_episodes=tr.episodes, train_transitions=tr.keep_count,
                  val_episodes=va.episodes, val_transitions=va.keep_count)
    (out / "config.json").write_text(json.dumps(config, indent=2))

    def val_mse():
        model.eval()
        first = full = 0.0
        with torch.no_grad():
            for s in range(0, len(va.idx), 65536):
                i = va.idx[s:s + 65536]
                err = (model(va.features(i, args.history)) - va.targets(i, args.chunk)) ** 2
                first += err[:, :ACT_DIM].sum().item()
                full += err.sum().item()
        model.train()
        return first / (len(va.idx) * ACT_DIM), full / (len(va.idx) * out_dim)

    def save(name, it, mse):
        torch.save(dict(model=model.state_dict(), hidden=hidden, history=args.history, chunk=args.chunk,
                        execute=args.execute, iteration=it, val_mse=mse, config=config), out / name)

    best, history, t0, running = float("inf"), [], time.time(), 0.0
    for it in range(1, args.iters + 1):
        i = tr.idx[torch.randint(0, len(tr.idx), (args.batch,), device=dev)]
        loss = ((model(tr.features(i, args.history)) - tr.targets(i, args.chunk)) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        running += loss.item() if it % 100 == 0 else 0.0
        if it % args.eval_every == 0 or it == args.iters:
            first, full = val_mse()
            history.append(dict(iteration=it, val_mse=first, val_mse_chunk=full,
                                train_mse=running / (args.eval_every / 100)))
            running = 0.0
            if first < best:
                best = first
                save("best.pt", it, first)
            save("last.pt", it, first)
            (out / "history.json").write_text(json.dumps(history, indent=2))
            print(f"iter {it:>7} | train MSE {history[-1]['train_mse']:.5f} | val MSE (next action) {first:.5f} | "
                  f"chunk {full:.5f} | best {best:.5f} | {time.time() - t0:.0f} s", flush=True)


# ----------------------------------------------------------------------------------------------------------------- eval
def _worker(job):
    """Run a list of (quadrant, seed) episodes with one policy; returns per-episode rows."""
    env_dir, policy_kind, checkpoint, execute, episodes = job
    sys.path.insert(0, env_dir)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from env import PushT  # Izat's env.py
    if policy_kind == "bc":
        import torch
        torch.set_num_threads(1)
        ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
        model = model_from_checkpoint(ck)
        k, h = ck.get("history", 0), ck.get("chunk", 1)
        e = execute or ck.get("execute", 1) or 1
    else:
        from scripted import FeedbackPushT  # Izat's scripted teacher, as a reference on the same starts
    env = PushT(modality="state")
    rows = []
    try:
        for q, seed in episodes:
            env.quadrants = (q,)
            obs, info = env.reset(seed=seed)
            oracle = FeedbackPushT(env, seed + 1) if policy_kind == "script" else None
            prev = np.zeros((max(k, 1) if oracle is None else 1, ACT_DIM), np.float32)
            queue = []
            peak, done, info = 0.0, False, {"success": False, "overlap": 0.0}
            while not done:
                if oracle is not None:
                    action = oracle.act(obs, env.get_reset_info())
                else:
                    if not queue:
                        x = np.concatenate([obs.astype(np.float32)] + ([prev[:k].reshape(-1)] if k else []))
                        with torch.inference_mode():
                            chunk = model(torch.from_numpy(x[None]))[0].numpy().reshape(h, ACT_DIM)
                        queue = list(chunk[:min(e, h)])
                    action = queue.pop(0)
                action = np.clip(action, -1, 1).astype(np.float32)
                if oracle is None and k:
                    prev = np.roll(prev, 1, axis=0)
                    prev[0] = action
                obs, _, term, trunc, info = env.step(action)
                peak = max(peak, info["overlap"])
                done = term or trunc
            rows.append(dict(quadrant=q, seed=seed, success_once=bool(peak >= .90), success_end=bool(info["success"]),
                             peak_overlap=float(peak), final_overlap=float(info["overlap"])))
    finally:
        env.close()
    return rows


def evaluate(args):
    from multiprocessing import get_context
    episodes = [(q, args.seed + 10000 * q + i) for q in (1, 2, 3, 4) for i in range(args.per_quadrant)]
    workers = max(1, min(args.workers or os.cpu_count() or 1, len(episodes)))
    jobs = [(str(Path(args.env_dir).resolve()), args.policy, args.checkpoint, args.execute, episodes[k::workers])
            for k in range(workers)]
    t0 = time.time()
    with get_context("spawn").Pool(workers) as pool:
        rows = [r for part in pool.map(_worker, jobs) for r in part]
    rows.sort(key=lambda r: (r["quadrant"], r["seed"]))
    summary = dict(policy=args.policy, checkpoint=args.checkpoint, execute=args.execute, seed_base=args.seed,
                   per_quadrant=args.per_quadrant, horizon_steps=750, control_hz=50,
                   seconds=round(time.time() - t0, 1), quadrants={})
    for q in (1, 2, 3, 4):
        r = [x for x in rows if x["quadrant"] == q]
        summary["quadrants"][q] = dict(episodes=len(r), success_end=sum(x["success_end"] for x in r),
                                       success_once=sum(x["success_once"] for x in r),
                                       mean_final_overlap=round(float(np.mean([x["final_overlap"] for x in r])), 3))
    summary["overall"] = dict(episodes=len(rows), success_end=sum(x["success_end"] for x in rows),
                              success_once=sum(x["success_once"] for x in rows),
                              mean_final_overlap=round(float(np.mean([x["final_overlap"] for x in rows])), 3))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(summary=summary, episodes=rows), indent=2))
    o = summary["overall"]
    print(f"{args.policy}: success at end {o['success_end']}/{o['episodes']}, reached {o['success_once']}/{o['episodes']}, "
          f"mean final overlap {o['mean_final_overlap']:.3f} ({summary['seconds']:.0f} s, {workers} workers)")
    for q, s in summary["quadrants"].items():
        print(f"  Q{q}: end {s['success_end']}/{s['episodes']}, reached {s['success_once']}/{s['episodes']}, "
              f"final overlap {s['mean_final_overlap']:.3f}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("pack")
    a.add_argument("folders", nargs="+", help="collect.py / collect_noisy.py output folders")
    a.add_argument("--out", required=True)
    a = sub.add_parser("train")
    a.add_argument("--train", required=True)
    a.add_argument("--val", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--selection", choices=("success_end", "success_once", "all"), default="success_end")
    a.add_argument("--val-selection", choices=("success_end", "success_once", "all"), default=None,
                   help="episodes used for validation MSE (default: same as --selection)")
    a.add_argument("--trim-margin", type=int, default=-1, help="keep steps <= first success + this; -1 keeps all")
    a.add_argument("--history", type=int, default=0, help="number of previous executed actions as input")
    a.add_argument("--chunk", type=int, default=1, help="number of future actions predicted")
    a.add_argument("--execute", type=int, default=1, help="actions executed per prediction at test time")
    a.add_argument("--hidden", default="256,256")
    a.add_argument("--iters", type=int, default=200_000)
    a.add_argument("--batch", type=int, default=1024)
    a.add_argument("--lr", type=float, default=3e-4)
    a.add_argument("--std-floor", type=float, default=1e-2)
    a.add_argument("--eval-every", type=int, default=5000)
    a.add_argument("--seed", type=int, default=0)
    a = sub.add_parser("eval")
    a.add_argument("--policy", choices=("bc", "script"), default="bc")
    a.add_argument("--checkpoint")
    a.add_argument("--execute", type=int, default=0, help="override the checkpoint's actions per prediction")
    a.add_argument("--env-dir", required=True, help="folder with Izat's env.py (and scripted.py for --policy script)")
    a.add_argument("--out", required=True)
    a.add_argument("--seed", type=int, default=1111000, help="Izat's four-teacher test seeds: base + 10000*q + i")
    a.add_argument("--per-quadrant", type=int, default=25)
    a.add_argument("--workers", type=int, default=0, help="0 = all CPUs")
    args = p.parse_args()
    if args.cmd == "eval" and args.policy == "bc" and not args.checkpoint:
        p.error("--checkpoint is required for --policy bc")
    if args.cmd == "train" and not 1 <= args.execute <= args.chunk:
        p.error("--execute must be between 1 and --chunk")
    {"pack": pack, "train": train, "eval": evaluate}[args.cmd](args)


if __name__ == "__main__":
    main()

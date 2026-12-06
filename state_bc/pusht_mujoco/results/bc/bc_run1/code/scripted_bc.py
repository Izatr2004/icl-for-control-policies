"""BC teacher from Izat's scripted MuJoCo Push-T demonstrations (15 s, 750 steps at 50 Hz).

Subcommands:
  pack   collect.py folders (one .npz per episode) -> one transition file per split
  train  MLP behaviour cloning (run 4 recipe: 2 x 256 ReLU, tanh output, MSE, Adam 3e-4 cosine, batch 1024)
  eval   closed-loop rollouts in Izat's PushT env, per quadrant, in parallel CPU workers

Observation = Izat's state observation: env.state() (41: qpos, qvel, act) + env.goal_obs() (2), i.e. exactly what
PushT(modality="state") returns. Actions are the script's 7 normalized commands in [-1, 1].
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
CENTER = np.array([.44, 0.])  # Izat's env.py CENTER; goal_obs = (goal_xy - CENTER) * 5


# ----------------------------------------------------------------------------------------------------------------- pack
def pack(args):
    files = []
    for folder in args.folders:
        files += sorted(Path(folder).glob("q*-*.npz"))
    if not files:
        raise SystemExit("no q*-*.npz episode files found")
    obs, act, ep_ids, steps = [], [], [], []
    meta = {k: [] for k in ("quadrant", "seed", "success_end", "success_once", "peak_overlap", "goal_obs", "source")}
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
            act.append(np.clip(d["action"], -1, 1).astype(np.float32))
            ep_ids.append(np.full(n, e, np.int32))
            steps.append(np.arange(n, dtype=np.int16))
            meta["goal_obs"].append(d["goal"].astype(np.float32))
        for k in ("quadrant", "seed", "success_end", "success_once", "peak_overlap"):
            meta[k].append(row[k])
        meta["source"].append(f"{folder.name}/{path.name}")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, obs=np.concatenate(obs), actions=np.concatenate(act), episode_ids=np.concatenate(ep_ids),
                        steps=np.concatenate(steps), ep_quadrant=np.array(meta["quadrant"], np.int8),
                        ep_seed=np.array(meta["seed"], np.int64), ep_success_end=np.array(meta["success_end"]),
                        ep_success_once=np.array(meta["success_once"]),
                        ep_peak_overlap=np.array(meta["peak_overlap"], np.float32),
                        ep_goal_obs=np.stack(meta["goal_obs"]), ep_source=np.array(meta["source"]))
    se = np.array(meta["success_end"])
    print(f"packed {len(files)} episodes ({se.sum()} success_end), {sum(len(a) for a in act)} transitions -> {out} "
          f"({out.stat().st_size / 1e6:.0f} MB)")


# ---------------------------------------------------------------------------------------------------------------- model
def make_model(hidden):
    import torch
    from torch import nn

    class Policy(nn.Module):
        def __init__(self):
            super().__init__()
            layers, width = [], OBS_DIM
            for h in hidden:
                layers += [nn.Linear(width, h), nn.ReLU()]
                width = h
            self.net = nn.Sequential(*layers, nn.Linear(width, ACT_DIM), nn.Tanh())
            self.register_buffer("mean", torch.zeros(OBS_DIM))
            self.register_buffer("std", torch.ones(OBS_DIM))

        def forward(self, x):
            return self.net((x - self.mean) / self.std)

    return Policy()


def load_split(path, selection):
    d = np.load(path)
    keep_ep = np.ones(len(d["ep_success_end"]), bool) if selection == "all" else d[f"ep_{selection}"].astype(bool)
    mask = keep_ep[d["episode_ids"]]
    return d["obs"][mask], d["actions"][mask], int(keep_ep.sum()), d


# ---------------------------------------------------------------------------------------------------------------- train
def train(args):
    import torch
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    x_tr, y_tr, n_tr, _ = load_split(args.train, args.selection)
    x_va, y_va, n_va, _ = load_split(args.val, args.selection)
    print(f"train: {n_tr} episodes, {len(x_tr)} transitions | val: {n_va} episodes, {len(x_va)} transitions | {dev}",
          flush=True)
    hidden = [int(h) for h in args.hidden.split(",")]
    model = make_model(hidden).to(dev)
    model.mean.copy_(torch.from_numpy(x_tr.mean(0)))
    model.std.copy_(torch.from_numpy(np.maximum(x_tr.std(0), args.std_floor)))
    xt, yt = torch.from_numpy(x_tr).to(dev), torch.from_numpy(y_tr).to(dev)
    xv, yv = torch.from_numpy(x_va).to(dev), torch.from_numpy(y_va).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: 0.5 * (1 + math.cos(math.pi * min(i, args.iters) / args.iters)))
    config = dict(vars(args), hidden=hidden, train_episodes=n_tr, train_transitions=len(x_tr), val_episodes=n_va)
    (out / "config.json").write_text(json.dumps(config, indent=2))

    def val_mse():
        model.eval()
        with torch.no_grad():
            err = sum(((model(xv[i:i + 65536]) - yv[i:i + 65536]) ** 2).sum().item() for i in range(0, len(xv), 65536))
        model.train()
        return err / (len(xv) * ACT_DIM)

    def save(name, it, mse):
        torch.save(dict(model=model.state_dict(), hidden=hidden, iteration=it, val_mse=mse, config=config), out / name)

    best, history, t0, running = float("inf"), [], time.time(), 0.0
    for it in range(1, args.iters + 1):
        idx = torch.randint(0, len(xt), (args.batch,), device=dev)
        loss = ((model(xt[idx]) - yt[idx]) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        running += loss.item() if it % 100 == 0 else 0.0
        if it % args.eval_every == 0 or it == args.iters:
            mse = val_mse()
            history.append(dict(iteration=it, val_mse=mse, train_mse=running / (args.eval_every / 100)))
            running = 0.0
            if mse < best:
                best = mse
                save("best.pt", it, mse)
            save("last.pt", it, mse)
            (out / "history.json").write_text(json.dumps(history, indent=2))
            print(f"iter {it:>7} | train MSE {history[-1]['train_mse']:.5f} | val MSE {mse:.5f} | best {best:.5f} | "
                  f"{time.time() - t0:.0f} s", flush=True)


# ----------------------------------------------------------------------------------------------------------------- eval
def _worker(job):
    """Run a list of (quadrant, seed) episodes with one policy; returns per-episode rows."""
    env_dir, policy_kind, checkpoint, episodes = job
    sys.path.insert(0, env_dir)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from env import PushT  # Izat's env.py
    if policy_kind == "bc":
        import torch
        torch.set_num_threads(1)
        ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
        model = make_model(ck["hidden"])
        model.load_state_dict(ck["model"])
        model.eval()
    else:
        from scripted import FeedbackPushT  # Izat's scripted teacher, as a reference on the same starts
    env = PushT(modality="state")
    rows = []
    try:
        for q, seed in episodes:
            env.quadrants = (q,)
            obs, info = env.reset(seed=seed)
            oracle = FeedbackPushT(env, seed + 1) if policy_kind == "script" else None
            peak, done, info = 0.0, False, {"success": False, "overlap": 0.0}
            while not done:
                if oracle is not None:
                    action = oracle.act(obs, env.get_reset_info())
                else:
                    with torch.inference_mode():
                        action = model(torch.from_numpy(obs[None].astype(np.float32)))[0].numpy()
                obs, _, term, trunc, info = env.step(np.clip(action, -1, 1).astype(np.float32))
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
    jobs = [(str(Path(args.env_dir).resolve()), args.policy, args.checkpoint, episodes[k::workers]) for k in range(workers)]
    t0 = time.time()
    with get_context("spawn").Pool(workers) as pool:
        rows = [r for part in pool.map(_worker, jobs) for r in part]
    rows.sort(key=lambda r: (r["quadrant"], r["seed"]))
    summary = dict(policy=args.policy, checkpoint=args.checkpoint, seed_base=args.seed, per_quadrant=args.per_quadrant,
                   horizon_steps=750, control_hz=50, seconds=round(time.time() - t0, 1), quadrants={})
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
    a.add_argument("folders", nargs="+", help="collect.py output folders")
    a.add_argument("--out", required=True)
    a = sub.add_parser("train")
    a.add_argument("--train", required=True)
    a.add_argument("--val", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--selection", choices=("success_end", "success_once", "all"), default="success_end")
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
    a.add_argument("--env-dir", required=True, help="folder with Izat's env.py (and scripted.py for --policy script)")
    a.add_argument("--out", required=True)
    a.add_argument("--seed", type=int, default=1111000, help="Izat's four-teacher test seeds: base + 10000*q + i")
    a.add_argument("--per-quadrant", type=int, default=25)
    a.add_argument("--workers", type=int, default=0, help="0 = all CPUs")
    args = p.parse_args()
    if args.cmd == "eval" and args.policy == "bc" and not args.checkpoint:
        p.error("--checkpoint is required for --policy bc")
    {"pack": pack, "train": train, "eval": evaluate}[args.cmd](args)


if __name__ == "__main__":
    main()

"""Generate BC demonstrations with the MPPI expert, in shards that can run on separate Colab accounts and resume.

    python generate_demos.py run   --shard 0 --train-episodes 1024 --val-episodes 64 --out DEMOS_DIR
    python generate_demos.py merge --demos DEMOS_DIR --out DATA_DIR

`run` writes one file per batch of E episodes (DEMOS_DIR/shard{k}/{train,val}/batch{b:04d}.npz + .json). Finished batches
are skipped on restart, so a disconnected Colab session loses at most one batch. Seeds depend only on (split, shard, batch),
so shards never overlap with each other or with the evaluation seeds (1001-4100 validation, 5001-8100 test).

Training batches cycle action noise 0 / 0.1 / 0.2 / 0.3 per batch, as in run 4 (DART-style: the noisy action is executed,
the expert's clean action is the label). Validation batches are noise-free. Goals cover all four quadrants.

`merge` concatenates every shard into the transition-file format of pusht_state_bc.py (obs [N, 31], actions [N, 7],
episode_ids [N], plus a .json sidecar), so `pusht_state_bc.py train --train-data ... --val-data ...` reads it unchanged:
    mppi_train.npz        all training episodes
    mppi_train_near.npz   only training episodes that ended within 1 cm and 10 degrees of the goal
    mppi_val.npz          noise-free validation episodes
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

# MPPI 512 x 12 with pilot 2's fixes plus pilot 3's second fine stage: 47% success-at-end (48% once), median end error
# 0.6 cm / 1 deg (T4, 64 episodes; the same seeds without the second stage gave 33% at end).
DEFAULT_CONFIG = {"rho": 0.18, "w_running": 0.5, "fine_radius": 0.04, "fine_scale": 0.3,
                  "fine2_radius": 0.01, "fine2_scale": 0.1}
NOISE_CYCLE = [0.0, 0.1, 0.2, 0.3]
SEED_BASE = {"train": 20_000, "val": 90_000}
QUAD_ORIGIN = (-0.156, 0.0)
NEAR_CM, NEAR_DEG = 1.0, 10.0
# Validated batch size: every working run (pilots 1-3) used 4,096 simulator copies (8 episodes x 512 samples, or
# 4 x 1,024). The first real generation run used 16 x 512 = 8,192 copies and every episode failed (0% success, T ends
# 9-27 cm off, as if barely pushed); more copies than this are refused unless explicitly allowed.
MAX_VALIDATED_COPIES = 4096
# Health check: once this many noise-free episodes exist in the shard, stop if fewer than this share ever succeeded.
# Pilot 3 reached success 48% of the time; below 10% over 16 episodes means the expert is broken, not unlucky.
HEALTH_MIN_EPISODES, HEALTH_MIN_SUCCESS = 16, 0.10


def quadrant(goal_xy):
    dx, dy = goal_xy[0] - QUAD_ORIGIN[0], goal_xy[1] - QUAD_ORIGIN[1]
    return 1 if dx > 0 and dy > 0 else 2 if dx < 0 < dy else 3 if dx < 0 and dy < 0 else 4


def batch_seed(split, shard, b):
    return SEED_BASE[split] + 1000 * shard + b


def run(args):
    import gymnasium as gym
    import pusht_vargoal  # noqa: F401
    from pusht_vargoal import sample_goals
    from mppi_gpu import MPPIConfig, MPPIExpert

    cfg = MPPIConfig(samples=args.samples, horizon=args.horizon, **{**DEFAULT_CONFIG, **json.loads(args.config)})
    E = args.episodes_per_batch
    if E * cfg.samples > MAX_VALIDATED_COPIES and not args.allow_unvalidated_batch:
        sys.exit(f"{E} episodes x {cfg.samples} samples = {E * cfg.samples} simulator copies, more than the "
                 f"{MAX_VALIDATED_COPIES} validated; at 8,192 every episode failed. Use --episodes-per-batch "
                 f"{MAX_VALIDATED_COPIES // cfg.samples}, or pass --allow-unvalidated-batch to test a larger size.")
    shard_dir = Path(args.out) / f"shard{args.shard}"
    # A shard's batch size and expert settings are fixed at its first run: batch files are indexed by batch number, so
    # resuming with a different batch size would skip or duplicate episodes.
    settings = dict(episodes_per_batch=E, steps=args.steps, config=asdict(cfg))
    settings_path = shard_dir / "settings.json"
    if settings_path.exists():
        saved = json.loads(settings_path.read_text())
        if saved != settings:
            sys.exit(f"shard {args.shard} was started with different settings:\n  saved {saved}\n  now   {settings}\n"
                     f"Use the saved episodes_per_batch, or delete {shard_dir} to start the shard over.")
    # the environment is created after the check (a refused resume fails fast) and the settings are saved only once it
    # exists (a batch size that does not fit in GPU memory is never locked in)
    env = gym.make("PushTVarGoal-v1", obs_mode="state_dict", control_mode="pd_joint_delta_pos",
                   sim_backend=args.sim_backend, num_envs=E * cfg.samples, max_episode_steps=10 ** 9)
    expert = MPPIExpert(env, E, cfg, seed=args.shard)
    if not settings_path.exists():
        shard_dir.mkdir(parents=True, exist_ok=True)
        settings_path.write_text(json.dumps(settings, indent=1))
    def noise_free_episodes():
        eps = []
        for m in sorted(shard_dir.glob("*/batch*.json")):
            eps += [e for e in json.loads(m.read_text())["episodes"] if e["noise_std"] == 0.0]
        return eps

    def health_check():
        if args.steps < 100 or args.no_health_check:
            return
        eps = noise_free_episodes()
        if len(eps) < HEALTH_MIN_EPISODES:
            return
        rate = float(np.mean([e["success_once"] for e in eps]))
        if rate < HEALTH_MIN_SUCCESS:
            env.close()
            sys.exit(f"HEALTH CHECK FAILED: only {rate:.0%} of {len(eps)} noise-free episodes ever reached the goal "
                     f"(pilot 3: 48%); median final error {np.median([e['end_cm'] for e in eps]):.1f} cm. The expert is "
                     f"not working in this setup, so generation stopped. Delete {shard_dir} before rerunning.")

    health_check()                                              # also catches a bad shard on resume
    for split, n_eps in [("val", args.val_episodes), ("train", args.train_episodes)]:
        n_batches = -(-n_eps // E)
        (shard_dir / split).mkdir(parents=True, exist_ok=True)
        for b in range(n_batches):
            path = shard_dir / split / f"batch{b:04d}.npz"
            if path.exists() and path.with_suffix(".json").exists():
                continue
            noise = 0.0 if split == "val" else NOISE_CYCLE[b % len(NOISE_CYCLE)]
            expert.cfg.exec_noise = noise
            seed = batch_seed(split, args.shard, b)
            torch.manual_seed(seed)
            goals = sample_goals(E, (1, 2, 3, 4)).numpy()
            expert.reset(goals, seed=seed)
            t0 = time.time()
            obs_l, act_l, succ_l = [], [], []
            for _ in range(args.steps):
                obs31, act, success = expert.step()
                obs_l.append(obs31.cpu().numpy())
                act_l.append(act.cpu().numpy())
                succ_l.append(success.cpu().numpy())
            e_cm, e_deg = (x.cpu().numpy() for x in expert.leader_errors())
            succ = np.stack(succ_l, 1)
            episodes = [dict(goal=[float(g) for g in goals[e]], quadrant=quadrant(goals[e]), noise_std=noise,
                             success_once=bool(succ[e].any()), success_at_end=bool(succ[e, -1]),
                             end_cm=round(float(e_cm[e]), 2), end_deg=round(float(e_deg[e]), 1)) for e in range(E)]
            meta = dict(split=split, shard=args.shard, batch=b, seed=seed, seconds=round(time.time() - t0, 1),
                        config=asdict(expert.cfg), episodes=episodes)
            tmp = path.with_name(path.stem + ".tmp.npz")
            np.savez_compressed(tmp, obs=np.stack(obs_l, 1).astype(np.float32),
                                actions=np.stack(act_l, 1).astype(np.float32), success=succ)
            tmp.replace(path)                                   # the .json is written last: it marks the batch done
            path.with_suffix(".json").write_text(json.dumps(meta, indent=1))
            print(f"shard {args.shard} {split} batch {b + 1}/{n_batches}  noise {noise:.1f}  "
                  f"at-end {succ[:, -1].mean():.0%}  median end {np.median(e_cm):.1f} cm  {meta['seconds']:.0f} s",
                  flush=True)
            if noise == 0.0:
                health_check()
    env.close()


def merge(args):
    demos, out = Path(args.demos), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report = {}
    for split in ("train", "val"):
        obs, act, eps, batches = [], [], [], []
        for meta_path in sorted(demos.glob(f"shard*/{split}/batch*.json")):
            d = np.load(meta_path.with_suffix(".npz"))
            meta = json.loads(meta_path.read_text())
            obs.append(d["obs"])
            act.append(d["actions"])
            eps += [dict(e, shard=meta["shard"], batch=meta["batch"], seed=meta["seed"]) for e in meta["episodes"]]
            batches.append(meta["seconds"])
        if not obs:
            print(f"no {split} batches found under {demos}")
            continue
        obs, act = np.concatenate(obs), np.concatenate(act)            # [episodes, T, 31], [episodes, T, 7]
        variants = [(f"mppi_{split}", np.ones(len(eps), bool))]
        if split == "train":
            near = np.array([e["end_cm"] < NEAR_CM and e["end_deg"] < NEAR_DEG for e in eps])
            variants.append(("mppi_train_near", near))
        for name, keep in variants:
            idx = np.flatnonzero(keep)
            n, T = len(idx), obs.shape[1]
            if n == 0:
                print(f"{name}: no episodes pass the filter, not written")
                continue
            kept = [eps[i] for i in idx]
            meta = dict(
                driver="mppi", expert="MPPI sampling-based MPC (scripted_pusher/mppi), simulator as the model",
                labels="expert clean joint-delta action, clipped to [-1, 1]", env_id="PushTVarGoal-v1",
                steps_per_episode=int(T), noise_std_cycle=NOISE_CYCLE if split == "train" else [0.0],
                filter=(f"end within {NEAR_CM} cm and {NEAR_DEG} deg" if name.endswith("near") else "none"),
                mppi_config=json.loads(next(demos.glob(f"shard*/{split}/batch*.json")).read_text())["config"],
                driver_success_once=float(np.mean([e["success_once"] for e in kept])),
                driver_success_at_end=float(np.mean([e["success_at_end"] for e in kept])),
                gpu_seconds=float(sum(batches)),
                **{f"{k}_per_episode": [e[k] for e in kept] for k in kept[0]},
            )
            path = out / f"{name}.npz"
            np.savez_compressed(path, obs=obs[idx].reshape(n * T, -1), actions=act[idx].reshape(n * T, -1),
                                episode_ids=np.repeat(np.arange(n), T))
            meta = dict(meta, transitions=int(n * T), episodes=int(n))
            path.with_suffix(".json").write_text(json.dumps(meta, indent=1))
            per_q = {f"Q{q}": int(sum(e["quadrant"] == q for e in kept)) for q in (1, 2, 3, 4)}
            report[name] = dict(episodes=n, transitions=n * T, success_at_end=round(meta["driver_success_at_end"], 3),
                                per_quadrant=per_q)
    print(json.dumps(report, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--shard", type=int, required=True)
    r.add_argument("--train-episodes", type=int, default=1024)
    r.add_argument("--val-episodes", type=int, default=64)
    r.add_argument("--episodes-per-batch", type=int, default=8)
    r.add_argument("--samples", type=int, default=512)
    r.add_argument("--horizon", type=int, default=12)
    r.add_argument("--steps", type=int, default=100)
    r.add_argument("--config", default="{}", help="JSON overrides on top of the default settings")
    r.add_argument("--sim-backend", default="physx_cuda")
    r.add_argument("--allow-unvalidated-batch", action="store_true",
                   help=f"allow more than {MAX_VALIDATED_COPIES} simulator copies (not validated)")
    r.add_argument("--no-health-check", action="store_true", help="for CPU smoke tests only")
    r.add_argument("--out", required=True)
    m = sub.add_parser("merge")
    m.add_argument("--demos", required=True)
    m.add_argument("--out", required=True)
    args = ap.parse_args()
    run(args) if args.cmd == "run" else merge(args)


if __name__ == "__main__":
    main()

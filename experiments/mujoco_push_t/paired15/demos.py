"""Collect and replay matched successful demonstrations from the 15 s feedback controller."""
import argparse
import fcntl
from pathlib import Path

import numpy as np
from env import PushT
from scripted import FeedbackPushT

ROOT = Path("runs/mujoco-pusht/four-teachers-15s")
SPLITS = {"train": (711000, 100), "validation": (811000, 12)}


def save(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".tmp")
    with pending.open("wb") as f:
        np.savez_compressed(f, **arrays)
    pending.replace(path)


def sample_steps(overlap, seed):
    first = int(np.flatnonzero(overlap >= .90)[0]) + 1
    rng = np.random.default_rng(seed)
    return np.sort(np.concatenate([rng.choice(group, min(len(group), limit), replace=False)
                                  for group, limit in [(np.arange(first), 144),
                                                       (np.arange(first, len(overlap)), 48)]]))


def collect():
    env = PushT()
    try:
        for i in range(10000):
            complete = True
            for split, (base, target) in SPLITS.items():
                for q in range(1, 5):
                    directory = ROOT / "data" / split
                    if len(list(directory.glob(f"q{q}-*.npz"))) >= target:
                        continue
                    complete = False
                    seed = base + q * 10000 + i
                    path = directory / f"q{q}-{seed}.npz"
                    miss = path.with_suffix(".miss")
                    if path.exists() or miss.exists():
                        continue
                    env.quadrants = (q,)
                    obs, _ = env.reset(seed=seed)
                    policy = FeedbackPushT(env, seed + 1)
                    goal = env.goal_obs()
                    state, proprio, action, overlap = [], [], [], []
                    for t in range(env.horizon):
                        a = np.clip(policy.act(obs, env.get_reset_info()), -1, 1).astype(np.float32)
                        state.append(env.state())
                        proprio.append(env.proprio())
                        action.append(a)
                        obs, _, term, trunc, info = env.step(a)
                        overlap.append(info["overlap"])
                        assert bool(term or trunc) == (t + 1 == env.horizon)
                    if info["success"]:
                        save(path, state=state, proprio=proprio, action=action, goal=goal,
                             overlap=overlap, seed=seed, quadrant=q, success_end=True,
                             indices=sample_steps(np.asarray(overlap), seed))
                    else:
                        directory.mkdir(parents=True, exist_ok=True)
                        miss.touch()
                    print(split, seed, "finish", info["success"], flush=True)
            if complete:
                (ROOT / "data" / "complete").touch()
                return
        raise RuntimeError("Scripted collection exhausted its seed range")
    finally:
        env.close()


def render(limit, quadrants):
    env = PushT()
    count = 0
    try:
        # Interleave validation and training so both BC pilots can start early.
        for i in range(100):
            for split in SPLITS:
                by_q = [sorted((ROOT / "data" / split).glob(f"q{q}-*.npz")) for q in quadrants]
                for files in by_q:
                    if len(files) <= i:
                        continue
                    src = files[i]
                    out = ROOT / "rgb" / split / src.name
                    if out.exists():
                        continue
                    out.parent.mkdir(parents=True, exist_ok=True)
                    with out.with_suffix(".lock").open("a") as lock:
                        try:
                            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        except BlockingIOError:
                            continue
                        if out.exists():
                            continue
                        with np.load(src) as d:
                            env.quadrants = (int(d["quadrant"]),)
                            env.reset(seed=int(d["seed"]))
                            np.testing.assert_allclose(env.goal_obs(), d["goal"], atol=1e-6)
                            frames = []
                            selected = set(d["indices"].tolist())
                            states, actions, overlaps = d["state"], d["action"], d["overlap"]
                            for j, action in enumerate(actions):
                                if j in selected:
                                    np.testing.assert_allclose(env.state(), states[j], rtol=1e-5, atol=1e-5)
                                    frames.append(env.camera())
                                _,_,_,_,info = env.step(action)
                                if abs(info["overlap"]-overlaps[j]) > 1e-6:
                                    raise RuntimeError(f"Trajectory replay diverged in {src} at {j}")
                            save(out, rgb=frames, indices=d["indices"])
                    count += 1
                    print(split, src.name, len(frames), flush=True)
                    if count == limit:
                        return
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("collect","render"))
    p.add_argument("--limit", type=int, default=10000)
    p.add_argument("--quadrants",type=int,nargs="+",choices=range(1,5),default=[1,2,3,4])
    a = p.parse_args()
    collect() if a.action == "collect" else render(a.limit,a.quadrants)

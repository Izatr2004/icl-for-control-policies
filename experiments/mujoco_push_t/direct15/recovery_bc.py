"""Collect direct motor corrections from the script after a learned clone acts independently."""
import argparse
import fcntl
from pathlib import Path

import numpy as np

from bc_data import successful
from control import Script
from delta_control import DeltaXY
from memory_bc import score
from script_demos import store
from sequence_memory import SequenceMemory


OUT = Path("runs/mujoco-pusht/direct15/recovery-bc")
BASE = 1_315_000_000


def clean_paths():
    groups = successful("train", 256)
    if any(len(g) != 256 for g in groups):
        raise RuntimeError("The clean baseline requires 256 successful trajectories per quadrant")
    return [p for g in groups for p in g]


def collect(count):
    policy = SequenceMemory(clean_paths(), 3, 1., True)
    env = DeltaXY("state", "full")
    try:
        for i in range(count):
            for q in range(1, 5):
                seed = BASE + q*10000 + i
                path = OUT / "rollouts" / f"q{q}-{seed}.npz"
                if path.exists():
                    continue
                rng = np.random.default_rng(seed + 3)
                switch = int(rng.integers(25, 86))
                sim = env.unwrapped
                sim.quadrants = (q,)
                obs, info = env.reset(seed=seed)
                policy.reset()
                states, proprio, goals, acts, overlaps = [], [], [], [], []
                reached = False
                for t in range(150):
                    if t == switch:
                        switch_overlap = float(sim.overlap)
                        script = Script(sim, seed+1, True)
                    action = policy.act(obs) if t < switch else env.action_from_absolute(script.command(info))
                    states.append(obs.copy())
                    proprio.append(sim.proprio())
                    goals.append(sim.goal_obs())
                    acts.append(action.copy())
                    obs, _, terminal, trunc, info = env.step(action)
                    if bool(terminal or trunc) != (t == 149):
                        raise RuntimeError("Unexpected episode horizon")
                    reached |= info["peak"] >= .9
                    overlaps.append(info["overlap"])
                store(path, dict(seed=seed, quadrant=q, obs_state=np.array(states, np.float32),
                                 obs_proprio=np.array(proprio, np.float32), obs_goal=np.array(goals, np.float32),
                                 action=np.array(acts, np.float32), overlap=np.array(overlaps, np.float32),
                                 script_start=switch, switch_overlap=switch_overlap,
                                 reached=bool(reached), finished=bool(info["success"])))
    finally:
        env.close()


def train(count):
    corrections = []
    for i in range(count):
        for q in range(1, 5):
            seed = BASE + q*10000 + i
            path = OUT / "rollouts" / f"q{q}-{seed}.npz"
            with np.load(path) as d:
                if not d["finished"] or d["switch_overlap"] >= .9:
                    continue
                cut = int(d["script_start"])
                target = OUT / "demonstrated-segments" / path.name
                if not target.exists():
                    store(target, dict(obs_state=d["obs_state"][cut:], action=d["action"][cut:]))
                corrections.append(target)
    paths = clean_paths()
    policy = SequenceMemory(paths + corrections, 3, 1., True)
    metadata = dict(method="clean + script recovery BC", clean_count=len(paths),
                    corrected_segments=len(corrections), attempted_recoveries=count*4)
    print(metadata, flush=True)
    for name, base, n in (("development", 1_320_000_000, 3), ("replication", 1_325_000_000, 5)):
        score(policy, base, n, OUT / f"{name}-attempts{count*4}.json", metadata)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--per-quadrant", type=int, default=32)
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        collect(args.per_quadrant)
        train(args.per_quadrant)

"""Collect direct commands from the script and pair the same trajectories with RGB."""
import argparse
import fcntl
from pathlib import Path

import numpy as np

from control import Script
from delta_control import DeltaXY

ROOT = Path("runs/mujoco-pusht/direct15")
BASE = {"train": 312_000_000, "validation": 313_000_000}
TICKS = 150


def episode_path(split, quadrant, index):
    seed = BASE[split] + 10_000 * quadrant + index
    return Path(split) / f"q{quadrant}-{seed}.npz", seed


def store(path, arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as out:
        np.savez_compressed(out, **arrays)
    temporary.replace(path)


def collect(env, quadrant, seed):
    sim = env.unwrapped
    sim.quadrants = (quadrant,)
    obs, info = env.reset(seed=seed)
    script = Script(sim, seed + 1, True)
    states, proprio, goals, actions, overlaps = [], [], [], [], []
    reached = False
    for tick in range(TICKS):
        action = env.action_from_absolute(script.command(info))
        states.append(obs.copy())
        proprio.append(sim.proprio())
        goals.append(sim.goal_obs())
        actions.append(action)
        obs, _, term, trunc, info = env.step(action)
        if bool(term or trunc) != (tick == TICKS - 1):
            raise RuntimeError("The direct-control episode ended at an unexpected tick")
        overlaps.append(info["overlap"])
        reached |= info["peak"] >= .90
    return dict(obs_state=np.asarray(states, np.float32), obs_proprio=np.asarray(proprio, np.float32),
                obs_goal=np.asarray(goals, np.float32), action=np.asarray(actions, np.float32),
                overlap=np.asarray(overlaps, np.float32), reached=bool(reached),
                finished=bool(info["success"]), seed=seed, quadrant=quadrant)


def replay(env, source):
    with np.load(source) as saved:
        arrays = dict(saved)
    env.unwrapped.quadrants = (int(arrays["quadrant"]),)
    obs, _ = env.reset(seed=int(arrays["seed"]))
    frames = []
    for tick, action in enumerate(arrays["action"]):
        np.testing.assert_allclose(obs, arrays["obs_state"][tick], atol=1e-6, rtol=1e-6)
        np.testing.assert_allclose(env.unwrapped.proprio(), arrays["obs_proprio"][tick], atol=1e-6)
        frames.append(env.unwrapped.camera().copy())
        obs, _, term, trunc, info = env.step(action)
        if bool(term or trunc) != (tick == TICKS - 1):
            raise RuntimeError("Replay horizon mismatch")
        np.testing.assert_allclose(info["overlap"], arrays["overlap"][tick], atol=1e-6)
    arrays["obs_rgb"] = np.asarray(frames, np.uint8)
    return arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("collect", "render"))
    parser.add_argument("--train", type=int, default=32, help="Attempted starts per quadrant")
    parser.add_argument("--validation", type=int, default=8, help="Attempted starts per quadrant")
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    sizes = {"train": args.train, "validation": args.validation}
    if not all(0 <= n < 10_000 for n in sizes.values()):
        parser.error("Each split must have 0 to 9,999 starts per quadrant")
    out = args.root / ("demos" if args.mode == "collect" else "demos-rgb")
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        env = DeltaXY()
        try:
            for i in range(max(sizes.values())):
                for split, count in sizes.items():
                    if i >= count:
                        continue
                    for quadrant in (1, 2, 3, 4):
                        name, seed = episode_path(split, quadrant, i)
                        path = out / name
                        if path.is_file():
                            continue
                        if args.mode == "collect":
                            arrays = collect(env, quadrant, seed)
                        else:
                            source = args.root / "demos" / name
                            if not source.is_file():
                                continue
                            with np.load(source) as record:
                                if not bool(record["finished"]):
                                    continue
                            arrays = replay(env, source)
                        store(path, arrays)
                        print(args.mode, split, seed, "finished", bool(arrays["finished"]), flush=True)
        finally:
            env.close()


if __name__ == "__main__":
    main()

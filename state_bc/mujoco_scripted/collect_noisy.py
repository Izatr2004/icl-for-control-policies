"""DART-style scripted demonstrations for Izat's MuJoCo Push-T: execute the script's action plus Gaussian noise,
label with the script's clean action. Same per-episode file format as Izat's collect.py, plus `executed` (the
action actually sent to the simulator) and `noise_std`.

The script is closed-loop (it re-reads the block pose and replans), so after a noisy step its next clean action
shows how to recover. Noise std cycles over NOISE_CYCLE by episode index.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

NOISE_CYCLE = (0.0, 0.1, 0.2, 0.3)  # as run 4; a 16-episode check at (0, .05, .1, .2) succeeded 13/16, incl. 0.2


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--env-dir", required=True, help="folder with Izat's env.py and scripted.py")
    p.add_argument("--episodes", type=int, default=4, help="episodes per quadrant")
    p.add_argument("--seed", type=int, required=True)
    args = p.parse_args()
    sys.path.insert(0, str(Path(args.env_dir).resolve()))
    from env import PushT
    from scripted import FeedbackPushT

    args.out.mkdir(parents=True, exist_ok=True)
    env = PushT(modality="state")
    rows = []
    try:
        for quadrant in (1, 2, 3, 4):
            env.quadrants = (quadrant,)
            for index in range(args.episodes):
                seed = args.seed + 10000 * quadrant + index
                std = NOISE_CYCLE[index % len(NOISE_CYCLE)]
                rng = np.random.default_rng(seed + 7)
                obs, info = env.reset(seed=seed)
                oracle = FeedbackPushT(env, seed + 1)
                rec = {k: [] for k in ("state", "proprio", "action", "executed", "overlap")}
                goal = env.goal_obs()
                done = False
                while not done:
                    clean = np.clip(oracle.act(obs, env.get_reset_info()), -1, 1).astype(np.float32)
                    executed = np.clip(clean + rng.normal(0, std, clean.shape), -1, 1).astype(np.float32) if std else clean
                    rec["state"].append(env.state())
                    rec["proprio"].append(env.proprio())
                    rec["action"].append(clean)
                    rec["executed"].append(executed)
                    obs, _, terminal, truncated, info = env.step(executed)
                    rec["overlap"].append(info["overlap"])
                    done = terminal or truncated
                row = dict(quadrant=quadrant, seed=seed, noise_std=std, success_end=bool(info["success"]),
                           success_once=bool(max(rec["overlap"]) >= .90), peak_overlap=max(rec["overlap"]),
                           goal_xy=env.goal_xy.tolist(), steps=len(rec["action"]), plans=oracle.plans)
                np.savez_compressed(args.out / f"q{quadrant}-{index:05}.npz", **rec, goal=goal, noise_std=std,
                                    success_end=row["success_end"], success_once=row["success_once"])
                rows.append(row)
                print(json.dumps(row), flush=True)
    finally:
        env.close()
    (args.out / "manifest.json").write_text(json.dumps(dict(
        source="scripted_ocbench_dart", controller="feedback", noise_cycle=NOISE_CYCLE, horizon_steps=750,
        control_timestep_seconds=env.control_timestep(), episodes=rows), indent=2))


if __name__ == "__main__":
    main()

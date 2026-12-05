"""Compare three motor controls on the direct teachers' standard development starts."""
import argparse
import json
from pathlib import Path

import numpy as np

from benchmark import write
from control import Script
from delta_control import DeltaXY


def run(replication=False, independent=False, scale=False):
    if scale:
        base, n, filename = 1_347_000_000, 10, "script-independent-intent-scale.json"
    elif independent:
        base, n, filename = 1_346_000_000, 10, "script-independent-intent.json"
    elif replication:
        base, n, filename = 1_325_000_000, 5, "script-replication.json"
    else:
        base, n, filename = 1_320_000_000, 3, "controls-development.json"
    output = Path("runs/mujoco-pusht/direct15") / filename
    rows = json.loads(output.read_text())["rows"] if output.exists() else []
    completed = {(r["control"], r["seed"]) for r in rows}
    env = DeltaXY("state", "full")
    controls = ("script",) if replication or independent or scale else ("stationary-low", "random-held-12", "script")
    try:
        for i in range(n):
            for q in range(1, 5):
                seed = base + 10_000 * q + i
                for control in controls:
                    if (control, seed) in completed:
                        continue
                    sim = env.unwrapped
                    sim.quadrants = (q,)
                    _, info = env.reset(seed=seed)
                    script = Script(sim, seed+1, True) if control == "script" else None
                    rng = np.random.default_rng(seed+1)
                    initial_xy, initial_yaw = sim.block_pose
                    initial_tip = sim.tip.copy()
                    goal = sim.goal_xy.copy()
                    action = np.array([0., 0., -1.], np.float32)
                    peak = moved = 0.
                    touched = False
                    for tick in range(150):
                        if script is not None:
                            action = env.action_from_absolute(script.command(info))
                        elif control == "random-held-12" and tick % 12 == 0:
                            action = rng.uniform(-1., 1., 3).astype(np.float32)
                        _, _, terminated, truncated, info = env.step(action)
                        if bool(terminated or truncated) != (tick == 149):
                            raise RuntimeError("Unexpected episode length")
                        peak = max(peak, info["peak"])
                        moved = max(moved, info["displacement"])
                        touched |= info["contact"]
                    rows.append(dict(control=control, seed=seed, quadrant=q, initial_xy=initial_xy.tolist(),
                                     initial_yaw=float(initial_yaw), initial_tip=initial_tip.tolist(), goal=goal.tolist(),
                                     reached=bool(peak >= .9), finished=bool(info["success"]), contact=bool(touched),
                                     moved=bool(moved > .02), peak=float(peak), final=float(info["overlap"])))
                    by_control = {}
                    for name in controls:
                        subset = [r for r in rows if r["control"] == name]
                        by_control[name] = dict(episodes=len(subset), **{
                            k: sum(r[k] for r in subset) for k in ("contact", "moved", "reached", "finished")})
                    write(output, dict(summary=by_control, rows=rows))
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--replication", action="store_true", help="measure the source script on 20 additional development starts")
    group.add_argument("--independent", action="store_true", help="pair the script with the frozen state lift-cycle BC on its 40 independent starts")
    group.add_argument("--scale", action="store_true", help="pair the script with the clean data-scaling comparison on its 40 independent starts")
    args = parser.parse_args()
    run(args.replication, args.independent, args.scale)

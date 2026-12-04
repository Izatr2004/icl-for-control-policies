"""Collect goal-blind ICL inputs and matched teacher rollouts in PushTVarGoal."""
import argparse
import json
from pathlib import Path

import torch
import numpy as np
import pusht_vargoal as task
from pusht_state_ppo import load_actor, make_env
from pusht_state_bc import load_policy


def hide_goal(obs):
    parts = (obs[..., :21], obs[..., 24:31])
    return torch.cat(parts, dim=-1) if isinstance(obs, torch.Tensor) else np.concatenate(parts, axis=-1)


@torch.inference_mode()
def collect(args):
    args.output.mkdir(parents=True, exist_ok=True)
    env = make_env(args.envs)
    device = env.unwrapped.device
    actors = {
        "ppo": (load_actor(args.ppo, device=device), args.ppo),
        "bc": (load_policy(args.bc, device=device), args.bc),
    }
    rng = np.random.default_rng(1771)
    manifest = []
    groups = (("train", (1, 2, 3), 12), ("validation", (1, 2, 3), 2),
              ("test_id", (1, 2, 3), 2), ("test_ood", (4,), 6))
    try:
        for split, quadrants, count in groups:
            for quadrant in quadrants:
                for index in range(count):
                    dx, dy = rng.uniform(task.AXIS_GAP, task.GOAL_HALF)
                    sx, sy = task._QUAD_SIGNS[quadrant]
                    goal = [task.QUAD_ORIGIN[0] + sx * dx, task.QUAD_ORIGIN[1] + sy * dy]
                    starts = rng.integers(0, 2**31 - 1, size=2 * args.envs).tolist()
                    for kind, (actor, checkpoint) in actors.items():
                        name = f"{split}-q{quadrant}-{index:02d}-{kind}"
                        path = args.output / name
                        path.mkdir(exist_ok=True)
                        rates = []
                        for batch, seed_group in enumerate((starts[:args.envs], starts[args.envs:])):
                            obs, _ = env.reset(seed=seed_group, options={"goal_xy": goal})
                            assert torch.allclose(obs[:, 21:23], torch.as_tensor(goal, dtype=obs.dtype, device=device))
                            state, action, success = [], [], []
                            for _ in range(task.EPISODE_STEPS):
                                command = actor.act(obs).clamp(-1, 1)
                                state.append(hide_goal(obs).cpu().numpy().copy())
                                action.append(command.cpu().numpy())
                                obs, _, _, _, info = env.step(command)
                                success.append(info["success"].cpu().numpy())
                            success = np.stack(success, axis=1)
                            np.savez(path / f"batch-{batch:04d}.npz", state=np.stack(state, axis=1),
                                     action=np.stack(action, axis=1), starts=seed_group,
                                     success_once=success.any(1), success_end=success[:, -1], success=success)
                            rates.append(success)
                        success = np.concatenate(rates)
                        manifest.append(dict(name=name, type=kind, split=split, data=str(path),
                                             goal=goal, quadrant=quadrant, checkpoint=str(checkpoint)))
                        print(f"{name}: once {success.any(1).mean():.0%}, end {success[:, -1].mean():.0%}", flush=True)
    finally:
        env.close()
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ppo", type=Path)
    parser.add_argument("bc", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--envs", type=int, default=16)
    collect(parser.parse_args())

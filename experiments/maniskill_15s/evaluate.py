"""Select PPO weights on validation goals, then score paired starts at the 15-second deadline."""
import argparse
import json
import sys
from pathlib import Path

import gymnasium as gym
import torch
from mani_skill.utils.wrappers.flatten import FlattenRGBDObservationWrapper
from pusht_state_ppo import load_actor

from task import ENV_ID, STEPS


@torch.inference_mode()
def evaluate(mode, paths, count, base_seed, *, env_id=ENV_ID, horizon=STEPS, score_steps=None, camera_factory=None,
             record_trials=False):
    score_steps = score_steps or (horizon,)
    env = gym.make(env_id, obs_mode="state" if mode == "state" else "rgb", num_envs=count,
                   max_episode_steps=horizon, sim_backend="physx_cuda", control_mode="pd_joint_delta_pos")
    try:
        if mode == "camera":
            sys.path.insert(0, str(Path(__file__).resolve().parents[2] / ".local/ManiSkill/examples/baselines/ppo"))
            from ppo_rgb import Agent
            env = FlattenRGBDObservationWrapper(env, rgb=True, depth=False, state=True)
            sample, _ = env.reset(seed=base_seed)
            agent = (camera_factory or Agent)(env, sample).to(env.unwrapped.device).eval()
        results = []
        for path in paths:
            if mode == "state":
                policy = load_actor(path, device=env.unwrapped.device).act
            else:
                agent.load_state_dict(torch.load(path, map_location=env.unwrapped.device, weights_only=True))
                policy = agent.get_action
            quadrants = []
            trials = []
            for q in range(1, 5):
                env.unwrapped.goal_quadrants = (q,)
                obs, _ = env.reset(seed=base_seed + 1000 * q)
                reached = torch.zeros(count, dtype=torch.bool, device=env.unwrapped.device)
                row = {"quadrant": q, "episodes": count}
                flags = {"quadrant": q, "reset_seed": base_seed + 1000 * q}
                for step in range(1, horizon + 1):
                    action = policy(obs) if mode == "state" else policy(obs, deterministic=True)
                    obs, _, _, truncated, info = env.step(action.clamp(-1, 1))
                    reached |= info["success"]
                    if step in score_steps:
                        row[f"reached_{step // 20}s"] = int(reached.sum().item())
                        row[f"finished_{step // 20}s"] = int(info["success"].sum().item())
                        if record_trials:
                            flags[f"reached_{step // 20}s"] = reached.cpu().tolist()
                            flags[f"finished_{step // 20}s"] = info["success"].cpu().tolist()
                    if step < horizon and truncated.any():
                        raise RuntimeError(f"Episode timed out early at step {step}")
                assert truncated.all()
                quadrants.append(row)
                if record_trials:
                    trials.append(flags)
            overall = {k: sum(row[k] for row in quadrants) for k in quadrants[0] if k != "quadrant"}
            result = dict(checkpoint=str(path), overall=overall, quadrants=quadrants)
            if record_trials:
                result["trials_by_quadrant"] = trials
            results.append(result)
            print(path, overall, flush=True)
        return results
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("state", "camera"))
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    last = max((p for p in args.directory.glob("block-*") if (p / "complete").exists()),
               key=lambda path: int(path.name.split("-")[-1]))
    candidates = sorted(last.glob("ckpt_*.pt"), key=lambda p: int(p.stem.split("_")[-1]))
    candidates.append(last / "final_ckpt.pt")
    validation = evaluate(args.mode, candidates, 50, 1001)
    best = max(reversed(validation), key=lambda result: (result["overall"]["finished_15s"], result["overall"]["reached_15s"]))
    test, = evaluate(args.mode, [Path(best["checkpoint"])], 100, 5001)
    report = dict(mode=args.mode, horizon_steps=STEPS, control_hz=20, validation_seed=1001,
                  test_seed=5001, selected=best["checkpoint"], validation=validation, test=test)
    target = args.directory / "evaluation.json"
    pending = target.with_suffix(".tmp")
    pending.write_text(json.dumps(report, indent=2) + "\n")
    pending.replace(target)


if __name__ == "__main__":
    main()

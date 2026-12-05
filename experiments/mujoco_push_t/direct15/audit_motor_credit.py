"""Replay frozen state PPO on native starts and locate placement gains and losses."""
import argparse
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

from benchmark import write
from direct_task import placement_errors
from motor_ppo import GAMMA, MOTOR_HORIZON, QUALITY_WEIGHTS, MotorPPOEnv
from train_direct_state import DEV_BASE
from train_motor_ppo import sha


def one_start(env, model, quadrant, seed):
    env.unwrapped.quadrants = (quadrant,)
    obs, _ = env.reset(seed=seed)
    initial, _ = placement_errors(env.unwrapped)
    distances = [initial]
    first = None
    moved_away = paid_before = paid_after = 0
    old_return = redistributed_return = peak = 0.
    for tick in range(MOTOR_HORIZON):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        if (terminated or truncated) != (tick == MOTOR_HORIZON-1):
            raise RuntimeError("Unexpected native deadline")
        if first is None and info["contact"]:
            first = tick
        distances.append(placement_errors(env.unwrapped)[0])
        peak = max(peak, info["peak"])
        gain = info["ppo_quality_change"]
        alternative = reward - info["ppo_quality_reward"] + QUALITY_WEIGHTS[tick]*gain
        if gain < -.01:
            moved_away += 1
            paid_before += int(reward > 0.)
            paid_after += int(alternative > 0.)
        old_return += GAMMA**tick*reward
        redistributed_return += GAMMA**tick*alternative
    if abs(old_return-redistributed_return) > 1e-8:
        raise RuntimeError("The new credit timing changed the native discounted objective")
    first_gain = None if first is None else float(100*(distances[first]-distances[min(first+10,MOTOR_HORIZON)]))
    return dict(seed=seed, contact_tick=first, first_second_gain_cm=first_gain,
                closest_cm=float(100*min(distances)), closest_gain_cm=float(100*(initial-min(distances))),
                loss_after_closest_cm=float(100*(distances[-1]-min(distances))),
                net_gain_cm=float(100*(initial-distances[-1])), peak=float(peak), finished=bool(info["success"]),
                quality_losses=moved_away, losses_paid_before=paid_before, losses_paid_after=paid_after,
                old_discounted_return=old_return, redistributed_return=redistributed_return)


def audit(paths):
    env = MotorPPOEnv("state", training=True, contact_credit=True)
    env.use_settled_reward(True)
    results = []
    try:
        for path in paths:
            model = PPO.load(path, device="cpu")
            rows = [one_start(env,model,q,DEV_BASE+q*10000+i) for i in range(3) for q in range(1,5)]
            touches = [r["first_second_gain_cm"] for r in rows if r["contact_tick"] is not None]
            summary = {key:int(sum(r[key] for r in rows)) for key in
                       ("finished","quality_losses","losses_paid_before","losses_paid_after")}
            summary.update({key:float(np.mean([r[key] for r in rows])) for key in
                            ("closest_gain_cm","loss_after_closest_cm","net_gain_cm","peak")})
            summary.update(contact=len(touches), first_second_gain_cm=float(np.mean(touches)) if touches else None,
                           reached=sum(r["peak"]>=.90 for r in rows), within_3cm=sum(r["closest_cm"]<3. for r in rows),
                           largest_discounted_return_difference=max(abs(r["old_discounted_return"]-
                               r["redistributed_return"]) for r in rows))
            results.append(dict(steps=model.num_timesteps, checkpoint_sha256=sha(path), summary=summary, rows=rows))
    finally:
        env.close()
    return dict(episodes_per_checkpoint=12, cohort="original randomized development starts",
                definition_of_loss="combined T placement quality decreased by more than 0.01 on this tick",
                results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    report = audit(args.checkpoints)
    write(args.output,report)
    for result in report["results"]:
        print(result["steps"],result["summary"])

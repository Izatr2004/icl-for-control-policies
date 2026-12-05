"""Inspect direct PPO motor behavior on the registered natural development resets."""
import argparse
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

from benchmark import write
from direct_task import DirectTeacherEnv, placement_errors
from env import CENTER
from train_direct_state import DEV_BASE


def exploration(model, observation):
    with torch.no_grad():
        inputs = model.policy.obs_to_tensor(observation)[0]
        distribution = model.policy.get_distribution(inputs).distribution
        clipping = 1. - (distribution.cdf(torch.ones_like(distribution.mean))
                         - distribution.cdf(-torch.ones_like(distribution.mean)))
        lift_probability = 1. - distribution.cdf(torch.zeros_like(distribution.mean))[0,2]
        return distribution.stddev.cpu().numpy()[0], clipping.cpu().numpy()[0], float(lift_probability)


def audit(path, output=None):
    model = PPO.load(path, device="cpu")
    env = DirectTeacherEnv("state")
    rows = []
    try:
        for q in range(1,5):
            env.unwrapped.quadrants = (q,)
            for i in range(3):
                seed = DEV_BASE + q * 10_000 + i
                obs, _ = env.reset(seed=seed)
                init_error = env.previous[3]
                initial_distance, initial_angle = placement_errors(env.unwrapped)
                initial_xy, _ = env.unwrapped.block_pose
                contact_steps = lift_steps = 0
                min_error = init_error
                max_displacement = peak = 0.
                action_xy, contact_goal_deltas = [], []
                noise_scale, clip_prob, lift_prob = [], [], []
                toward, away, moving = 0., 0., 0
                for t in range(150):
                    act, _ = model.predict(obs, deterministic=True)
                    if t % 10 == 0:
                        scale, probability, raised = exploration(model, obs)
                        noise_scale.append(scale)
                        clip_prob.append(probability)
                        lift_prob.append(raised)
                    previous_xy, _ = env.unwrapped.block_pose
                    if env.previous[2] < .025:
                        # Reflect the target about the workspace center with all other
                        # physical state fixed. The counterfactual is never executed.
                        reversed_goal = 2. * CENTER - env.unwrapped.goal_xy
                        alt = obs.copy()
                        alt[41:43] = (reversed_goal - CENTER) * 5.
                        alt[46:48] = 5. * (reversed_goal - env.unwrapped.block_pose[0])
                        changed, _ = model.predict(alt, deterministic=True)
                        contact_goal_deltas.append(float(np.linalg.norm(act[:2] - changed[:2])))
                    obs, _, term, trunc, info = env.step(act)
                    current_xy, _ = env.unwrapped.block_pose
                    step_m = np.linalg.norm(current_xy - previous_xy)
                    if step_m > .0005:
                        goal = env.unwrapped.goal_xy
                        progress = np.linalg.norm(previous_xy - goal) - np.linalg.norm(current_xy - goal)
                        toward += max(float(progress), 0.)
                        away += max(-float(progress), 0.)
                        moving += 1
                    if bool(term or trunc) != (t == 149):
                        raise ValueError("Unexpected horizon")
                    contact_steps += int(info["contact"])
                    lift_steps += int(act[2] > 0)
                    action_xy.append(act[:2])
                    min_error = min(min_error, info["landmark_error"])
                    max_displacement = max(max_displacement, info["displacement"])
                    peak = max(peak, info["peak"])
                noise_scale = np.asarray(noise_scale)
                clip_prob = np.asarray(clip_prob)
                final_xy, _ = env.unwrapped.block_pose
                final_distance, final_angle = placement_errors(env.unwrapped)
                rows.append(dict(seed=seed, quadrant=q, initial_error_m=init_error, min_error_m=min_error,
                    initial_distance_m=initial_distance,final_distance_m=final_distance,
                    initial_angle_deg=np.rad2deg(initial_angle),final_angle_deg=np.rad2deg(final_angle),
                    angle_reduction_deg=np.rad2deg(initial_angle-final_angle),
                    final_error_m=info["landmark_error"], displacement_m=max_displacement,
                    contact_ticks=contact_steps, lift_ticks=lift_steps, peak=peak,
                    mean_exploration_xy_std=float(noise_scale[:,:2].mean()),
                    mean_exploration_x_std=float(noise_scale[:,0].mean()),
                    mean_exploration_y_std=float(noise_scale[:,1].mean()),
                    mean_exploration_lift_std=float(noise_scale[:,2].mean()),
                    mean_xy_action_clipping_probability=float(clip_prob[:,:2].mean()),
                    mean_x_action_clipping_probability=float(clip_prob[:,0].mean()),
                    mean_y_action_clipping_probability=float(clip_prob[:,1].mean()),
                    mean_lift_action_clipping_probability=float(clip_prob[:,2].mean()),
                    mean_exploratory_lift_probability=float(np.mean(lift_prob)),
                    distance_toward_m=toward, distance_away_m=away, moving_ticks=moving,
                    final=info["overlap"], finished=bool(info["success"]),
                    mean_xy_command_norm=float(np.linalg.norm(action_xy,axis=1).mean()),
                    deterministic_xy_coordinate_at_bound=float(np.mean(np.abs(action_xy)>=.99999)),
                    near_object_ticks=len(contact_goal_deltas),
                    near_object_goal_delta=sum(contact_goal_deltas),
                    distance_reduction_m=float(np.linalg.norm(initial_xy-env.unwrapped.goal_xy)
                        - np.linalg.norm(final_xy-env.unwrapped.goal_xy))))
    finally:
        env.close()
    summary = {k:float(np.mean([row[k] for row in rows])) for k in rows[0] if k not in ("seed","quadrant")}
    total_near = sum(row["near_object_ticks"] for row in rows)
    summary["mean_xy_command_change_for_reflected_goal_near_object"] = (
        sum(row["near_object_goal_delta"] for row in rows) / total_near if total_near else None)
    out = output or path.with_name(f"{path.stem}-behavior.json")
    write(out,dict(checkpoint=path.name,episodes=len(rows),means=summary,rows=rows))
    print(path, summary, flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint",type=Path)
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    torch.set_num_threads(1)
    audit(args.checkpoint, args.output)

"""Prospective development-only gate for changing direct PPO's XY exploration scale."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from benchmark import write


XY_FACTOR = .5
RULE = ("After at least 192000 uniform-start directional PPO decisions, continue with half the XY "
        "exploration standard deviation only if zero development finishes, <=1 reaches, mean peak "
        "overlap <=0.25, inferred mean XY clipping probability >=0.40 and mean XY standard "
        "deviation >=1.00. Leave the learned mean and the lift distribution unchanged.")


def change_scale(model):
    policy = model.policy
    if not policy.use_sde or policy.action_dist.use_expln or policy.log_std.shape[1] != 3:
        raise ValueError("Expected three independently scaled exponential gSDE coordinates")
    samples = np.random.default_rng(501).normal(size=(32,50)).astype(np.float32)
    obs = policy.obs_to_tensor(samples)[0]
    with torch.no_grad():
        distribution = policy.get_distribution(obs).distribution
        before_mean, before_std = distribution.mean.clone(), distribution.stddev.clone()
        policy.log_std[:, :2].add_(np.log(XY_FACTOR))
        updated = policy.get_distribution(obs).distribution
        # SB3 adds epsilon to variances after the learned gSDE contribution.
        epsilon = policy.action_dist.epsilon
        expected_sd = (XY_FACTOR**2 * (before_std[:,:2]**2 - epsilon) + epsilon).sqrt()
        torch.testing.assert_close(updated.stddev[:,:2], expected_sd, rtol=2e-5, atol=2e-6)
        if not torch.equal(before_mean, updated.mean) or not torch.equal(before_std[:,2], updated.stddev[:,2]):
            raise ValueError("The exploration-only transfer changed the action mean or lift distribution")
        ratio = (updated.stddev / before_std).mean(0).tolist()
    policy.reset_noise(model.n_envs)
    return dict(probes=len(samples),target_xy_factor=XY_FACTOR,observed_std_ratios_xyz=ratio,
                action_mean_identical=True,lift_std_identical=True,optimizer_state_preserved=True)


def evaluate_gate(folder, step, apply):
    plan = folder / "exploration-plan.json"
    record = dict(rule=RULE,step=step,expected_xy_factor=XY_FACTOR,
                  development_only=True,uniform_training_resets=True)
    if plan.exists() and json.loads(plan.read_text()) != record:
        raise ValueError("Exploration preregistration changed")
    if not plan.exists():
        write(plan,record)
    if not apply:
        return
    policy = folder / f"candidate-{step}.zip"
    results = json.loads((folder/f"development-{step}.json").read_text())
    audit = json.loads((folder/f"candidate-{step}-behavior.json").read_text())
    if len(audit["rows"]) != 12 or [r["seed"] for r in audit["rows"]] != [r["seed"] for r in results["rows"]]:
        raise ValueError("Development seed mismatch")
    means = audit["means"]
    clipping, sigma = means["mean_xy_action_clipping_probability"], means["mean_exploration_xy_std"]
    switch = (results["finished"] == 0 and results["reached"] <= 1 and results["mean_peak"] <= .25
              and clipping >= .40 and sigma >= 1.)
    write(folder/f"exploration-decision-{step}.json",
          dict(checkpoint_sha256=hashlib.sha256(policy.read_bytes()).hexdigest(),step=step,
               rule=RULE,switch=switch,finished=results["finished"],reached=results["reached"],
               mean_peak=results["mean_peak"],mean_xy_clip_probability=clipping,mean_xy_std=sigma,
               mean_distance_reduction_m=means["distance_reduction_m"],
               mean_angle_reduction_deg=means["angle_reduction_deg"],qualification_opened=False))
    print("switch" if switch else "continue")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("step",type=int,choices=(384000,600000))
    parser.add_argument("--apply",action="store_true")
    args=parser.parse_args()
    evaluate_gate(args.folder,args.step,args.apply)

"""Scripted demonstrations for OCBench block-lite-single (task 1) with per-episode random goals.

Env: block-cpu-lite-single-task1-v0 (10 Hz, joint-delta actions in [-1, 1]^7, max 200 steps,
success = block centre within 4 cm of the target). The stock task fixes the target at
(0.425, 0); here every goal is drawn uniformly from the table's target area and passed through
reset(options={'task_info': ...}), which OCBench supports natively on the CPU env.

Expert: ocbench.oracles.BlockController with its default p_mistake=0.1 (sometimes moves the
block somewhere wrong first, then corrects). A per-step `mistake` flag is saved so BC can mask it.

Layout: each goal gets --demos episodes from different reset seeds (block start, arm start,
expert speed), so ICL can draw support demos and a query for the same goal.

Usage: python collect.py OUT.npz --goals 1000 --demos 4 --seed 0 [--shard 0 --shards 4]
"""
import argparse
import time

import gymnasium as gym
import numpy as np

import ocbench  # noqa: F401  (registers envs)
from ocbench.oracles import BlockController

from ee_actions import Recorder, ee_to_joint

ENV_ID = 'block-cpu-lite-single-task1-v0'
CENTER = np.array([0.425, 0.0])
LO, HI = np.array([0.20, -0.55]), np.array([0.62, 0.55])
CUBE = 0.03
T_MAX = 200


def quadrant(xy):
    dx, dy = xy - CENTER
    return 1 if dx >= 0 and dy >= 0 else 2 if dx < 0 and dy >= 0 else 3 if dx < 0 else 4


def run_episode(env, ctrl, goal_xy, seed, rec):
    np.random.seed(seed)  # the oracle samples with np.random
    task = dict(task_name='move', goal_xyzs=np.array([[*goal_xy, CUBE]]))
    ob, info = env.reset(seed=seed, options={'task_info': task})
    ctrl.reset(ob, info)
    obs, acts, blk, eff = [ob], [], [info['privileged/block_0_pos'].copy()], [info['proprio/effector_pos'].copy()]
    ee_acts, recon_err = [], 0.0
    success_step = -1
    for t in range(T_MAX):
        rec.last = None
        a = np.asarray(ctrl.select_action(ob, info), dtype=np.float32)
        ee = rec.last if rec.last is not None else np.zeros(5, np.float32)  # expert finished: hold still
        if rec.last is not None:  # check that the ee label reproduces the expert's joint action
            recon_err = max(recon_err, float(np.abs(ee_to_joint(env, ee) - a).max()))
        ob, _, term, trunc, info = env.step(a)
        acts.append(a); obs.append(ob); ee_acts.append(ee)
        blk.append(info['privileged/block_0_pos'].copy()); eff.append(info['proprio/effector_pos'].copy())
        if info['success'] and success_step < 0:
            success_step = t + 1
        if term or trunc:
            break
    ctrl.finish_episode(t, info)
    n = len(acts)
    mistake = np.zeros(n, bool)
    for s in ctrl.segments:
        if s['is_potential_high_level_mistake']:
            mistake[s['start']:(s['end'] if s['end'] is not None else n - 1) + 1] = True
    return dict(obs=np.array(obs, np.float32), act=np.array(acts, np.float32), block=np.array(blk, np.float32),
                eff=np.array(eff, np.float32), mistake=mistake, success=success_step > 0,
                success_step=success_step, speed=ctrl.speed, ee_act=np.array(ee_acts, np.float32), recon_err=recon_err)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('out')
    p.add_argument('--goals', type=int, default=1000)
    p.add_argument('--demos', type=int, default=4)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--p-mistake', type=float, default=0.1)
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--shards', type=int, default=1)
    a = p.parse_args()

    rng = np.random.default_rng(a.seed)
    goals = rng.uniform(LO, HI, size=(a.goals, 2))  # same goal list in every shard
    mine = [g for g in range(a.goals) if g % a.shards == a.shard]

    env = gym.make(ENV_ID)
    ctrl = BlockController(env, p_mistake=a.p_mistake)
    rec = Recorder(env)
    eps, t0 = [], time.time()
    for k, g in enumerate(mine):
        for d in range(a.demos):
            seed = a.seed * 10_000_000 + g * 100 + d
            e = run_episode(env, ctrl, goals[g], seed, rec)
            e.update(goal=goals[g].astype(np.float32), goal_id=g, demo=d, seed=seed, quadrant=quadrant(goals[g]))
            eps.append(e)
        if (k + 1) % 50 == 0:
            sr = np.mean([e['success'] for e in eps])
            print(f'shard {a.shard}: {k + 1}/{len(mine)} goals, success {sr:.3f}, {time.time() - t0:.0f}s', flush=True)
    env.close()

    lens = np.array([len(e['act']) for e in eps])
    start = np.concatenate([[0], np.cumsum(lens)[:-1]])
    obs_start = start + np.arange(len(eps))  # obs has one extra row per episode
    np.savez_compressed(
        a.out,
        obs=np.concatenate([e['obs'] for e in eps]), act=np.concatenate([e['act'] for e in eps]),
        block=np.concatenate([e['block'] for e in eps]), eff=np.concatenate([e['eff'] for e in eps]),
        mistake=np.concatenate([e['mistake'] for e in eps]), ee_act=np.concatenate([e['ee_act'] for e in eps]),
        ee_recon_err=np.array([e['recon_err'] for e in eps]),
        ep_len=lens, ep_start=start, ep_obs_start=obs_start,
        goal=np.stack([e['goal'] for e in eps]), goal_id=np.array([e['goal_id'] for e in eps]),
        demo=np.array([e['demo'] for e in eps]), seed=np.array([e['seed'] for e in eps]),
        quadrant=np.array([e['quadrant'] for e in eps]), success=np.array([e['success'] for e in eps]),
        success_step=np.array([e['success_step'] for e in eps]), speed=np.array([e['speed'] for e in eps]),
        meta=np.array(dict(env=ENV_ID, p_mistake=a.p_mistake, seed=a.seed, goals=a.goals, demos=a.demos,
                           shard=a.shard, shards=a.shards, ocbench=getattr(ocbench, '__version__', '?'))),
    )
    print(f'saved {a.out}: {len(eps)} episodes, {lens.sum()} steps, success {np.mean([e["success"] for e in eps]):.3f}')


if __name__ == '__main__':
    main()

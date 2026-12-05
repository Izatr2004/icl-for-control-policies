"""Collect scripted (Jimmy's LowStall/Robust) Push-T demos in MuJoCo, ICL format.
usage: collect_mj.py OUT.npz --quadrants 1 2 3 --goals G --episodes E --horizon 250 --goal-seed S --demo-seed D [--ctl LowStall]
Saves obs [G,E,T,43] (goal in cols 41,42), actions [G,E,T,7], first_success_step, success_at_end, final_overlap, goal_xy, goal_quadrant."""
import sys, os, argparse, time, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("MJ_ENV_DIR", "../../experiments/mujoco_push_t")); sys.path.insert(0, HERE)
import numpy as np
from multiprocessing import Pool

CENTER = np.array([.44, 0.]); SIGNS = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]])

def sample_goals(n, quadrants, seed):
    rng = np.random.default_rng(seed)
    q = rng.choice(quadrants, n)
    return CENTER + SIGNS[q - 1] * rng.uniform([.025, .035], [.095, .17], size=(n, 2)), q

def episode(job):
    ctl_name, horizon, goal, seed, noise = job
    rng = np.random.default_rng(int(seed) + 7919)
    from env import PushT; import scripted_fast
    env = PushT(horizon=horizon)
    obs, info = env.reset(seed=int(seed), options=dict(goal_xy=goal))
    ctl = getattr(scripted_fast, ctl_name)(env, int(seed) + 1)
    O, A = [], []; first = 0; t = 0; done = False
    while not done:
        a = np.clip(ctl.act(obs, env.get_reset_info()), -1, 1).astype(np.float32)
        O.append(obs.astype(np.float32)); A.append(a)
        ex = np.clip(a + noise * rng.standard_normal(7), -1, 1).astype(np.float32) if noise else a
        obs, _, te, tr, info = env.step(ex); t += 1
        if not first and info["success"]: first = t
        done = te or tr
    env.close()
    O, A = np.stack(O)[:horizon], np.stack(A)[:horizon]
    return O, A, first if first <= horizon else 0, bool(info["success"]), float(info["overlap"])

def main():
    p = argparse.ArgumentParser()
    p.add_argument("out"); p.add_argument("--quadrants", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--goals", type=int, default=64); p.add_argument("--episodes", type=int, default=8)
    p.add_argument("--horizon", type=int, default=250); p.add_argument("--goal-seed", type=int, default=11)
    p.add_argument("--demo-seed", type=int, default=1_000_000); p.add_argument("--ctl", default="LowStall")
    p.add_argument("--noise", type=float, nargs="+", default=[0.0], help="per-episode action noise std, cycled over episodes (DART: noisy executed, clean recorded)")
    p.add_argument("--procs", type=int, default=os.cpu_count())
    a = p.parse_args()
    goals, quads = sample_goals(a.goals, a.quadrants, a.goal_seed)
    jobs = [(a.ctl, a.horizon, goals[g], a.demo_seed + g * a.episodes + e, a.noise[e % len(a.noise)]) for g in range(a.goals) for e in range(a.episodes)]
    t0 = time.time()
    with Pool(a.procs) as pool: res = pool.map(episode, jobs, chunksize=4)
    G, E, T = a.goals, a.episodes, a.horizon
    obs = np.stack([r[0] for r in res]).reshape(G, E, T, -1); act = np.stack([r[1] for r in res]).reshape(G, E, T, -1)
    first = np.array([r[2] for r in res]).reshape(G, E); end = np.array([r[3] for r in res]).reshape(G, E)
    fo = np.array([r[4] for r in res], np.float32).reshape(G, E)
    np.savez(a.out, obs=obs, actions=act, first_success_step=first, success_at_end=end, final_overlap=fo,
             goal_xy=goals.astype(np.float32), goal_quadrant=quads)
    meta = dict(vars(a), success_once=float((first > 0).mean()), success_at_end=float(end.mean()), seconds=round(time.time() - t0))
    open(a.out.replace(".npz", ".json"), "w").write(json.dumps(meta, indent=2)); print(meta)

if __name__ == "__main__": main()

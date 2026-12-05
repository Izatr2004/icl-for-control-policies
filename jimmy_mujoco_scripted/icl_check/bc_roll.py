import sys, os
sys.path.insert(0, os.environ.get("MJ_ENV_DIR", "../../experiments/mujoco_push_t")); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np; from scipy.special import erf; from multiprocessing import Pool
from collect_mj import sample_goals
n = dict(np.load(sys.argv[1] if len(sys.argv) > 1 else "bc_net.npz")); L = sum(k.startswith("w") for k in n)
mu, sd, H, T, N = n["mu"], n["sd"], int(n["hist"]), int(n["T"]), int(n["n_eval"])
def f(x):
    x = (x - mu) / sd
    for i in range(L):
        x = x @ n[f"w{i}"] + n[f"b{i}"]
        if i < L - 1: x = 0.5 * x * (1 + erf(x / np.sqrt(2)))
    return x.clip(-1, 1)
def run(j):
    from env import PushT
    g = GOALS[j]; env = PushT(horizon=T); obs, _ = env.reset(seed=7_300_000 + j, options=dict(goal_xy=g))
    hist = [np.zeros(7, np.float32)] * H; done = False; so = False
    while not done:
        act = f(np.concatenate([obs] + hist[::-1]) if H else obs)
        if H: hist = (hist + [act.astype(np.float32)])[-H:]
        obs, _, te, tr, info = env.step(act); so |= info["success"]; done = te or tr
    env.close(); return so, info["success"], info["overlap"]
GOALS, _ = sample_goals(N, [1, 2, 3], 13)
if __name__ == "__main__":
    with Pool(2) as p: r = np.array(p.map(run, range(N)))
    print(f"BC closed loop ({N} fresh Q1-Q3 goals): success-once {r[:,0].mean():.1%}  at end {r[:,1].mean():.1%}  mean final overlap {r[:,2].mean():.2f}")

"""Fast scripted-controller evaluation: same seeds as collect.py, no files. Usage:
   feval.py MODULE:CLASS HORIZON SEED [SEED...]  -> per-episode stats + summary"""
import sys, json, importlib, collections
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, "/home/claude/mj/experiments/mujoco_push_t"); sys.path.insert(0, "/home/claude/mj/work")
from env import PushT

def run(job):
    spec, horizon, seed, q, idx = job
    mod, cls = spec.split(":"); Ctl = getattr(importlib.import_module(mod), cls)
    env = PushT(horizon=horizon); env.quadrants = (q,)
    s = seed + 10000 * q + idx
    obs, info = env.reset(seed=s); ctl = Ctl(env, s + 1)
    stages = collections.Counter(); first = None; t = 0; done = False; ov = []
    while not done:
        a = np.clip(ctl.act(obs, env.get_reset_info()), -1, 1).astype(np.float32)
        stages[getattr(ctl, "stage", "?")] += 1
        obs, _, term, trunc, info = env.step(a); t += 1; ov.append(info["overlap"])
        if first is None and info["overlap"] >= .9: first = t
        done = term or trunc
    env.close()
    return dict(q=q, seed=s, once=first is not None, end=bool(info["success"]), first=first,
                plans=getattr(ctl, "plans", None), peak=max(ov), final=ov[-1], stages=dict(stages))

if __name__ == "__main__":
    spec, horizon = sys.argv[1], int(sys.argv[2]); seeds = [int(x) for x in sys.argv[3:]]
    jobs = [(spec, horizon, s, q, i) for s in seeds for q in (1, 2, 3, 4) for i in range(25)]
    with Pool(2) as p: rows = p.map(run, jobs, chunksize=4)
    n = len(rows); once = sum(r["once"] for r in rows); end = sum(r["end"] for r in rows)
    out = dict(spec=spec, horizon=horizon, n=n, once=once, end=end,
               per_q_end={q: sum(r["end"] for r in rows if r["q"] == q) for q in (1, 2, 3, 4)})
    json.dump(rows, open(f"/tmp/feval_{spec.replace(':','_')}_{horizon}.json", "w"))
    print(json.dumps(out))

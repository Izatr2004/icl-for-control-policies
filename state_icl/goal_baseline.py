"""Goal-estimate baseline: read the goal off the demos, then run the goal-seeing teacher with that estimate.

For each test goal, the estimate is the mean final T position (x, y) over the first k demos in the same
support order the transformer's evaluation uses (successful first; pusht_icl.eval_support_order, seed 0,
pool of 8). k = 0 uses the mean of the training goals (no information about the goal). The teacher gets its
normal 31-number state with the goal fields replaced by the estimate; the environment still scores the true
goal. Same 4 starts per goal, eval seeds and env size as `pusht_icl.py eval`, so rows compare one to one.

    python goal_baseline.py --teacher ppo=ppo:teachers/ppo.pt --data DATA --out OUT
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import pusht_icl as icl

GOAL_XY = [21, 22]       # extra/goal_pos x, y in the 31-number state
T_XY = [24, 25]          # extra/obj_pose x, y (the T's position)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--teacher", required=True, help="name=kind:path (data: <split>_<name>.npz)")
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--splits", nargs="+", default=["test_in", "test_q4"])
    p.add_argument("--ks", type=int, nargs="+", default=[0, 1, 2, 4, 8])
    p.add_argument("--starts", type=int, default=4)
    p.add_argument("--n-support-eps", type=int, default=8)
    p.add_argument("--num-envs", type=int, default=512)
    p.add_argument("--sim-backend", default="physx_cuda")
    p.add_argument("--goals", type=int, default=0, help="first n goals per split (0 = all; tests)")
    args = p.parse_args()

    name, kind, path = icl.parse_teacher(args.teacher)
    env = icl.make_env(args.num_envs, sim_backend=args.sim_backend)
    dev = env.unwrapped.device
    teacher = icl.load_teacher(kind, path, dev)
    train_goals = np.load(Path(args.data) / f"train_{name}.npz")["goal_xy"]
    centroid = train_goals.mean(0)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    results = {"teacher": args.teacher, "estimator": "mean final T (x, y) over the first k context demos; "
               "k = 0: mean of the training goals", "starts_per_goal": args.starts, "splits": {}}

    for split in args.splits:
        d = np.load(Path(args.data) / f"{split}_{name}.npz")
        success = (d["first_success_step"] > 0)
        G = len(d["goal_xy"])
        bank = argparse.Namespace(G=G, success_np=success)          # what eval_support_order reads
        order = icl.eval_support_order(bank, args.n_support_eps, seed=0)
        final_t = d["obs"][:, :, -1, :][..., T_XY]                  # [G, E, 2] T position at the last step
        goals = list(range(min(G, args.goals or G)))
        job_idx = np.repeat(goals, args.starts)
        job_goals = torch.as_tensor(d["goal_xy"][job_idx])
        quads = torch.as_tensor(d["goal_quadrant"][job_idx])
        seed = icl.SPLITS[split]["eval_seed"]

        ref = icl.run_jobs(env, job_goals, lambda o, j: teacher.act(o), seed)
        rows = {"expert_true_goal": icl.summarize(ref, quads)}
        for k in args.ks:
            if k == 0:
                est = np.repeat(centroid[None], G, 0)
            else:
                est = np.stack([final_t[g, order[g][:k]].mean(0) for g in range(G)])
            err = np.linalg.norm(est - d["goal_xy"], axis=1)[goals]
            est_t = torch.as_tensor(est[job_idx], dtype=torch.float32, device=dev)

            def policy(o, j, est_t=est_t):
                o = o.clone()
                o[:, GOAL_XY] = est_t[j.to(o.device)]
                return teacher.act(o)

            r = icl.run_jobs(env, job_goals, policy, seed)
            assert torch.allclose(r["obs0"][:, :21], ref["obs0"][:, :21], atol=1e-4), "starts differ"
            s = rows[f"estimate_k{k}"] = icl.summarize(r, quads)
            s["goal_error_cm_mean"] = float(err.mean() * 100)
            s["goal_error_cm_median"] = float(np.median(err) * 100)
            print(f"[goal-estimate {name}] {split:>8} k={k}  success {s['success_once']:.1%} "
                  f"(at end {s['success_at_end']:.1%})  goal error {s['goal_error_cm_mean']:.2f} cm mean, "
                  f"{s['goal_error_cm_median']:.2f} cm median", flush=True)
        print(f"[goal-estimate {name}] {split:>8} expert (true goal) success "
              f"{rows['expert_true_goal']['success_once']:.1%} (at end {rows['expert_true_goal']['success_at_end']:.1%})",
              flush=True)
        results["splits"][split] = {"goals_evaluated": len(goals), "closed_loop": rows}
        (out / "goal_baseline.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

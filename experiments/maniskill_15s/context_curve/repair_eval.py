"""Matched 15-second ManiSkill trials and a CPU-to-GPU demonstration replay audit."""
import argparse
import numpy as np
import torch
from collect import read_rows, restore, sim_env
from evaluate import wrong_goals
from protocol import EPISODES, QUERY_STARTS, STEPS, group_file, groups, write_json
from repair_schedule import REPAIR


class Cohort:
    def __init__(self, split, *, group_list=None, starts_archive=None, support_size=None, query_count=None):
        fresh = split in ("fresh-id","fresh-q4")
        if fresh:
            from repair_confirmation import SUPPORT, STARTS, fresh_groups, path
        self.groups = [g for g in (fresh_groups() if fresh else groups()) if g.split == split]
        self.ids = (np.arange(16, 24) if split == "val"
                    else np.arange(EPISODES, EPISODES + QUERY_STARTS))
        if fresh:
            self.ids = np.arange(SUPPORT, SUPPORT+STARTS)
        if group_list is not None:
            self.groups=group_list
            self.ids=np.arange(support_size,support_size+query_count)
        self.n = len(self.groups) * len(self.ids)
        self.gid = np.repeat(np.arange(len(self.groups)), len(self.ids))
        self.xy = np.asarray([g.xy for g in self.groups], dtype=np.float32)[self.gid]
        rows = []
        for g in self.groups:
            if fresh or starts_archive is not None:
                file=starts_archive(g) if starts_archive is not None else path("starts",g)
                with np.load(file) as d:
                    rows.append({k:d[k][self.ids] for k in d})
            else:
                rows.append(read_rows(g, self.ids))
        self.rows = {key: np.concatenate([r[key] for r in rows]) for key in rows[0]}
        self.seeds = np.concatenate([g.seed + self.ids for g in self.groups])
        # Validation uses separate support and query slots, 16 available supports there.
        support_n = 16 if split == "val" else EPISODES
        if fresh:
            support_n = SUPPORT
        if support_size is not None:
            support_n=support_size
        self.order = np.stack([np.random.default_rng(int(s) + 405380).permutation(support_n)
                               for s in self.seeds])
        self.wrong = wrong_goals(self.groups)


@torch.inference_mode()
def diagnose():
    cohort = Cohort("val")
    states, actions, overlaps = [], [], []
    for g in cohort.groups:
        with np.load(group_file("script", g)) as d:
            states.append(np.concatenate((d["obs"][cohort.ids], d["final_obs"][cohort.ids, None]), axis=1))
            actions.append(d["action"][cohort.ids])
            overlaps.append(d["overlap"][cohort.ids])
    states, acts, cpu_ov = (torch.from_numpy(np.concatenate(a)).cuda() for a in (states, actions, overlaps))
    env = sim_env(cohort.n, "script")
    try:
        obs, reset_error = restore(env, cohort.rows, cohort.xy)
        cpu = states[:, 0]
        metrics = {"initial_physical_max_abs_error": reset_error,
                   "initial_opposite_tcp_quaternion_fraction": float(((obs[:,17:21]*cpu[:,17:21]).sum(1)<0).float().mean()),
                   "initial_opposite_T_quaternion_fraction": float(((obs[:,27:31]*cpu[:,27:31]).sum(1)<0).float().mean()),
                   "starts": cohort.n, "replay_by_tick": {}}
        for t in range(STEPS):
            obs, _, _, trunc, info = env.step(acts[:, t])
            if t+1 in (1, 8, 30, 60, 100, 300):
                ref = states[:, t+1]
                metrics["replay_by_tick"][t+1] = {
                    "tip_difference_cm": float((obs[:, 14:17]-ref[:, 14:17]).norm(dim=-1).mean()*100),
                    "T_difference_cm": float((obs[:, 24:26]-ref[:, 24:26]).norm(dim=-1).mean()*100),
                    "cpu_above_threshold": int((cpu_ov[:,t]>=.9).sum()),
                    "gpu_above_threshold": int(info["success"].sum())}
        assert trunc.all() and torch.equal(env.unwrapped.pseudo_render_intersection() >= .9, info["success"])
        print(metrics, flush=True)
        write_json(REPAIR / "replay.json", metrics)
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage")
    parser.add_argument("variant", nargs="?")
    parser.add_argument("seed", nargs="?", type=int)
    parser.add_argument("--split", choices=("id","q4"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.stage == "diagnose":
        diagnose()
    else:
        from repair_train import test
        test(args.variant, args.seed, (args.split,) if args.split else ("id","q4"))

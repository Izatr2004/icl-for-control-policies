"""Collect additional resets from the same direct teacher on the original training goals."""
import argparse
import fcntl
import json

import numpy as np

from benchmark import write
from data import episode_seed, goal_for, groups, save_group
from delta_control import DeltaXY
from direct15.icl_data import trial
from direct15.icl_sources import BC, SCRIPT_NAME, load_teacher, resolve


EXTRA = BC.base / "extra-train"


def audit(rounds,source=BC):
    extra=source.base/"extra-train"
    seen=set()
    reserved=set()
    for split in ("validation","test-in","test-q4"):
        for q,i in groups(split):
            reserved.update(episode_seed(split,q,i,slot) for slot in range(4))
    finished=trajectories=descent=0
    for q,i in groups("train"):
        name=f"q{q}-{i:03d}.npz"
        sources=[(source.base/"train"/name,range(3))]
        sources.extend((extra/f"round-{j}"/name,range(10+3*j,13+3*j)) for j in range(rounds))
        for path,slots in sources:
            with np.load(path) as d:
                seeds=[episode_seed("train",q,i,s) for s in slots]
                if (str(d["checkpoint_sha256"])!=source.sha256 or not np.array_equal(d["seeds"],seeds)
                        or not np.array_equal(d["goal_xy"],goal_for("train",q,i))
                        or seen.intersection(seeds) or reserved.intersection(seeds)):
                    raise ValueError(f"Unmatched source, goals or reset seeds in {path}")
                state,action=d["state"],d["action"]
                if (state.shape!=(3,150,9) or action.shape!=(3,150,3) or not np.isfinite(state).all()
                        or not np.isfinite(action).all() or np.max(np.abs(action))>1.00001
                        or not np.isin(action[...,2],[-1.,1.]).all()):
                    raise ValueError(f"Invalid physical states or motor labels in {path}")
                high=action[...,2]>0
                descent+=int((high[:,:-1]&~high[:,1:]).sum())
                seen.update(seeds)
                trajectories+=len(seeds)
                finished+=int(d["finished"].sum())
    report=dict(teacher_sha256=source.sha256,rounds=rounds,goals=72,trajectories=trajectories,
                commands=trajectories*150,finished=finished,descents=descent,
                unique_training_seeds=len(seen),overlap_with_original_evaluation_seeds=0)
    write(extra/f"audit-{rounds}.json",report)
    return report


def main(rounds,source=BC):
    if json.loads((source.base/"complete.json").read_text())["sha256"]!=source.sha256:
        raise ValueError("Base data came from a different teacher")
    extra=source.base/"extra-train"
    extra.mkdir(parents=True, exist_ok=True)
    with (extra/"collector.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        actor = load_teacher(source)
        env = DeltaXY("state","full")
        try:
            for index in range(rounds):
                slots = list(range(10+3*index, 13+3*index))
                for q, i in groups("train"):
                    path = extra/f"round-{index}"/f"q{q}-{i:03d}.npz"
                    if path.exists():
                        with np.load(path) as saved:
                            if str(saved["checkpoint_sha256"])!=source.sha256:
                                raise ValueError(f"Different teacher in {path}")
                        continue
                    trajectories = [trial(env, actor, "train", q, i, s) for s in slots]
                    arrays = {k:np.stack([r[k] for r in trajectories]) for k in
                              ("state","action","overlap","reached","finished","physics_sha256")}
                    save_group(path, **arrays, seeds=np.array([episode_seed("train",q,i,s) for s in slots]),
                               checkpoint_sha256=source.sha256, quadrant=q, index=i, goal_xy=goal_for("train",q,i))
                write(extra/f"round-{index}"/"complete.json",
                      dict(teacher_sha256=source.sha256,split="train",slots=slots,goals=72,episodes=216))
                print("completed 216 extra teacher trajectories",index,flush=True)
            audit(rounds,source)
        finally:
            env.close()


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rounds",type=int,default=4,choices=range(1,30))
    p.add_argument("--audit-only",action="store_true")
    p.add_argument("--source",choices=(BC.name,SCRIPT_NAME),default=BC.name)
    args=p.parse_args()
    source=resolve(args.source)
    if args.audit_only:print(audit(args.rounds,source))
    else:main(args.rounds,source)

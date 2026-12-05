"""Test whether the visible demonstration endpoints and direct-teacher motor data suffice for control."""
import argparse
from pathlib import Path
import tempfile

import numpy as np

from benchmark import write
from data import episode_seed, student_state
from delta_control import DeltaXY
from direct15.icl_data import BASE, FROZEN_SHA, ROOT, SOURCE
from direct15.icl_extra_rollouts import EXTRA
from intent_memory import IntentMemory


OUT=ROOT/"student"/SOURCE/"endpoint-clone"


def relative(state,anchor):
    return np.concatenate((5*state[...,7:9],10*state[...,2:3],
                           5*(anchor-state[...,3:5]),state[...,5:7]),axis=-1).astype(np.float32)


def fit(rounds):
    sources=[]
    anchors=[]
    with tempfile.TemporaryDirectory(prefix="icl-endpoint-") as tmp:
        fitted=[]
        for base in sorted((BASE/"train").glob("q*-*.npz")):
            files=[base]+[EXTRA/f"round-{n}"/base.name for n in range(rounds)]
            xs,ys=[],[]
            for p in files:
                with np.load(p) as d:
                    if str(d["checkpoint_sha256"])!=FROZEN_SHA:raise ValueError("Unexpected training source")
                    xs.append(d["state"]);ys.append(d["action"])
                    sources.extend(d["seeds"].tolist())
            x,y=np.concatenate(xs),np.concatenate(ys)
            end=x[:,-1,3:5]
            anchors.append(np.median(end,axis=0))
            for e in range(len(y)):
                goal=np.median(np.delete(end,e,axis=0),axis=0)
                p=Path(tmp)/f"{base.stem}-{e}.npz"
                np.savez(p,obs_state=relative(x[e],goal),action=y[e])
                fitted.append(p)
        if len(set(sources))!=len(sources):raise ValueError("Overlapping training episode seeds")
        policy=IntentMemory(fitted)
    return policy,np.mean(anchors,axis=0),sources


def evaluate(policy,prior,split,conditions):
    files=sorted((BASE/split).glob("q*-*.npz"))
    groups={}
    for p in files:
        with np.load(p) as d:
            groups[int(d["quadrant"]),int(d["index"])]=(d["state"][:2,-1,3:5].mean(axis=0),d["goal_xy"])
    records=[]
    env=DeltaXY("state","full")
    try:
        for (q,i),(correct,goal) in groups.items():
            indices=sorted(j for quad,j in groups if quad==q)
            wrong=groups[q,indices[(indices.index(i)+1)%len(indices)]][0]
            for condition in conditions:
                anchor={"correct":correct,"wrong":wrong,"none":prior}[condition]
                seed=episode_seed(split,q,i,3)
                env.unwrapped.quadrants=(q,)
                env.reset(seed=seed,options={"goal_xy":goal})
                policy.reset()
                peak=0.
                low=0
                contact=moved=False
                for t in range(150):
                    a=policy.act(relative(student_state(env.unwrapped),anchor))
                    _,_,term,trunc,info=env.step(a)
                    if bool(term or trunc)!=(t==149):raise ValueError("Unexpected horizon")
                    low+=int(a[2]<=0);contact|=bool(info["contact"]);moved|=bool(info["displacement"]>.02)
                    peak=max(peak,float(info["peak"]))
                records.append(dict(seed=seed,quadrant=q,index=i,condition=condition,low_ticks=low,
                                    contact=contact,moved=moved,peak=peak,reached=peak>=.9,finished=bool(info["success"])))
    finally:env.close()
    return records


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rounds",type=int,choices=range(5),default=1)
    args=p.parse_args()
    out=OUT/f"rounds-{args.rounds}"
    out.mkdir(exist_ok=True,parents=True)
    policy,prior,seeds=fit(args.rounds)
    write(out/"training.json",dict(algorithm="Separately fitted non-neural motor clone with mean demonstrated endpoint",
          source=FROZEN_SHA,train_seeds=seeds,prior=prior.tolist(),train_goals="Q1–Q3",
          train_input="Teacher-generated physical observations and actions; leave-one-episode-out terminal position median."))
    r=evaluate(policy,prior,"validation",("correct","wrong","none"))
    totals={}
    for c in ("correct","wrong","none"):
        group=[x for x in r if x["condition"]==c]
        totals[c]={k:sum(x[k] for x in group) for k in ("contact","moved","reached","finished","low_ticks")}
    write(out/"development.json",dict(summary=totals,rows=r))
    print(totals,flush=True)

"""Collect corrective direct motor labels on states actually visited by the student, on training goals."""
import argparse
import hashlib
import json

from camera_runtime import use_collector_runtime
use_collector_runtime()

import numpy as np
import torch

from benchmark import write
from data import episode_seed, goal_for, save_group, student_state
from delta_control import DeltaXY
from direct15.icl_chunk_policy import Actor, HORIZON, SUPPORT
from direct15.icl_chunk_train import OUT, load
from direct15.icl_data import BASE, FROZEN_SHA, MANIFEST
from validate_intent import load_frozen


CORRECTIONS=BASE/"corrective-train"


def audit():
    spec=json.loads((CORRECTIONS/"complete.json").read_text())
    student_digest=hashlib.sha256((OUT/"step-3200.pt").read_bytes()).hexdigest()
    if spec["teacher_sha256"]!=FROZEN_SHA or spec["student_sha256"]!=student_digest:
        raise ValueError("Corrective source has changed")
    counts=dict(episodes=0,teacher_commands=0,student_prefix_commands=0,
                below_threshold_at_handoff=0,below_threshold_then_finished=0,finished=0)
    seeds=set()
    for p in sorted(CORRECTIONS.glob("q*.npz")):
        with np.load(p) as d:
            q,i=int(d["quadrant"]),int(d["index"])
            expected=[episode_seed("train",q,i,n) for n in spec["slots"]]
            switch=d["switch"]
            mask=d["teacher_mask"]
            if (not np.array_equal(mask,np.arange(HORIZON)[None,:]>=switch[:,None])
                    or not np.array_equal(d["seeds"],expected) or seeds.intersection(expected)
                    or str(d["checkpoint_sha256"])!=FROZEN_SHA or str(d["student_sha256"])!=student_digest):
                raise ValueError(f"Inconsistent corrective trajectory group {p}")
            if not np.isfinite(d["action"]).all() or not np.all(np.isin(d["action"][...,2],[-1.,1.])):
                raise ValueError(f"Invalid executed actions in {p}")
            seeds.update(expected)
            below=d["overlap"][np.arange(len(switch)),switch-1]<.90
            counts["episodes"]+=len(switch)
            counts["teacher_commands"]+=int(mask.sum())
            counts["student_prefix_commands"]+=int((~mask).sum())
            counts["below_threshold_at_handoff"]+=int(below.sum())
            counts["below_threshold_then_finished"]+=int((below&d["finished"]).sum())
            counts["finished"]+=int(d["finished"].sum())
    if len(seeds)!=216:raise ValueError("Incomplete corrective collection")
    write(CORRECTIONS/"audit.json",dict(**counts,teacher_sha256=FROZEN_SHA,student_sha256=student_digest))
    return counts


@torch.inference_mode()
def collect():
    checkpoint=OUT/"step-3200.pt"
    digest=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    CORRECTIONS.mkdir(exist_ok=True)
    design=dict(student_sha256=digest,teacher_sha256=FROZEN_SHA,split="train",slots=[30,31,32],commit=1,
                schedule="Student starts; one switch sampled at ticks 15 through 90. Reset the frozen teacher's memory at handoff.",
                labels="Only the frozen teacher's actually executed motor commands after handoff are training targets.")
    spec=CORRECTIONS/"protocol.json"
    if spec.exists() and json.loads(spec.read_text())!=design:raise ValueError("Correction protocol changed")
    write(spec,design)
    if (CORRECTIONS/"complete.json").exists():return
    teacher=load_frozen(MANIFEST)
    student=load(checkpoint)
    env=DeltaXY("state","full")
    try:
        for source in sorted((BASE/"train").glob("q*-*.npz")):
            dest=CORRECTIONS/source.name
            if dest.exists():continue
            with np.load(source) as d:
                q,i=int(d["quadrant"]),int(d["index"])
                supports,actions=d["state"],d["action"]
            trials=[]
            for slot in design["slots"]:
                seed=episode_seed("train",q,i,slot)
                env.unwrapped.quadrants=(q,)
                obs,_=env.reset(seed=seed,options={"goal_xy":goal_for("train",q,i)})
                rng=np.random.default_rng(seed+83)
                ids=rng.choice(3,2,replace=False)
                actor=Actor(student,supports[ids[:,None],SUPPORT],actions[ids[:,None],SUPPORT],commit=1)
                switch=int(rng.integers(15,91))
                states=[];taken=[];overlap=[]
                for t in range(HORIZON):
                    s=student_state(env.unwrapped)
                    if t==switch:teacher.reset()
                    a=actor(s) if t<switch else teacher.act(obs)
                    states.append(s);taken.append(a.copy())
                    obs,_,term,trunc,info=env.step(a)
                    if bool(term or trunc)!=(t==HORIZON-1):raise ValueError("Incorrect horizon")
                    overlap.append(info["overlap"])
                trials.append(dict(state=np.asarray(states,np.float32),action=np.asarray(taken,np.float32),
                                   overlap=np.asarray(overlap,np.float32),finished=bool(info["success"]),seeds=seed,
                                   switch=switch,teacher_mask=np.arange(HORIZON)>=switch))
            save_group(dest,**{k:np.stack([r[k] for r in trials]) for k in trials[0]},
                       quadrant=q,index=i,checkpoint_sha256=FROZEN_SHA,student_sha256=digest)
        write(CORRECTIONS/"complete.json",dict(groups=72,episodes=216,**design))
    finally:env.close()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--audit-only",action="store_true")
    torch.set_num_threads(1)
    if not p.parse_args().audit_only:collect()
    print(audit(),flush=True)

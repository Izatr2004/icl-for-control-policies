"""One fresh paired confirmation of a validation-selected, single-action numerical ICL student."""
import argparse
import hashlib
import json
from pathlib import Path

from camera_runtime import use_collector_runtime
use_collector_runtime()
import numpy as np
import torch

from benchmark import write
from data import save_group
from delta_control import DeltaXY
from env import CENTER,SIGNS
from direct15 import icl_chunk_train as clean
from direct15 import icl_corrective_train as recovery
from direct15.icl_chunk_policy import Actor,SUPPORT
from direct15.icl_data import FROZEN_SHA,trial
from direct15.icl_sources import BC, SCRIPT_NAME, load_teacher, resolve
from direct15.icl_transition import score_episode,summarize
from state_student import wrong_context


OUT=clean.OUT.parent/"confirmation"
SPLITS={"fresh-in":((1,2,3),8),"fresh-q4":((4,),24)}
CONDITIONS=("correct","wrong","none")
DESIGN=dict(teacher=FROZEN_SHA,goal_seed_base=2_030_000_000,reset_seed_base=2_040_000_000,
    group_offset="10000 * quadrant + 100 * within-quadrant index",
    splits={"fresh-in":"8 independent new goals per training quadrant","fresh-q4":"24 independent new goals in Q4"},
    episodes="Two independent demonstrations per goal; separate query reset at slot 3, identical for all policies.",
    selection="Single-action clean and recovery transformers only. Rank on original validation finishes, reaches, mean peak, contacts. Break ties in favor of clean. Freeze before fresh evaluation.",
    metrics="Finish at 150 ticks is primary. Peak reach, contacts and paired discordant finishes compared with wrong and empty prompts are secondary.")


def register(source=BC):
    out=source.student/OUT.name
    out.mkdir(exist_ok=True,parents=True)
    protocol=out/"protocol.json"
    design=dict(DESIGN,teacher=source.sha256)
    if source.name==SCRIPT_NAME:
        design.update(source=source.name,selection="Freeze the clean single-action snapshot selected on original Q1–Q3 validation before scoring the fresh cohorts.")
    if protocol.exists() and json.loads(protocol.read_text())!=design:
        raise ValueError("Confirmation design changed")
    write(protocol,design)


def collect(source=BC):
    policy=load_teacher(source)
    out=source.student/OUT.name
    env=DeltaXY("state","full")
    try:
        for split,(quadrants,count) in SPLITS.items():
            for q in quadrants:
                for i in range(count):
                    path=out/split/f"q{q}-{i:03d}.npz"
                    if path.exists():
                        with np.load(path) as d:
                            if str(d["checkpoint_sha256"])!=source.sha256:
                                raise ValueError(f"Different teacher in {path}")
                        continue
                    offset=q*10000+i*100
                    rng=np.random.default_rng(DESIGN["goal_seed_base"]+offset)
                    goal=CENTER+SIGNS[q-1]*rng.uniform([.025,.035],[.095,.17])
                    def run(slot,record):
                        seed=DESIGN["reset_seed_base"]+offset+slot
                        return trial(env,policy,split,q,i,slot,record,reset_seed=seed,target=goal)
                    supports=[run(slot,True) for slot in (0,1)]
                    ceiling=run(3,False)
                    save_group(path,state=np.stack([x["state"] for x in supports]),
                        action=np.stack([x["action"] for x in supports]),quadrant=q,index=i,goal_xy=goal,
                        seeds=[x["seed"] for x in supports],query_seed=ceiling["seed"],teacher_finished=ceiling["finished"],
                        teacher_reached=ceiling["reached"],checkpoint_sha256=source.sha256)
            print("fresh teacher supports and query ceilings collected",split,flush=True)
        write(out/"data-complete.json",{"groups":48,"support_episodes":96,"query_episodes":48,"source":source.sha256})
    finally:env.close()


def freeze(source=BC):
    if source.name==SCRIPT_NAME:
        rank,path,digest=clean.select(source.student/clean.OUT.name,clean.MILESTONES,"-one")
        return dict(path=str(path),sha256=digest,validation_finishes=rank[0],teacher_sha256=source.sha256,commit=1)
    candidates=[]
    for out,steps,suffix in ((clean.OUT,clean.MILESTONES,"-one"),(recovery.OUT,recovery.STAGES,"")):
        rank,path,digest=clean.select(out,steps,suffix)
        candidates.append(((*rank[:4],int(out==clean.OUT)),path,digest))
    rank,path,digest=max(candidates)
    return dict(path=str(path),sha256=digest,validation_finishes=rank[0],teacher_sha256=FROZEN_SHA,commit=1)


@torch.inference_mode()
def evaluate(selected=None,reports=None,actor_builder=None,*,source=BC):
    out=source.student/OUT.name
    if json.loads((out/"data-complete.json").read_text())["source"]!=source.sha256:
        raise ValueError("Fresh data came from a different teacher")
    if selected is None:selected=freeze(source)
    if reports is None:reports=out
    reports.mkdir(exist_ok=True,parents=True)
    lock=reports/"selected.json"
    if lock.exists() and json.loads(lock.read_text())!=selected:
        raise ValueError("Selected confirmation checkpoint changed")
    write(lock,selected)
    model=clean.load(Path(selected["path"]),source) if actor_builder is None else None
    env=DeltaXY("state","full")
    try:
        for split in SPLITS:
            dest=reports/f"{split}.json"
            if dest.exists():
                if json.loads(dest.read_text())["selection"]!=selected:
                    raise ValueError("Existing result used a different checkpoint")
                continue
            items=[]
            for path in sorted((out/split).glob("q*-*.npz")):
                with np.load(path) as d:items.append(dict(d))
            seeds={int(r["query_seed"]) for r in items}
            if len(seeds)!=24 or any(str(r["checkpoint_sha256"])!=source.sha256 for r in items):
                raise ValueError("Incomplete paired query cohort")
            records=[]
            for row in items:
                for cond in CONDITIONS:
                    src=wrong_context(items,row) if cond=="wrong" else row
                    k=0 if cond=="none" else 2
                    if actor_builder is None:
                        actor=Actor(model,src["state"][:k,SUPPORT],src["action"][:k,SUPPORT],commit=1)
                    else:
                        actor=actor_builder(src,k)
                    records.append(score_episode(env,row,actor,split,cond,reset_seed=int(row["query_seed"])))
            by={c:{r["seed"]:r for r in records if r["condition"]==c} for c in CONDITIONS}
            if any(set(cohort)!=seeds for cohort in by.values()):raise ValueError("Unpaired scores")
            contrasts={}
            for c in ("wrong","none"):
                diff=[int(by["correct"][s]["finished"])-int(by[c][s]["finished"]) for s in seeds]
                contrasts[c]=dict(correct_only=diff.count(1),control_only=diff.count(-1),net_finishes=sum(diff))
            totals={c:summarize(list(cohort.values())) for c,cohort in by.items()}
            write(dest,dict(selection=selected,summary=totals,paired=contrasts,rows=records,
                            teacher_finished=sum(int(r["teacher_finished"]) for r in items),
                            teacher_reached=sum(int(r["teacher_reached"]) for r in items)))
            print(split,totals,flush=True)
    finally:env.close()


def evaluate_pilot():
    from direct15.icl_student import OUT as pilot
    from direct15.icl_transition import GPTActor
    from state_student import SUPPORT as pilot_support,load as load_gpt
    selection=json.loads((pilot/"selection.json").read_text())
    path=pilot/selection["path"]
    if hashlib.sha256(path.read_bytes()).hexdigest()!=selection["sha256"]:
        raise ValueError("Original selected GPT checkpoint changed")
    model,ck=load_gpt(path)
    if ck["teacher_sha256"]!=FROZEN_SHA:raise ValueError("Pilot came from a different teacher")
    def build(src,k):
        return GPTActor(model,ck,src["state"][:k,pilot_support],src["action"][:k,pilot_support])
    selected=dict(path=str(path),sha256=selection["sha256"],teacher_sha256=FROZEN_SHA,
                  commit=1,study="Original unchanged direct motor GPT pilot, matched baseline.")
    evaluate(selected,pilot/"confirmation",build)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("register","collect","evaluate","pilot"))
    p.add_argument("--source",choices=(BC.name,SCRIPT_NAME),default=BC.name)
    args=p.parse_args()
    source=resolve(args.source)
    if args.mode=="pilot" and source!=BC:p.error("The archived pilot uses the BC teacher")
    torch.set_num_threads(1)
    register(source)
    if args.mode=="collect":collect(source)
    if args.mode=="evaluate":evaluate(source=source)
    if args.mode=="pilot":evaluate_pilot()

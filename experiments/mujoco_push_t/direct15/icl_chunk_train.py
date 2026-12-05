"""Train and evaluate the demonstration-conditioned direct motor transformer."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

if len(sys.argv)>1 and sys.argv[1] in ("dev","test"):
    from camera_runtime import use_collector_runtime
    use_collector_runtime()
import numpy as np
import torch

sys.path.append(str(Path(".local/mujoco-oc/venv/lib/python3.11/site-packages").resolve()))
from benchmark import write
from data import save_group
from direct15.icl_chunk_policy import Actor, ChunkStudent, DELTA, HORIZON, PAST, PREDICT, SUPPORT, UNIT, loss
from direct15.icl_data import FROZEN_SHA
from direct15.icl_sources import BC, SCRIPT_NAME, resolve
from direct15.icl_student import OUT as PILOT, rows
from direct15.icl_transition import score_episode, summarize
from delta_control import DeltaXY
from state_student import save, wrong_context


OUT=PILOT.parent/"context-motor-chunks"
MILESTONES=(600,1500,3200,6000,10000)
PROTOCOL=dict(teacher=FROZEN_SHA,train_snapshots=MILESTONES,episodes_by_training_stage=[216,432,648,1080],
              split="Only Q1–Q3 training goals. Retain failures. Additional resets use disjoint slots 10–21.",
              observations="Two trajectories with 25 state/action samples; nine physical query sensors only.",
              target="Six demonstrated motor commands; execute three then reobserve. Learned endpoint attention, motor transformer, learned mode and lift.",
              sampling="Oversample lift transitions, ongoing presses, active travel and terminal lift. Drop query action history on 25 percent of examples.",
              select="Validation finishes, reaches, mean peak, contacts, then earliest snapshot. Test one fixed candidate with correct/wrong/empty.",
              extra_stage="Use base episodes until 1500 updates; one extra round through 3200, two through 6000, four through 10000.")


def frame(xy,yaw):
    s,c=yaw[...,0],yaw[...,1]
    return np.stack((c*xy[...,0]+s*xy[...,1],-s*xy[...,0]+c*xy[...,1]),axis=-1)


class Dataset:
    def __init__(self,rounds, corrections=None, *, source=BC):
        samples=rows("train",source)
        self.s=np.stack([r["state"] for r in samples])
        self.a=np.stack([r["action"] for r in samples])
        self.finished=np.stack([r["finished"] for r in samples])
        for j in range(rounds):
            folder=source.base/"extra-train"/f"round-{j}"
            if json.loads((folder/"complete.json").read_text())["teacher_sha256"]!=source.sha256:
                raise ValueError("Additional training data came from a different teacher")
            xs,ys,fs=[],[],[]
            for row in samples:
                with np.load(folder/f"q{int(row['quadrant'])}-{int(row['index']):03d}.npz") as d:
                    if str(d["checkpoint_sha256"])!=source.sha256: raise ValueError("Different teacher")
                    xs.append(d["state"]);ys.append(d["action"]);fs.append(d["finished"])
            self.s=np.concatenate((self.s,np.stack(xs)),axis=1)
            self.a=np.concatenate((self.a,np.stack(ys)),axis=1)
            self.finished=np.concatenate((self.finished,np.stack(fs)),axis=1)
        self.clean_count=self.s.shape[1]
        self.corrected_pools=None
        if corrections is not None:
            protocol=json.loads((corrections/"complete.json").read_text())
            if protocol["split"]!="train" or protocol["teacher_sha256"]!=source.sha256:
                raise ValueError("Unexpected corrective data source")
            corrective=[]
            for row in samples:
                with np.load(corrections/f"q{int(row['quadrant'])}-{int(row['index']):03d}.npz") as data:
                    if str(data["checkpoint_sha256"])!=source.sha256 or str(data["student_sha256"])!=protocol["student_sha256"]:
                        raise ValueError("A corrective trajectory came from a different policy")
                    mask=data["teacher_mask"]
                    if not np.array_equal(mask,np.arange(HORIZON)[None,:]>=data["switch"][:,None]):
                        raise ValueError("Teacher labels must form an unbroken suffix")
                    corrective.append({key:data[key] for key in ("state","action","finished","teacher_mask")})
            self.s=np.concatenate((self.s,np.stack([x["state"] for x in corrective])),axis=1)
            self.a=np.concatenate((self.a,np.stack([x["action"] for x in corrective])),axis=1)
            self.finished=np.concatenate((self.finished,np.stack([x["finished"] for x in corrective])),axis=1)
            eligible=np.stack([x["teacher_mask"] for x in corrective])
        ticks=np.arange(HORIZON)
        high=self.a[...,2]>0.
        last_low=np.where(~high,ticks,-1).max(axis=-1,keepdims=True)
        self.park=ticks>last_low
        prev=np.concatenate((high[:,:,:1],high[:,:,:-1]),axis=2)
        categories=(prev&~high,~prev&high&~self.park,~prev&~high,prev&high&~self.park,self.park)
        self.pools=[np.argwhere(mask[:,:self.clean_count]) for mask in categories]
        if corrections is not None:
            self.corrected_pools=[np.argwhere(mask[:,self.clean_count:]&eligible)+[0,self.clean_count,0]
                                  for mask in categories]
            if any(len(pool)==0 for pool in self.corrected_pools):
                raise ValueError("Missing corrective motor phase")
        # For an active lift, the first subsequent press is a demonstrated location.
        next_low=np.minimum.accumulate(np.where(high,HORIZON,ticks)[...,::-1],axis=-1)[...,::-1]
        future=np.where(high&~self.park,next_low,ticks+4).clip(0,HORIZON-1)
        self.tip_target=self.s[...,:2]+DELTA*self.a[...,:2]
        future_target=np.take_along_axis(self.tip_target,future[...,None],axis=2)
        self.intent=frame((future_target-self.s[...,:2])/.12,self.s[...,5:7])

    def batch(self,rng,b,k,device,*,context_cache=None):
        def draw(pools,count):
            sizes=rng.multinomial(count,[.18,.10,.27,.27,.18])
            return np.concatenate([p[rng.integers(len(p),size=n)] for p,n in zip(pools,sizes)])
        if self.corrected_pools is None:
            triples=draw(self.pools,b)
        else:
            triples=np.concatenate((draw(self.pools,b-b//2),draw(self.corrected_pools,b//2)))
        g,e,t=triples[rng.permutation(b)].T
        possible=rng.random((b,self.clean_count))
        clean=e<self.clean_count
        possible[np.arange(b)[clean],e[clean]]=2.
        others=possible.argsort(axis=1)[:,:k]
        def supp(x):
            return x[g[:,None,None],others[:,:,None],SUPPORT]
        hist=(t[:,None]-PAST)
        previous=self.a[g[:,None],e[:,None],(hist-1).clip(0)].copy()
        previous[hist<1]=0
        previous[rng.random(b)<.25]=0
        future=(t[:,None]+np.arange(PREDICT)).clip(max=HORIZON-1)
        current=self.s[g,e,t]
        xy=frame((self.tip_target[g[:,None],e[:,None],future]-current[:,None,:2])/UNIT,current[:,None,5:7])
        batch=dict(history=self.s[g[:,None],e[:,None],hist.clip(0)],
                   old=self.s[g[:,None],e[:,None],(hist-1).clip(0)],previous=previous,
                   park=self.park[g,e,t],commands=np.concatenate((xy,self.a[g[:,None],e[:,None],future,2:]),axis=-1),
                   intent=self.intent[g,e,t],end=self.s[g,e,-1,3:5],finished=self.finished[g,e].astype(np.float32))
        if context_cache is None:
            batch.update(support=supp(self.s),support_actions=supp(self.a))
        elif k:
            features,empty=context_cache
            support=features[g[:,None],others]
            confidence=np.exp(support[...,2:]-support[...,2:].max(axis=1,keepdims=True))
            batch["anchor"]=(confidence*support[...,:2]).sum(axis=1)/confidence.sum(axis=1)
        else:
            batch["anchor"]=np.broadcast_to(context_cache[1],(b,2)).copy()
        return {name:torch.as_tensor(x,device=device) for name,x in batch.items()}


def progress(source=BC):
    p=source.student/OUT.name/"progress.json"
    return json.loads(p.read_text())["step"] if p.exists() else 0


def required_rounds(step):
    return 4 if step>=6000 else 2 if step>=3200 else 1 if step>=1500 else 0


@torch.inference_mode()
def cached_context(model, data, path, parent, device):
    if not path.exists():
        g,e=data.s.shape[:2]
        states=data.s[:,:,SUPPORT].reshape(g*e,1,len(SUPPORT),9)
        actions=data.a[:,:,SUPPORT].reshape(g*e,1,len(SUPPORT),3)
        features=[]
        for i in range(0,g*e,64):
            s=torch.as_tensor(states[i:i+64],device=device)
            a=torch.as_tensor(actions[i:i+64],device=device)
            center,confidence=model.context.demo_features(s,a)
            features.append(torch.cat((center,confidence),dim=-1).cpu().numpy())
        save_group(path,demonstrations=np.concatenate(features).reshape(g,e,3),
                   empty=model.context.empty.detach().cpu().numpy(),parent=parent)
    with np.load(path) as d:
        if str(d["parent"])!=parent or d["demonstrations"].shape!=(*data.s.shape[:2],3):
            raise ValueError("Cached demo encodings do not match the frozen training model and data")
        return d["demonstrations"],d["empty"]


def train(chunk,device,*,out=None,milestones=MILESTONES,initial=None,corrections=None,motor_only=False,source=BC):
    if out is None:out=source.student/OUT.name
    seed,lr=95381,.0004
    if initial is not None:
        seed,lr=615713,.00015
    if motor_only:
        seed,lr=87211,.00035
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    model=ChunkStudent().to(device)
    if motor_only:model.context.requires_grad_(False)
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.0001)
    resume=out/"resume.pt"
    step=0
    parent=None if initial is None else hashlib.sha256(initial.read_bytes()).hexdigest()
    if resume.exists():
        ck=torch.load(resume,map_location=device,weights_only=False)
        if ck["source"]!=source.sha256 or ck.get("parent")!=parent: raise ValueError("Source changed")
        model.load_state_dict(ck["model"]);opt.load_state_dict(ck["opt"])
        rng.bit_generator.state=ck["rng"];step=ck["step"]
    elif initial is not None:
        model.load_state_dict(load(initial,source).state_dict())
    if step>=milestones[-1]:return
    num=required_rounds(step) if corrections is None and not motor_only else 4
    if num and not (source.base/"extra-train"/f"round-{num-1}"/"complete.json").exists():
        print("Waiting for training-only data round",num,flush=True)
        return
    ds=Dataset(num,corrections,source=source)
    cache=cached_context(model,ds,out/"training-context.npz",parent,device) if motor_only else None
    target=min(step+chunk,next(s for s in milestones if s>step))
    for step in range(step+1,target+1):
        k=int(rng.choice([0,1,2],p=[.07,.13,.80]))
        objective=loss(model,ds.batch(rng,96,k,device,context_cache=cache),immediate=motor_only)
        opt.zero_grad(set_to_none=True)
        objective.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
    weights=dict(model=model.state_dict(),step=step,source=source.sha256,train_episodes=int(np.prod(ds.s.shape[:2])))
    if parent is not None:weights["parent"]=parent
    save(resume,dict(**weights,opt=opt.state_dict(),rng=rng.bit_generator.state))
    if step in milestones:save(out/f"step-{step}.pt",weights)
    write(out/"progress.json",dict(step=step,device=device,loss=float(objective.detach()),train_episodes=weights["train_episodes"]))
    print(step,device,float(objective.detach()),weights["train_episodes"],flush=True)


def load(path,source=BC):
    ck=torch.load(path,map_location="cpu",weights_only=True)
    if ck["source"]!=source.sha256:raise ValueError("Wrong teacher source")
    model=ChunkStudent().eval()
    model.load_state_dict(ck["model"])
    return model


@torch.inference_mode()
def score(model, items, split, conditions, commit, actor_type=Actor):
    records=[]
    env=DeltaXY("state","full")
    try:
        for row in items:
            for cond in conditions:
                support=wrong_context(items,row) if cond=="wrong" else row
                k=0 if cond=="none" else 2
                actor=actor_type(model,support["state"][:k,SUPPORT],support["action"][:k,SUPPORT],commit)
                records.append(score_episode(env,row,actor,split,cond))
    finally:env.close()
    return records


def dev(step,out=None,arms=((1,"-one"),(3,"")),*,source=BC):
    if out is None:out=source.student/OUT.name
    path=out/f"step-{step}.pt"
    model=load(path,source)
    for commit,suffix in arms:
        records=score(model,rows("validation",source),"validation",("correct",),commit)
        result=dict(summary=summarize(records),rows=records,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),commit=commit)
        write(out/f"development{suffix}-{step}.json",result)
        print("development",step,commit,result["summary"],flush=True)


def select(out, milestones, suffix):
    candidates=[]
    for step in milestones:
        r=json.loads((out/f"development{suffix}-{step}.json").read_text())
        s=r["summary"]
        candidates.append(((s["finished"],s["reached"],s["mean_peak"],s["contact"],-step),step,r["sha256"]))
    rank,step,sha=max(candidates)
    selected=out/f"step-{step}.pt"
    if hashlib.sha256(selected.read_bytes()).hexdigest()!=sha:raise ValueError("Selected checkpoint changed")
    return rank,selected,sha


def test(commit,suffix,out=None,milestones=MILESTONES,*,source=BC):
    if out is None:out=source.student/OUT.name
    rank,selected,sha=select(out,milestones,suffix)
    write(out/f"selection{suffix}.json",dict(step=-rank[-1],sha256=sha,commit=commit))
    model=load(selected,source)
    for split in ("test-in","test-q4"):
        conditions=("correct","wrong","none")
        result=score(model,rows(split,source),split,conditions,commit)
        totals={c:summarize([r for r in result if r["condition"]==c]) for c in conditions}
        write(out/f"{split}{suffix}.json",dict(summary=totals,rows=result,sha256=sha,commit=commit))
        print(split,totals,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("register","train","dev","test"))
    p.add_argument("--chunk",type=int,default=160)
    p.add_argument("--step",type=int,choices=MILESTONES)
    p.add_argument("--device",default="cpu",choices=("cpu","cuda"))
    p.add_argument("--source",choices=(BC.name,SCRIPT_NAME),default=BC.name)
    args=p.parse_args();torch.set_num_threads(1)
    source=resolve(args.source)
    out=source.student/OUT.name
    arms=((1,"-one"),) if source.name==SCRIPT_NAME else ((1,"-one"),(3,""))
    out.mkdir(parents=True,exist_ok=True)
    if args.mode=="register":
        design=json.loads(json.dumps(PROTOCOL))
        if source.name==SCRIPT_NAME:
            design.update(teacher=source.sha256,source=source.name,
                target="Predict six demonstrated motor commands. Execute the first and reobserve at 10 Hz.",
                init="Independent initialization from seed 95381; no teacher or student checkpoint.",
                select="Choose among the same five snapshots on Q1–Q3 validation by finishes, reaches, mean peak, contacts, then earliest. Freeze before tests.")
        proto=out/"protocol.json"
        if proto.exists() and json.loads(proto.read_text())!=design:raise ValueError("Protocol differs")
        write(proto,design)
    elif args.mode=="dev":dev(args.step,out,arms,source=source)
    elif args.mode=="test":
        for commit,suffix in arms:test(commit,suffix,out,source=source)
    else:train(args.chunk,args.device,out=out,source=source)

"""Goal-hidden numerical Transformer trained on one direct teacher's actual XY/lift decisions."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

if len(sys.argv)>1 and sys.argv[1] in ("evaluate","parity"):
    from camera_runtime import use_collector_runtime
    use_collector_runtime()

import numpy as np
import torch
from torch.nn import functional as F

sys.path.append(str(Path(".local/mujoco-oc/venv/lib/python3.11/site-packages").resolve()))
from data import episode_seed, HORIZON, STATE_DIM, student_state
from state_student import HISTORY, SUPPORT, load, new_model, records, sample, sample_arrays, save, tensor, wrong_context
from benchmark import write
from delta_control import DeltaXY
from direct15.icl_data import BASE, FROZEN_SHA, ROOT, SOURCE, trial
from direct15.icl_sources import BC


CONFIG=dict(width=64,layers=2,heads=4,steps=1000,batch=16,train_goals=24,dev_goals=4)
OUT=ROOT/"student"/SOURCE/"pilot"
CONDITIONS=("correct","wrong","none")


def rows(split,source=BC):
    items=records(source.name,split,data_folder=source.base.parent)
    if any(str(r["checkpoint_sha256"])!=source.sha256 for r in items):
        raise ValueError("Unexpected teacher source")
    return items


def objective(model,batch,mean,scale):
    s,a,q,y=[tensor(v,mean.device) for v in batch]
    output=model((s-mean)/scale,a,(q-mean)/scale)
    return F.mse_loss(output[:,:2],y[:,:2])+.15*F.binary_cross_entropy_with_logits(output[:,2],(y[:,2]>0).float())


def train(chunk,device):
    if (OUT/"trained.json").is_file():
        return
    training=sample_arrays(rows("train"))
    dev=sample_arrays(rows("validation"))
    states=training[0].reshape(-1,STATE_DIM)
    mean=tensor(states.mean(0,dtype=np.float64),device)
    scale=tensor(np.maximum(states.std(0,dtype=np.float64),.01),device)
    torch.manual_seed(1421)
    rng=np.random.default_rng(1421)
    model=new_model(CONFIG).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4)
    current=0
    latest=OUT/"resume.pt"
    if latest.is_file():
        ck=torch.load(latest,map_location=device,weights_only=False)
        if ck["teacher_sha256"]!=FROZEN_SHA or ck["config"]!=CONFIG:
            raise ValueError("Incompatible direct run checkpoint")
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        rng.bit_generator.state=ck["rng"]
        current=ck["step"]
    stop=min(current+chunk,CONFIG["steps"])
    for step in range(current+1,stop+1):
        model.train()
        k=int(rng.choice([0,1,2],p=[.10,.15,.75]))
        loss=objective(model,sample(training,rng,CONFIG["batch"],k),mean,scale)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        optimizer.step()
        if step not in (500,1000,stop):
            continue
        model.eval()
        dev_rng=np.random.default_rng(1901)
        with torch.inference_mode():
            val=float(np.mean([objective(model,sample(dev,dev_rng,CONFIG["batch"],2),mean,scale).item()
                               for _ in range(12)]))
        weights=dict(model=model.state_dict(),mean=mean,scale=scale,config=CONFIG,teacher=SOURCE,
                     teacher_sha256=FROZEN_SHA,step=step,validation_loss=val)
        if step in (500,1000):
            save(OUT/f"step-{step}.pt",weights)
        save(latest,dict(**weights,optimizer=optimizer.state_dict(),rng=rng.bit_generator.state))
        write(OUT/f"optimizer-{step}.json",dict(update=step,device=device,updates_this_chunk=step-current,
              gpu=torch.cuda.get_device_name(0) if device=="cuda" else None,validation_loss=val))
        print("step",step,"device",device,"validation loss",val,flush=True)
    if stop==CONFIG["steps"]:
        write(OUT/"trained.json",dict(teacher=SOURCE,teacher_sha256=FROZEN_SHA,config=CONFIG,
                                      train_goals=len(training[0]),validation_goals=len(dev[0])))


@torch.inference_mode()
def rollout(env,model,ck,row,support,split,condition):
    q,i=int(row["quadrant"]),int(row["index"])
    seed=episode_seed(split,q,i,3)
    k=0 if condition=="none" else 2
    obs,taken=support["state"][:k,SUPPORT],support["action"][:k,SUPPORT]
    mean,scale=ck["mean"],ck["scale"]
    cache=model.cache_context((tensor(obs.reshape(1,-1,STATE_DIM),"cpu")-mean)/scale,
                              tensor(taken.reshape(1,-1,3),"cpu"))
    env.unwrapped.quadrants=(q,)
    env.reset(seed=seed,options={"goal_xy":row["goal_xy"]})
    recent=np.repeat(student_state(env.unwrapped)[None],HISTORY,axis=0)
    actions=np.zeros((HISTORY,3),np.float32)
    peak=0.
    for tick in range(HORIZON):
        query=student_state(env.unwrapped)
        output=model.predict_query(cache,(tensor(recent[None],"cpu")-mean)/scale,
            tensor(actions[None],"cpu"),(tensor(query[None],"cpu")-mean)/scale)[0].numpy()
        action=np.asarray([*np.clip(output[:2],-1.,1.),1. if output[2]>0 else -1.],np.float32)
        recent[:-1],actions[:-1]=recent[1:].copy(),actions[1:].copy()
        recent[-1],actions[-1]=query,action
        _,_,term,trunc,info=env.step(action)
        if bool(term or trunc)!=(tick==HORIZON-1):
            raise ValueError("Unexpected student horizon")
        peak=max(peak,float(info["peak"]))
    return dict(quadrant=q,index=i,seed=seed,condition=condition,support_seeds=support["seeds"][:k].tolist(),
                reached=peak>=.90,finished=bool(info["success"]),peak=peak,final=float(info["overlap"]))


def score(env,weights,split,conditions,path):
    checksum=hashlib.sha256(weights.read_bytes()).hexdigest()
    items=rows(split)
    model,ck=load(weights)
    report=json.loads(path.read_text()) if path.exists() else dict(checkpoint_sha256=checksum,rows=[])
    if report["checkpoint_sha256"]!=checksum or ck["teacher_sha256"]!=FROZEN_SHA:
        raise ValueError("Student evaluation checkpoint changed")
    done={(r["seed"],r["condition"]) for r in report["rows"]}
    for row in items:
        for condition in conditions:
            seed=episode_seed(split,int(row["quadrant"]),int(row["index"]),3)
            if (seed,condition) in done:
                continue
            support=wrong_context(items,row) if condition=="wrong" else row
            report["rows"].append(rollout(env,model,ck,row,support,split,condition))
            write(path,report)
    return report["rows"]


def verify_runtime(env):
    import mujoco
    with np.load(BASE/"train"/"q1-000.npz") as reference:
        replay=trial(env,None,"train",1,0,0,replay=reference["action"][0])
        parity=dict(seed=replay["seed"],mujoco=mujoco.__version__,numpy=np.__version__,
            full_physics_digest_equal=bool(replay["physics_sha256"]==reference["physics_sha256"][0]),
            state_max_abs_error=float(np.max(np.abs(replay["state"]-reference["state"][0]))),
            overlap_max_abs_error=float(np.max(np.abs(replay["overlap"]-reference["overlap"][0]))),
            finished_equal=bool(replay["finished"]==reference["finished"][0]))
        if not parity["full_physics_digest_equal"] or parity["state_max_abs_error"] or parity["overlap_max_abs_error"] or not parity["finished_equal"]:
            raise ValueError(f"Inconsistent simulator runtime: {parity}")
        write(OUT/"evaluator-runtime-parity.json",parity)


def evaluate(parity_only=False):
    env=DeltaXY("state","full")
    try:
        verify_runtime(env)
        if parity_only:
            return
        frozen=OUT/"selection.json"
        if not frozen.is_file():
            candidates=[]
            for step in (500,1000):
                path=OUT/f"step-{step}.pt"
                scored=score(env,path,"validation",("correct",),OUT/f"validation-{step}.json")
                metrics=(sum(r["finished"] for r in scored),sum(r["reached"] for r in scored),
                         float(np.mean([r["peak"] for r in scored])),-float(load(path)[1]["validation_loss"]))
                candidates.append((metrics,path))
            metrics,path=max(candidates,key=lambda p:p[0])
            write(frozen,dict(path=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),rank=metrics))
        selected=json.loads(frozen.read_text())
        path=OUT/selected["path"]
        if hashlib.sha256(path.read_bytes()).hexdigest()!=selected["sha256"]:
            raise ValueError("Frozen pilot checksum changed")
        for split in ("test-in","test-q4"):
            scored=score(env,path,split,CONDITIONS,OUT/f"{split}.json")
            ceiling=json.loads((BASE/f"{split}-teacher-ceiling.json").read_text())
            by={c:{r["seed"]:r for r in scored if r["condition"]==c} for c in CONDITIONS}
            expected={r["seed"] for r in ceiling["rows"]}
            if len(expected)!=12 or any(set(v)!=expected for v in by.values()):
                raise ValueError("Student and teacher query resets differ")
            counts={c:{m:sum(r[m] for r in cohort.values()) for m in ("reached","finished")} for c,cohort in by.items()}
            contrasts={}
            for control in ("wrong","none"):
                delta=[int(by["correct"][s]["finished"])-int(by[control][s]["finished"]) for s in expected]
                contrasts[control]=dict(net_percentage_points=100*float(np.mean(delta)),
                    correct_only=delta.count(1),control_only=delta.count(-1))
            write(OUT/f"{split}-summary.json",dict(episodes_per_condition=len(expected),counts=counts,
                  correct_minus_control=contrasts,teacher_finished=ceiling["finished"],teacher_reached=ceiling["reached"]))
    finally:
        env.close()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("register","train","evaluate","parity"))
    parser.add_argument("--chunk",type=int,default=50)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    args=parser.parse_args()
    if args.chunk<1:
        parser.error("chunk must be positive")
    torch.set_num_threads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    protocol=dict(teacher=SOURCE,teacher_sha256=FROZEN_SHA,config=CONFIG,decisions_per_episode=HORIZON,
          observation="Nine physical tip and T features, no goal input; same representation for context and current state",
          action="Three direct per-tick normalized motor commands: 2 cm world XY increments and lift",
          context="Two demonstrations decimated to 25 pairs each, four recent motor pairs and current state; up to 109 tokens",
          training="Sample three distinct same-goal trajectories; randomize query member and context size, including zero context",
          selection="Highest development finishes, reaches, then mean peak, then lowest action loss, among steps 500/1000",
          evaluation="Fresh slot 3 for teacher and student. Correct, same-quadrant next wrong goal, and empty demonstration context")
    protocol_path=OUT/"protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text())!=protocol:
        raise ValueError("Prospective direct student protocol changed")
    if not protocol_path.exists():
        write(protocol_path,protocol)
    if args.stage=="train":
        train(args.chunk,args.device)
    elif args.stage=="evaluate":
        evaluate()
    elif args.stage=="parity":
        evaluate(parity_only=True)

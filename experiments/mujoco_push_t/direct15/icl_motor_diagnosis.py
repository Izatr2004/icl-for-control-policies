"""Compare the frozen pilot's teacher-forced commands and direct closed-loop behavior on validation."""
import json

from camera_runtime import use_collector_runtime
use_collector_runtime()

import numpy as np
import torch

from benchmark import write
from direct15.icl_data import MANIFEST, trial
from direct15.icl_student import CONDITIONS, HISTORY, HORIZON, OUT, STATE_DIM, SUPPORT, DeltaXY, load, rollout, rows, tensor, wrong_context
from validate_intent import load_frozen


@torch.inference_mode()
def teacher_forced(model, weights, items):
    predictions={c:[] for c in CONDITIONS}
    labels=[]
    for row in items:
        query=row["state"][2]
        label=row["action"][2]
        times=np.arange(0,HORIZON,3)
        history=times[:,None]+np.arange(-HISTORY,0)
        hs=query[history.clip(0)]
        ha=label[history.clip(0)].copy()
        ha[history<0]=0.
        labels.append(label[times])
        for condition in CONDITIONS:
            k=0 if condition=="none" else 2
            support=wrong_context(items,row) if condition=="wrong" else row
            s=support["state"][:k,SUPPORT].reshape(1,-1,STATE_DIM)
            a=support["action"][:k,SUPPORT].reshape(1,-1,3)
            s=np.concatenate([np.repeat(s,len(times),0),hs],1)
            a=np.concatenate([np.repeat(a,len(times),0),ha],1)
            mean,scale=weights["mean"],weights["scale"]
            raw=model((tensor(s,"cpu")-mean)/scale,tensor(a,"cpu"),(tensor(query[times],"cpu")-mean)/scale)
            motor=raw.numpy()
            motor[:,:2]=np.clip(motor[:,:2],-1,1)
            motor[:,2]=np.where(motor[:,2]>0,1.,-1.)
            predictions[condition].append(motor)
    labels=np.concatenate(labels)
    predictions={c:np.concatenate(v) for c,v in predictions.items()}
    return dict(ticks=len(labels),conditions={c:dict(
        xy_rmse=float(np.sqrt(np.mean((p[:,:2]-labels[:,:2])**2))),
        lift_sign_accuracy=float(np.mean((p[:,2]>0)==(labels[:,2]>0))),
        median_xy_norm=float(np.median(np.linalg.norm(p[:,:2],axis=1)))) for c,p in predictions.items()},
        teacher_median_xy_norm=float(np.median(np.linalg.norm(labels[:,:2],axis=1))),
        correct_wrong_xy_rms_change=float(np.sqrt(np.mean((predictions["correct"][:,:2]-predictions["wrong"][:,:2])**2))))


def run():
    selection=json.loads((OUT/"selection.json").read_text())
    model,weights=load(OUT/selection["path"])
    items=rows("validation")
    offline=teacher_forced(model,weights,items)
    teacher=load_frozen(MANIFEST)
    env=DeltaXY("state","full")
    observations=[]
    physical_step=env.step
    try:
        for row in items:
            q,i=int(row["quadrant"]),int(row["index"])
            for actor in ("teacher","student-correct"):
                motor=[]
                def record(action):
                    obs,reward,term,trunc,info=physical_step(action)
                    motor.append(dict(command=np.asarray(action).copy(),contact=bool(info["contact"]),
                                      move=float(info["displacement"]),peak=float(info["peak"])))
                    return obs,reward,term,trunc,info
                env.step=record
                if actor=="teacher":
                    result=trial(env,teacher,"validation",q,i,3,record=False)
                else:
                    result=rollout(env,model,weights,row,row,"validation","correct")
                commands=np.array([r["command"] for r in motor])
                observations.append(dict(seed=result["seed"],actor=actor,contact=any(r["contact"] for r in motor),
                    moved=max(r["move"] for r in motor)>.02,finished=result["finished"],peak=result["peak"],
                    lift_fraction=float(np.mean(commands[:,2]>0)),
                    mean_xy_norm=float(np.linalg.norm(commands[:,:2],axis=1).mean())))
    finally:
        env.close()
    summary={}
    for actor in ("teacher","student-correct"):
        group=[r for r in observations if r["actor"]==actor]
        summary[actor]={k:sum(r[k] for r in group) for k in ("contact","moved","finished")}
        summary[actor].update({k:float(np.mean([r[k] for r in group])) for k in ("peak","lift_fraction","mean_xy_norm")})
    write(OUT/"validation-motor-diagnosis.json",dict(teacher_forced=offline,physical=summary,
          description="Frozen selected checkpoint; diagnostics only on validation goal groups, exact teacher versus student slot 3 resets.",
          rows=observations))
    print(offline,summary,flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    run()

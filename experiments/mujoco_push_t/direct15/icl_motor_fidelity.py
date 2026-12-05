"""Compare one-step neural motor outputs to independent validation rollouts of the frozen BC teacher."""
import argparse
import hashlib
from pathlib import Path

from camera_runtime import use_collector_runtime
use_collector_runtime()
import numpy as np
import torch

from benchmark import write
from env import CENTER
from direct15.icl_chunk_policy import DELTA,HORIZON,PAST,SUPPORT,UNIT
from direct15.icl_chunk_train import load,rows


@torch.inference_mode()
def fidelity(path):
    model=load(path)
    targets=[]
    forecasts=[]
    previous=[]
    distance=[]
    ticks=np.arange(HORIZON)
    tail=ticks[:,None]-PAST
    for group in rows("validation"):
        for e,(s,a) in enumerate(zip(group["state"],group["action"])):
            others=np.arange(len(group["state"]))!=e
            x=torch.from_numpy(group["state"][others][:,SUPPORT][None])
            y=torch.from_numpy(group["action"][others][:,SUPPORT][None])
            center=model.context(x,y)
            prev=a[(tail-1).clip(0)].copy()
            prev[tail<1]=0
            history,old=torch.from_numpy(s[tail.clip(0)]),torch.from_numpy(s[(tail-1).clip(0)])
            gate,scores,commands,_=model.motor(history,old,torch.from_numpy(prev),center.expand(HORIZON,2))
            mode=(gate.sigmoid()>=.65).long()
            winners=scores[ticks,mode].argmax(-1)
            command=commands[ticks,mode,winners,0].numpy()
            sin,cos=s[:,5],s[:,6]
            dx,dy=command[:,0],command[:,1]
            predicted=np.column_stack((UNIT/DELTA*(cos*dx-sin*dy),UNIT/DELTA*(sin*dx+cos*dy),
                                       np.where(command[:,2]>0,1.,-1.))).clip(-1,1)
            forecasts.append(predicted);targets.append(a);previous.append(np.r_[0.,a[:-1,2]])
            distance.append(np.linalg.norm(s[:,3:5]-(group["goal_xy"]-CENTER),axis=-1))
    target,pred,old=np.concatenate(targets),np.concatenate(forecasts),np.concatenate(previous)
    down=target[:,2]<0;pred_down=pred[:,2]<0
    transitions=down&(old>0)
    press=down&(np.linalg.norm(target[:,:2],axis=1)>.25)
    velocity=target[press,:2];prediction=pred[press,:2]
    cosine=(velocity*prediction).sum(1)/(np.linalg.norm(velocity,axis=1)*np.maximum(np.linalg.norm(prediction,axis=1),1e-8))
    push_distance=np.concatenate(distance)[press]
    bands={}
    for label,mask in (("under_3_cm",push_distance<.03),("3_to_8_cm",(push_distance>=.03)&(push_distance<.08)),
                       ("over_8_cm",push_distance>=.08)):
        bands[label]=dict(ticks=int(mask.sum()),direction_cosine=float(cosine[mask].mean()),
                          mean_xy_absolute_error=float(np.abs(velocity[mask]-prediction[mask]).mean()))
    report=dict(checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),episodes=len(targets),ticks=len(pred),
                demonstration_goal="Two different validation rollouts of the same goal. History consists of recorded teacher states and issued actions.",
                lift_sign_accuracy=float((down==pred_down).mean()),teacher_descents=int(transitions.sum()),
                predicted_low_on_true_descent=float(pred_down[transitions].mean()),teacher_active_push_ticks=int(press.sum()),
                mean_push_direction_cosine=float(cosine.mean()),mean_xy_absolute_error=float(np.abs(pred[:,:2]-target[:,:2]).mean()),
                active_pushes_by_distance=bands)
    write(path.parent/f"fidelity-{path.stem}.json",report)
    print(report,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint",type=Path)
    torch.set_num_threads(1)
    fidelity(p.parse_args().checkpoint)

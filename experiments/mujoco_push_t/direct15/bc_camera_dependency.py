"""Offline camera-use diagnostic for the frozen direct CNN on validation demonstrations."""
import argparse
from pathlib import Path

import numpy as np
import torch

from benchmark import write
from motor_bc import BASE, MotorBC, files_for, history, load_data


def summarize(pred,labels,active):
    p=pred.reshape(-1,3);y=labels.reshape(-1,3);choose=active.reshape(-1)
    delta=np.linalg.norm(p[:,:2]-y[:,:2],axis=1)
    pn=np.linalg.norm(p[choose,:2],axis=1);yn=np.linalg.norm(y[choose,:2],axis=1)
    cosine=(p[choose,:2]*y[choose,:2]).sum(1)/np.maximum(pn*yn,1e-5)
    return dict(samples=len(y),active_samples=int(choose.sum()),lift_accuracy=float(np.mean((p[:,2]>0)==(y[:,2]>0))),
                xy_error_action_units=float(delta.mean()),active_xy_error=float(delta[choose].mean()),
                active_cosine=float(cosine.mean()),active_predicted_norm=float(pn.mean()))


@torch.inference_mode()
def run(n,step):
    folder=BASE/"bc-camera"/f"q{n}";checkpoint=folder/f"step-{step}.pt"
    ck=torch.load(checkpoint,map_location="cpu",weights_only=True);model=MotorBC(ck["width"],True).eval()
    model.load_state_dict(ck["model"])
    paths=files_for("camera","validation",4);x,y,images=load_data(paths,True)
    t=np.tile(np.arange(150),len(x));episodes=np.repeat(np.arange(len(x)),150)
    active=(y[...,2]<=0)&(np.linalg.norm(y[...,:2],axis=2)>.25);metrics={}
    for swap in (False,True):
        output=[]
        for ei,ti in zip(np.array_split(episodes,20),np.array_split(t,20)):
            raw=history(x,y,ei,ti)
            # Use genuinely recorded validation frames at the same tick, offset
            # across episodes. The robot history and supplied goal stay fixed.
            ids=(ei+5)%len(x) if swap else ei
            xy,scores=model(torch.from_numpy(raw),torch.from_numpy(images[ids,ti]))
            a=xy[torch.arange(len(ei)),scores.argmax(1),0].numpy()
            a[:,:2]=np.clip(a[:,:2],-1,1)
            output.append(a)
        metrics["other_episode_rgb" if swap else "correct_rgb"]=summarize(np.concatenate(output),y,active)
    prior=np.roll(y,1,axis=1);prior[:,0]=0.
    metrics["repeat_previous_recorded_action"]=summarize(prior,y,active)
    result=dict(protocol="frozen supervised camera dependence on 16 separate recorded validation demos",
                training_per_quadrant=n,checkpoint=str(checkpoint),estimated_direct_xy_limit_m=.02,conditions=metrics)
    write(folder/f"camera-dependence-{step}.json",result)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("per_q",type=int);p.add_argument("step",type=int)
    a=p.parse_args();torch.set_num_threads(1);print(run(a.per_q,a.step),flush=True)

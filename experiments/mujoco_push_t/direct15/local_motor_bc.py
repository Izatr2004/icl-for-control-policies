"""State-only direct BC in the observed block's coordinate frame, with learned motor prototypes."""
import argparse
from collections import deque
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from benchmark import write
from delta_control import DeltaXY
from env import TARGET_YAW
from motor_bc import BASE, DEV, QUALIFICATION, files_for, save

LAGS=np.array([12, 8, 5, 3, 2, 1, 0])
FUTURE=4
N_PROTOTYPES=96
SEED=80732
OUT=BASE/"bc-state-local"


def rotate(x, c, s):
    return np.stack([c*x[...,0]-s*x[...,1], s*x[...,0]+c*x[...,1]], axis=-1)


def encode(x, a_prev, x_prev):
    c,s=x[...,-1],x[...,-2]
    tip=rotate(x[...,-7:-5]*4.,c,-s)
    target=rotate(x[...,-4:-2]*4.,c,-s)
    move=rotate((x[...,14:16]-x_prev[...,14:16])*100.,c,-s)
    last=rotate(a_prev[...,:2],c,-s)
    angle=(np.sin(TARGET_YAW)*c - np.cos(TARGET_YAW)*s,
           np.cos(TARGET_YAW)*c + np.sin(TARGET_YAW)*s)
    turn=(s*x_prev[...,-1]-c*x_prev[...,-2])*10.
    return np.concatenate([tip,target,move,last, np.stack((*angle,c,s,x[...,-5]*2,turn,a_prev[...,2]),-1)],-1).astype(np.float32)


def dataset(files):
    obs=[];act=[]
    for path in files:
        with np.load(path) as d:
            obs.append(d["obs_state"])
            act.append(d["action"])
    x=np.stack(obs); a=np.stack(act)
    prev_a=np.roll(a,1,axis=1); prev_a[:,0]=0.
    prev_x=np.roll(x,1,axis=1); prev_x[:,0]=x[:,0]
    numeric=encode(x,prev_a,prev_x)
    t=np.arange(150)[:,None]+np.arange(FUTURE)[None]
    horizon=a[:,t.clip(max=149)].copy()
    horizon[...,:2]=rotate(horizon[...,:2],x[...,-1,None],-x[...,-2,None])
    # Angle measured at the current tick sets the coordinate frame for the complete motor prediction.
    return torch.from_numpy(numeric), torch.from_numpy(horizon)


def centers(train,rng):
    labels=train[1].flatten(0,1).flatten(1)
    sample=labels[rng.choice(len(labels),min(24000,len(labels)),replace=False)]
    code=sample[rng.choice(len(sample),N_PROTOTYPES,replace=False)].clone()
    for _ in range(22):
        groups=torch.cdist(sample, code).argmin(-1)
        count=torch.bincount(groups,minlength=N_PROTOTYPES)
        total=torch.zeros_like(code).index_add_(0,groups,sample)
        code=torch.where(count[:,None]>0,total/count.clamp_min(1)[:,None],sample[rng.integers(len(sample),size=N_PROTOTYPES)])
    return code.reshape(N_PROTOTYPES,FUTURE,3)


class LocalMotor(nn.Module):
    def __init__(self,dim):
        super().__init__()
        self.register_buffer("prototypes",torch.zeros(N_PROTOTYPES,FUTURE,3))
        self.register_buffer("scale",torch.ones(dim))
        self.gru=nn.GRU(dim,96,batch_first=True)
        self.hidden=nn.Sequential(nn.Linear(96+dim,192),nn.LayerNorm(192),nn.SiLU(),
                                  nn.Linear(192,192),nn.LayerNorm(192),nn.SiLU())
        self.choice=nn.Linear(192,N_PROTOTYPES)
        self.motor_error=nn.Linear(192,N_PROTOTYPES*FUTURE*3)

    def forward(self,x):
        z=(x/self.scale).clamp(-8,8)
        _,last=self.gru(z)
        h=self.hidden(torch.cat([last[-1],z[:,-1]],dim=-1))
        return self.choice(h), self.motor_error(h).reshape(-1,N_PROTOTYPES,FUTURE,3)


def prepare(data,model):
    x,y=data
    labels=torch.cat([torch.cdist(z,model.prototypes.flatten(1)).argmin(-1)
                      for z in y.flatten(0,1).flatten(1).split(4096)]).reshape(x.shape[:2])
    return x,y,labels


def sample(d,rng,n):
    x,y,label=d
    e=rng.integers(len(x),size=n); t=rng.integers(150,size=n)
    return x[e[:,None],(t[:,None]-LAGS).clip(0)], y[e,t], label[e,t]


def objective(model,b):
    x,y,label=b
    choice,delta=model(x)
    yhat=model.prototypes[label]+delta[torch.arange(len(label)),label]
    reg=F.smooth_l1_loss(yhat,y,beta=.2)
    return F.cross_entropy(choice,label,label_smoothing=.025)+3.*reg


def train(n,steps):
    folder=OUT/f"q{n}"
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/"trained.json").exists():return
    files=files_for("state","train",n); val=files_for("state","validation",4)
    if files is None or val is None:raise SystemExit(75)
    design=dict(source="independent direct script motor commands",train=[p.name for p in files],validation=[p.name for p in val],
                inputs="observed block-frame relative tip, goal, motion, yaw and prior direct commands",
                algorithm="offline BC; GRU on causal observed histories, class+residual for learned direct motor chunks",
                future_commands=FUTURE,execute_commands=1,history=LAGS.tolist(),seed=SEED,updates=steps,
                prototypes=N_PROTOTYPES,geometry_model=False,planner=False)
    path=folder/"design.json"
    if path.exists() and json.loads(path.read_text())!=design:raise ValueError("Existing fit differs")
    write(path,design)
    torch.manual_seed(SEED);rng=np.random.default_rng(SEED)
    train=dataset(files);validation=dataset(val)
    dim=train[0].shape[-1]
    model=LocalMotor(dim)
    opt=torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.0001)
    checkpoint=folder/"resume.pt"
    start=0
    if checkpoint.exists():
        ck=torch.load(checkpoint,weights_only=False)
        model.load_state_dict(ck["model"]);opt.load_state_dict(ck["opt"]);start=ck["step"]
        rng.bit_generator.state=ck["rng"]
    else:
        model.prototypes.copy_(centers(train,rng))
        model.scale.copy_(train[0].flatten(0,1).std(0).clamp_min(.035))
    train=prepare(train,model);validation=prepare(validation,model)
    for step in range(start+1,steps+1):
        model.train()
        v=objective(model,sample(train,rng,96))
        opt.zero_grad(set_to_none=True);v.backward()
        nn.utils.clip_grad_norm_(model.parameters(),2.);opt.step()
        if step%500==0 or step in (steps//2,steps):
            model.eval();sv=np.random.default_rng(SEED+1)
            with torch.inference_mode():
                quality=np.mean([objective(model,sample(validation,sv,96)).item() for _ in range(10)])
            ck=dict(model=model.state_dict(),dim=dim,step=step)
            save(checkpoint,dict(**ck,opt=opt.state_dict(),rng=rng.bit_generator.state))
            if step in (steps//2,steps):save(folder/f"step-{step}.pt",ck)
            print("state-local",n,step,"validation behavior loss",quality,flush=True)
    write(folder/"trained.json",design)


class LocalActor:
    def __init__(self,model):
        self.model=model;self.rows=deque(maxlen=int(LAGS[0])+1)
        self.prev=None;self.motor=np.zeros(3,np.float32)

    @torch.inference_mode()
    def step(self,obs):
        row=encode(obs,self.motor,self.prev if self.prev is not None else obs)
        if not self.rows:self.rows.extend([row]*int(LAGS[0]))
        self.rows.append(row)
        seq=torch.from_numpy(np.stack([self.rows[-int(t)-1] for t in LAGS])[None])
        logits,delta=self.model(seq)
        which=logits[0].argmax()
        cmd=(self.model.prototypes[which,0]+delta[0,which,0]).numpy()
        self.motor=np.array([*rotate(cmd[:2],obs[-1],obs[-2]).clip(-1,1),1. if cmd[2]>0 else -1.],np.float32)
        self.prev=obs
        return self.motor


def evaluate(n,step):
    path=OUT/f"q{n}"/f"step-{step}.pt";out=path.parent/f"development-{step}.json"
    if out.exists() and len(json.loads(out.read_text())["rows"])==12:return
    ck=torch.load(path,weights_only=True)
    model=LocalMotor(ck["dim"]).eval();model.load_state_dict(ck["model"])
    env=DeltaXY()
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    report=json.loads(out.read_text()) if out.exists() else dict(sha256=digest,rows=[])
    if report["sha256"]!=digest:raise ValueError("Checkpoint changed")
    done={i["seed"] for i in report["rows"]}
    try:
        for i in range(3):
            for q in range(1,5):
                seed=DEV+q*10000+i
                if seed in done:continue
                actor=LocalActor(model);env.unwrapped.quadrants=(q,)
                obs,_=env.reset(seed=seed);peak=0.;touch=False;moved=0.
                for tick in range(150):
                    obs,_,term,trunc,info=env.step(actor.step(obs))
                    assert (term or trunc)==(tick==149)
                    peak=max(peak,info["peak"]);touch|=info["contact"];moved=max(moved,info["displacement"])
                report["rows"].append(dict(seed=seed,quadrant=q,reached=bool(peak>=.9),finished=bool(info["success"]),
                                           peak=peak,final=info["overlap"],touched=bool(touch),moved=moved))
                report.update(n=len(report["rows"]),finished=sum(v["finished"] for v in report["rows"]),
                              reached=sum(v["reached"] for v in report["rows"]),mean_peak=float(np.mean([v["peak"] for v in report["rows"]])))
                write(out,report)
    finally:env.close()
    print(n,step,report["finished"],report["reached"],report["mean_peak"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("train","dev"))
    p.add_argument("per_q",type=int);p.add_argument("steps",type=int)
    options=p.parse_args();torch.set_num_threads(1)
    if options.stage=="train":train(options.per_q,options.steps)
    else:evaluate(options.per_q,options.steps)

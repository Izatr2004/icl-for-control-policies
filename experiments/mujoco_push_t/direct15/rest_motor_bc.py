"""Direct motor BC with learned parking and a future-motion auxiliary label."""
import argparse
import fcntl
from collections import deque
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from motor_bc import BASE, area_pool, files_for, save, score_checkpoint
from motor_diffusion import camera_features, tip_from_obs, POSITION_UNIT, VisualEncoder
from local_motor_bc import encode as state_features, rotate
from benchmark import write
from delta_control import DELTA_XY_METERS

SEED=11421
LAGS=np.array([6,2,0])
PREDICT=5
EXECUTE=2
MODES=5


def inputs(x,last,prev):
    base=state_features(x,last,prev)
    return np.concatenate((base,np.arcsinh(base[...,2:4]*5.),
                           np.arcsinh(base[...,8:9]/.10)),axis=-1)


def samples(paths,camera):
    signals=[];commands=[];images=[];parking=[];waypoints=[];goals=[]
    ticks=np.arange(150)
    future=(ticks[:,None]+np.arange(PREDICT)).clip(max=149)
    for path in paths:
        with np.load(path) as d:
            a=d["action"];prev=np.roll(a,1,axis=0);prev[0]=0.
            pro=d["obs_proprio"];g=d["obs_goal"];tip=pro[:,12:14]
            if camera:
                signals.append(camera_features(pro,g,prev))
                images.append(area_pool(d["obs_rgb"]))
            else:
                x=d["obs_state"];old=np.roll(x,1,axis=0);old[0]=x[0]
                signals.append(inputs(x,prev,old))
                np.testing.assert_allclose(tip_from_obs(x),tip,atol=1e-6)
            # The independent script's final uninterrupted lifted segment delineates parking.
            # The actor never receives this label, contact scores or task rewards at rollout.
            low=np.flatnonzero(a[:,2]<=0)
            if not len(low):raise ValueError("Successful demo lacks a pushing command")
            rest=ticks>low[-1]
            parking.append(rest)
            target=tip+DELTA_XY_METERS*a[:,:2]
            relative=(target[future]-tip[:,None])/POSITION_UNIT
            # Long-range auxiliary target for transit: later measured tip when lowering
            # begins. For active pushing use a short future observed tip displacement.
            nearby=(ticks+4).clip(max=149)
            next_low=low[np.minimum(np.searchsorted(low,ticks),len(low)-1)]
            next_index=np.where((a[:,2]>0)&~rest,next_low,nearby)
            aux=(target[next_index]-tip)/.12
            if not camera:
                relative=rotate(relative,x[:,-1,None],-x[:,-2,None])
                aux=rotate(aux,x[:,-1],-x[:,-2])
            commands.append(np.concatenate((relative,a[future,2,None]),-1))
            waypoints.append(aux);goals.append(g)
    vec=np.stack(signals);parking=np.stack(parking)
    return dict(vec=torch.from_numpy(vec),images=torch.from_numpy(np.stack(images)) if camera else None,
                action=torch.from_numpy(np.stack(commands)),waypoint=torch.from_numpy(np.stack(waypoints)),
                rest=torch.from_numpy(parking), goal=torch.from_numpy(np.stack(goals)),
                partitions=[np.stack(np.where(parking==flag),-1) for flag in (False,True)])


class RestMotor(nn.Module):
    def __init__(self,dim,camera):
        super().__init__();self.camera=camera
        self.register_buffer("mean",torch.zeros(dim));self.register_buffer("scale",torch.ones(dim))
        if camera:
            self.encoder=VisualEncoder()
            self.anchor=nn.Sequential(nn.Linear(128,96),nn.SiLU(),nn.Linear(96,2))
        self.trunk=nn.Sequential(nn.Linear(dim*len(LAGS)+132*camera,256),nn.LayerNorm(256),nn.SiLU(),
                                 nn.Linear(256,256),nn.LayerNorm(256),nn.SiLU(),nn.Linear(256,192),nn.SiLU())
        if camera:
            self.gate=nn.Sequential(nn.Linear(132,128),nn.LayerNorm(128),nn.SiLU(),nn.Linear(128,1))
        else:
            # Current target displacement and angular error in block coordinates, observable in x.
            self.gate=nn.Sequential(nn.Linear(7,96),nn.LayerNorm(96),nn.SiLU(),nn.Linear(96,64),nn.SiLU(),nn.Linear(64,1))
        self.way=nn.Linear(192,2*MODES*2)
        self.score=nn.Linear(192,2*MODES)
        self.motor=nn.Sequential(nn.Linear(192+2*MODES*2,192),nn.LayerNorm(192),nn.SiLU(),
                                 nn.Linear(192,2*MODES*PREDICT*3))

    def forward(self,x,image,goal):
        numeric=((x-self.mean)/self.scale).clamp(-8,8).flatten(1)
        if self.camera:
            vf=self.encoder(image);anchor=self.anchor(vf)
            delta=goal-anchor
            vision=torch.cat((vf,delta,torch.asinh(delta*10.)),dim=-1)
            gate=self.gate(vision).squeeze(-1)
            numeric=torch.cat((numeric,vision),dim=-1)
        else:
            anchor=None
            scene=x[:,-1,[2,3,8,9,-3,-2,-1]]
            gate=self.gate(scene).squeeze(-1)
        z=self.trunk(numeric)
        way=self.way(z)
        motion=self.motor(torch.cat((z,way),-1)).reshape(-1,2,MODES,PREDICT,3)
        return gate,self.score(z).reshape(-1,2,MODES),motion,way.reshape(-1,2,MODES,2),anchor


def sample(d,rng,n):
    # Ensure ambiguous low-speed moving examples and genuine parked examples both contribute.
    pieces=[]
    for ids,size in zip(d["partitions"],[n-n//3,n//3]):
        pieces.append(ids[rng.integers(len(ids),size=size)])
    ids=np.concatenate(pieces);e,t=ids.T
    x=d["vec"][e[:,None],(t[:,None]-LAGS).clip(0)]
    im=d["images"][e,t] if d["images"] is not None else None
    return x,im,d["goal"][e,t],d["action"][e,t],d["waypoint"][e,t],d["rest"][e,t]


def loss(model,b):
    x,im,g,y,w,park=b
    gate,score,commands,way,anchor=model(x,im,g)
    index=torch.arange(len(x));mode=park.long()
    a=commands[index,mode];target=y[:,None].expand_as(a)
    xy=F.smooth_l1_loss(a[...,:2],target[...,:2],beta=.12,reduction="none").mean((-1,-2))
    lift=F.binary_cross_entropy_with_logits(a[...,2],(target[...,2]>0).float(),reduction="none").mean(-1)
    desired=w[:,None].expand_as(way[index,mode])
    aim=F.smooth_l1_loss(way[index,mode],desired,beta=.10,reduction="none").mean(-1)
    costs=xy+.3*lift+.45*aim
    best=costs.detach().argmin(-1)
    v=costs[index,best].mean()+.22*F.cross_entropy(score[index,mode],best)
    v+=.6*F.binary_cross_entropy_with_logits(gate,park.float())
    if model.camera:
        # A parked image is paired with the demonstrated goal. No true numeric T pose is ever used.
        v+=1.5*F.smooth_l1_loss(anchor[park],g[park],beta=.03)
    return v


class RestActor:
    def __init__(self,model):
        self.model=model;self.history=deque(maxlen=int(LAGS[0])+1);self.pending=deque()
        self.previous=None;self.last=np.zeros(3,np.float32);self.last_mode=None

    @torch.inference_mode()
    def step(self,obs):
        if self.model.camera:
            if set(obs)!={"rgb","proprio","goal"}:raise ValueError("Unexpected camera fields")
            x=camera_features(obs["proprio"],obs["goal"],self.last);goal=obs["goal"]
        else:
            x=inputs(obs,self.last,self.previous if self.previous is not None else obs);self.previous=obs
            goal=obs[41:43]
        xy=tip_from_obs(obs)
        if not self.history:self.history.extend([x]*int(LAGS[0]))
        self.history.append(x)
        if not self.pending:
            seq=torch.from_numpy(np.stack([self.history[-int(i)-1] for i in LAGS])[None])
            image=torch.from_numpy(area_pool(obs["rgb"])[None]) if self.model.camera else None
            logits,scores,motor,_,_=self.model(seq,image,torch.from_numpy(goal[None]))
            # Slightly favor continued active motion for ambiguous scene labels.
            mode=int(logits.sigmoid().item()>=.65)
            self.last_mode=mode
            p=motor[0, mode, scores[0,mode].argmax(), :EXECUTE].numpy()
            offsets=p[:,:2]
            if not self.model.camera:offsets=rotate(offsets,obs[-1],obs[-2])
            self.pending.extend(zip(xy+POSITION_UNIT*offsets,p[:,2]))
        dest,lift=self.pending.popleft()
        self.last=np.asarray([*((dest-xy)/DELTA_XY_METERS).clip(-1,1),1. if lift>0 else -1.],np.float32)
        return self.last


def train(mode,n,steps):
    folder = BASE / f"bc-{mode}-rest" / f"q{n}"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "fit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        fit(mode,n,steps)


def fit(mode,n,steps):
    folder=BASE/f"bc-{mode}-rest"/f"q{n}";folder.mkdir(parents=True,exist_ok=True)
    if (folder/"trained.json").exists():return
    files=files_for(mode,"train",n);valid=files_for(mode,"validation",4)
    if files is None or valid is None:raise SystemExit(75)
    design=dict(source="independent scripted executed motor commands",seed=SEED,updates=steps,
                train=[p.name for p in files],validation=[p.name for p in valid],
                parking_target="final uninterrupted lifted interval derived from command labels",
                auxiliary_waypoint="observed future tip motor target, used only as network supervision",
                camera_auxiliary="estimate supplied goal from parked demonstration pixels; no movable-object pose labels",
                deployment="learned parking gate and two separately learned motor heads; sensor history only",
                horizon=PREDICT,committed=EXECUTE)
    if (folder/"design.json").exists() and json.loads((folder/"design.json").read_text())!=design:raise ValueError("Mismatched protocol")
    write(folder/"design.json",design)
    camera=mode=="camera";d=samples(files,camera);v=samples(valid,camera);dim=d["vec"].shape[-1]
    torch.manual_seed(SEED);rng=np.random.default_rng(SEED)
    model=RestMotor(dim,camera)
    model.mean.copy_(d["vec"].flatten(0,1).mean(0));model.scale.copy_(d["vec"].flatten(0,1).std(0).clamp_min(.025))
    opt=torch.optim.AdamW(model.parameters(),lr=.0004,weight_decay=.0001)
    latest=folder/"resume.pt";start=0
    if latest.exists():
        ck=torch.load(latest,weights_only=False);model.load_state_dict(ck["model"]);opt.load_state_dict(ck["opt"])
        start=ck["step"];rng.bit_generator.state=ck["rng"]
    for step in range(start+1,steps+1):
        model.train();opt.zero_grad(set_to_none=True)
        val=loss(model,sample(d,rng,64));val.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
        if step%500==0 or step in (steps//2,steps):
            model.eval();vrng=np.random.default_rng(SEED+51)
            with torch.inference_mode():cost=np.mean([loss(model,sample(v,vrng,64)).item() for _ in range(8)])
            ck=dict(model=model.state_dict(),dim=dim,camera=camera,variant="rest",step=step)
            if step in (steps//2,steps):save(folder/f"step-{step}.pt",ck)
            save(latest,dict(**ck,opt=opt.state_dict(),rng=rng.bit_generator.state))
            print(mode,n,step,"validation rest-conditioned motion loss",cost,flush=True)
    write(folder/"trained.json",design)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("train","dev"));p.add_argument("mode",choices=("state","camera"))
    p.add_argument("per_q",type=int);p.add_argument("steps",type=int);p.add_argument("--block",type=int)
    a=p.parse_args();torch.set_num_threads(1)
    if a.stage=="train":train(a.mode,a.per_q,a.steps)
    else:
        folder=BASE/f"bc-{a.mode}-rest"/f"q{a.per_q}"
        score_checkpoint(folder/f"step-{a.steps}.pt",folder/f"development-{a.steps}.json",a.mode,block=a.block)

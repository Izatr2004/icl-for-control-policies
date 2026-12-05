"""Offline conditional diffusion BC of direct Cartesian motor targets and lift."""
import argparse
import fcntl
from collections import deque
from copy import deepcopy
import json
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from benchmark import write
from delta_control import DELTA_XY_METERS
from local_motor_bc import encode as state_features, rotate
from motor_bc import BASE, area_pool, files_for, save, score_checkpoint

HISTORY=np.array([6,2,0])
HORIZON=12
EXECUTE=4
DDIM_STEPS=12
POSITION_UNIT=.08
SEED=77913


def tip_from_obs(x):
    if isinstance(x,dict):return x["proprio"][...,12:14]
    return x[...,14:16] + x[...,-7:-5]/5.


def camera_features(proprio,goal,previous):
    tip=proprio[...,12:14]
    return np.concatenate((proprio,goal,(np.array([.44,0.],dtype=np.float32)+goal/5.-tip)*5,previous),-1)


def data(paths,camera):
    vectors=[]; labels=[]; images=[]
    future=(np.arange(150)[:,None]+np.arange(HORIZON)).clip(max=149)
    for path in paths:
        with np.load(path) as d:
            a=d["action"]
            prev=np.roll(a,1,axis=0);prev[0]=0.
            if camera:
                pro=d["obs_proprio"];goal=d["obs_goal"]
                xy=pro[:,12:14]
                vectors.append(camera_features(pro,goal,prev))
                images.append(area_pool(d["obs_rgb"]))
            else:
                x=d["obs_state"];old=np.roll(x,1,axis=0);old[0]=x[0]
                xy=tip_from_obs(x)
                vectors.append(state_features(x,prev,old))
            # Reversible command representation. The source and destination differ only in
            # origin/units. Future measured tip is used to encode recorded training labels.
            target=xy+DELTA_XY_METERS*a[:,:2]
            rel=(target[future]-xy[:,None,:])/POSITION_UNIT
            if not camera:rel=rotate(rel,x[:,-1,None],-x[:,-2,None])
            labels.append(np.concatenate((rel,a[future,2,None]),-1))
            recovered=target-xy
            np.testing.assert_allclose(recovered/DELTA_XY_METERS,a[:,:2],atol=3e-6)
    return tuple(torch.from_numpy(np.stack(z)) if z else None for z in (vectors,labels,images))


class VisualEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv=nn.Sequential(nn.Conv2d(3,18,5,stride=2,padding=2),nn.GroupNorm(3,18),nn.SiLU(),
                                nn.Conv2d(18,24,3,stride=2,padding=1),nn.GroupNorm(4,24),nn.SiLU(),
                                nn.Conv2d(24,32,3,padding=1),nn.GroupNorm(4,32),nn.SiLU())
        self.feedback=nn.Sequential(nn.AvgPool2d(2),nn.Flatten(),nn.Linear(6*6*32,64),nn.SiLU())
        yy,xx=torch.meshgrid(torch.linspace(-1,1,12),torch.linspace(-1,1,12),indexing="ij")
        self.register_buffer("positions",torch.stack((xx.flatten(),yy.flatten()),1))

    def forward(self,rgb):
        x=self.conv(rgb.permute(0,3,1,2).float()/255.)
        moments=(x.flatten(2).mul(4.).softmax(dim=2) @ self.positions).flatten(1)
        return torch.cat((moments,self.feedback(x)),dim=-1)


class Block(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.norm=nn.LayerNorm(width)
        self.film=nn.Linear(width,2*width)
        self.hidden=nn.Sequential(nn.Linear(width,width*2),nn.SiLU(),nn.Linear(width*2,width))

    def forward(self,x,condition):
        scale,bias=self.film(condition).chunk(2,-1)
        return x + self.hidden(self.norm(x)*(1+scale)+bias)


class Denoiser(nn.Module):
    def __init__(self,dim,camera):
        super().__init__()
        self.camera=camera
        self.register_buffer("mean",torch.zeros(dim))
        self.register_buffer("std",torch.ones(dim))
        self.register_buffer("target_mean",torch.zeros(HORIZON,3))
        self.register_buffer("target_std",torch.ones(HORIZON,3))
        self.register_buffer("frequencies",torch.exp(torch.linspace(0,math.log(500),16)))
        if camera:self.visual=VisualEncoder()
        width=192
        self.obs=nn.Sequential(nn.Linear(dim*len(HISTORY)+128*camera,width),nn.LayerNorm(width),nn.SiLU(),nn.Linear(width,width))
        self.time=nn.Sequential(nn.Linear(32,width),nn.SiLU(),nn.Linear(width,width))
        self.input=nn.Linear(HORIZON*3,width)
        self.blocks=nn.ModuleList([Block(width) for _ in range(3)])
        self.output=nn.Sequential(nn.LayerNorm(width),nn.SiLU(),nn.Linear(width,HORIZON*3))

    def condition(self,history,image):
        vec=((history-self.mean)/self.std).clamp(-8,8).flatten(1)
        if self.camera:vec=torch.cat((vec,self.visual(image)),dim=-1)
        return self.obs(vec)

    def velocity(self,noisy,t,obs):
        phi=t[:,None]*self.frequencies[None]*2*math.pi
        c=obs+self.time(torch.cat((phi.sin(),phi.cos()),-1))
        z=self.input(noisy.flatten(1))
        for block in self.blocks:z=block(z,c)
        return self.output(z).reshape(-1,HORIZON,3)


def sample(dataset,rng,n):
    x,y,img=dataset
    e=rng.integers(len(x),size=n);t=rng.integers(150,size=n)
    return x[e[:,None],(t[:,None]-HISTORY).clip(0)], y[e,t], img[e,t] if img is not None else None


def schedule(t):
    return torch.cos(t*math.pi/2),torch.sin(t*math.pi/2)


def objective(model,patch,rng):
    obs,y,im=patch
    y=(y-model.target_mean)/model.target_std
    t=torch.from_numpy(rng.uniform(.001,.999,len(y)).astype(np.float32))
    noise=torch.from_numpy(rng.standard_normal(y.shape,dtype=np.float32))
    a,s=schedule(t[:,None,None])
    vel=model.velocity(a*y+s*noise,t,model.condition(obs,im))
    return F.mse_loss(vel,a*noise-s*y)


@torch.inference_mode()
def infer(model,history,im,gen):
    c=model.condition(history,im)
    z=torch.randn((1,HORIZON,3),generator=gen)
    grid=torch.linspace(.999,.001,DDIM_STEPS+1)
    for t0,t1 in zip(grid[:-1],grid[1:]):
        a,s=schedule(t0);a1,s1=schedule(t1)
        v=model.velocity(z,t0[None],c)
        clean=a*z-s*v
        noise=s*z+a*v
        z=a1*clean+s1*noise
    return (clean*model.target_std+model.target_mean)[0].numpy()


class DiffusionActor:
    def __init__(self,model):
        self.model=model;self.rows=deque(maxlen=int(HISTORY[0])+1);self.pending=deque()
        self.last=np.zeros(3,np.float32);self.prev=None
        self.gen=torch.Generator().manual_seed(SEED+501)

    def step(self,obs):
        xy=tip_from_obs(obs)
        if self.model.camera:
            if set(obs)!={"rgb","proprio","goal"}:raise ValueError("Unexpected camera fields")
            row=camera_features(obs["proprio"],obs["goal"],self.last)
        else:
            row=state_features(obs,self.last,self.prev if self.prev is not None else obs)
            self.prev=obs
        if not self.rows:self.rows.extend([row]*int(HISTORY[0]))
        self.rows.append(row)
        if not self.pending:
            hist=torch.from_numpy(np.stack([self.rows[-int(lag)-1] for lag in HISTORY])[None])
            image=torch.from_numpy(area_pool(obs["rgb"])[None]) if self.model.camera else None
            predicted=infer(self.model,hist,image,self.gen)[:EXECUTE]
            rel=predicted[:,:2]
            if not self.model.camera:rel=rotate(rel,obs[-1],obs[-2])
            targets=xy+POSITION_UNIT*rel
            self.pending.extend(zip(targets,predicted[:,2]))
        target,lift=self.pending.popleft()
        self.last=np.asarray([*((target-xy)/DELTA_XY_METERS).clip(-1,1),1. if lift>0 else -1.],np.float32)
        return self.last


def train(mode,n,steps):
    folder = BASE / f"bc-{mode}-diffusion" / f"q{n}"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "fit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        fit(mode,n,steps)


def fit(mode,n,steps):
    out=BASE/f"bc-{mode}-diffusion"/f"q{n}"
    out.mkdir(parents=True,exist_ok=True)
    if (out/"trained.json").is_file():return
    files=files_for(mode,"train",n);valid=files_for(mode,"validation",4)
    if files is None or valid is None:raise SystemExit(75)
    protocol=dict(teacher_source="independent scripted demos, same successful episode IDs as other BC fits",
                  train=[p.name for p in files],validation=[p.name for p in valid],seed=SEED,updates=steps,
                  action_units="recorded normalized delta XY times .02m plus measured tip; relative to current observed tip",
                  state_rotation="observable block yaw",camera_rotation="world XY",per_step_output="direct delta XY and lift",
                  algorithm="conditional action diffusion, cosine noise schedule, v prediction, deterministic DDIM with fixed episode RNG",
                  architecture="192-wide dense conditioned residual denoiser; 3 blocks; generic soft spatial attention for camera",
                  horizon=HORIZON,committed=EXECUTE,denoise_steps=DDIM_STEPS,history_lags=HISTORY.tolist())
    if (out/"design.json").exists() and json.loads((out/"design.json").read_text())!=protocol:raise ValueError("Mismatched protocol")
    write(out/"design.json",protocol)
    camera=mode=="camera"
    trainset=data(files,camera);valset=data(valid,camera);dim=trainset[0].shape[-1]
    rng=np.random.default_rng(SEED);torch.manual_seed(SEED)
    model=Denoiser(dim,camera);opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-5)
    model.mean.copy_(trainset[0].flatten(0,1).mean(0));model.std.copy_(trainset[0].flatten(0,1).std(0).clamp_min(.03))
    y=trainset[1].flatten(0,1)
    model.target_mean.copy_(y.mean(0));model.target_std.copy_(y.std(0).clamp_min(.1))
    ema=deepcopy(model).eval()
    resume=out/"resume.pt";start=0
    if resume.exists():
        ck=torch.load(resume,weights_only=False)
        model.load_state_dict(ck["current"]);ema.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"]);start=ck["step"];rng.bit_generator.state=ck["rng"]
    for step in range(start+1,steps+1):
        model.train();opt.zero_grad(set_to_none=True)
        cost=objective(model,sample(trainset,rng,64),rng);cost.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()),list(model.parameters()),max(.004,1./(step+1)**.67))
        if step%500==0 or step in (steps//2,steps):
            ck=dict(model=ema.state_dict(),variant="diffusion",dim=dim,camera=camera,step=step)
            if step in (steps//2,steps):save(out/f"step-{step}.pt",ck)
            save(resume,dict(**ck,current=model.state_dict(),opt=opt.state_dict(),rng=rng.bit_generator.state))
            vrng=np.random.default_rng(SEED+11)
            with torch.inference_mode():val=np.mean([objective(ema,sample(valset,vrng,64),vrng).item() for _ in range(8)])
            print(mode,n,step,"validation diffusion loss",val,flush=True)
    write(out/"trained.json",protocol)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("train","dev"));p.add_argument("mode",choices=("state","camera"))
    p.add_argument("per_q",type=int);p.add_argument("steps",type=int);p.add_argument("--block",type=int)
    cmd=p.parse_args();torch.set_num_threads(1)
    if cmd.stage=="train":train(cmd.mode,cmd.per_q,cmd.steps)
    else:
        folder=BASE/f"bc-{cmd.mode}-diffusion"/f"q{cmd.per_q}"
        score_checkpoint(folder/f"step-{cmd.steps}.pt",folder/f"development-{cmd.steps}.json",cmd.mode,block=cmd.block)

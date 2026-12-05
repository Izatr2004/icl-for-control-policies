"""Supervise a goal-centered visual parking decision from demonstrated lift commands."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from bc_data import CAMERA_DATA,successful
from benchmark import write
from camera_collect import assert_hidden_target
from delta_control import DeltaXY,DELTA_XY_METERS
from motor_bc import save
from pixel_cycles import PixelCycles,motion_key,segment,world
from pixel_intent import OUT as ORIGINAL, PROTOCOL as ORIGINAL_PROTOCOL, digest,freeze
from pixel_moments import MomentEncoder
from render_turn import camera_turn
from script_demos import ROOT

OUT=ROOT/"pixel-parking-bc"
SPLITS={"dev":[1_320_000_000,3],"replication":[1_325_000_000,5],"test":[1_352_000_000,10]}
PROTOCOL=dict(ORIGINAL_PROTOCOL,splits=SPLITS,mode="Learn terminal lifted label from red pixels centered on the visible goal using only the learned terminal-image affine mapping. No simulator object data or task outline.",
              calibration="offline validation only. Maximize terminal recall under <=1% false active-tick parking, tie break by near-switch recall; final 1024 candidate only can enter independent test.")
SEED=14756
WIDTH=44


def crop(image,goal,transform):
    """Subpixel-aligned foreground patch. Calibration is fit only to demonstrated goal/image pairs."""
    uv=(goal-transform[2])@np.linalg.inv(transform[:2])
    x=uv[0]+np.arange(WIDTH)-(WIDTH-1)/2;y=uv[1]+np.arange(WIDTH)-(WIDTH-1)/2
    x0=np.floor(x).astype(int);y0=np.floor(y).astype(int)
    dx=(x-x0)[None];dy=(y-y0)[:,None]
    def pixels(ys,xs):
        block=image[...,ys.clip(0,95)[:,None],xs.clip(0,95)[None,:],:].astype(np.int16)
        contrast=block[...,0]-np.maximum(block[...,1],block[...,2])
        return (contrast>35)*((ys>=0)&(ys<96))[:,None]*((xs>=0)&(xs<96))[None,:]
    patch=(pixels(y0,x0)*(1-dx)+pixels(y0,x0+1)*dx)*(1-dy)
    patch+=(pixels(y0+1,x0)*(1-dx)+pixels(y0+1,x0+1)*dx)*dy
    return np.rint(patch*255).astype(np.uint8)


def prepare(paths,transform):
    patches=[];times=[]
    for p in paths:
        with np.load(p) as d:
            ims=d["obs_rgb"];goal=d["obs_goal"][0];a=d["action"]
        patches.append(crop(ims,goal,transform))
        times.extend(np.arange(len(a))-np.flatnonzero(a[:,2]<=0.)[-1]-1)
    times=np.array(times)
    groups=[np.flatnonzero(flag) for flag in (times<-8,(times>=-8)&(times<0),
                                               (times>=0)&(times<=8),times>8)]
    return torch.from_numpy(np.concatenate(patches)),torch.from_numpy(times>=0),times,groups


class ParkingCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(1,12,3,padding=1),nn.GroupNorm(3,12),nn.SiLU(),
             nn.Conv2d(12,18,3,stride=2,padding=1),nn.GroupNorm(3,18),nn.SiLU(),
             nn.Conv2d(18,24,3,stride=2,padding=1),nn.GroupNorm(4,24),nn.SiLU(),
             nn.Flatten(),nn.Linear(24*11*11,96),nn.LayerNorm(96),nn.SiLU(),nn.Linear(96,1))
    def forward(self,x):
        return self.net(x.float()[:,None]/255).squeeze(1)


@torch.inference_mode()
def calibration(model,data):
    x,y,t,_=data;y=y.numpy()
    prob=torch.cat([model(xb).sigmoid() for xb in x.split(128)]).numpy()
    candidates=[]
    for cut in (.30,.40,.50,.60,.70,.80,.90,.95,.98,.99,.995):
        pred=prob>=cut;active=~y;near=y&(t<=6)
        false=int(sum(active&pred));true=int(sum(y&pred));near_true=int(sum(near&pred))
        candidates.append(((false/active.sum()<=.01,true,near_true,-false),dict(
            cut=cut,positive=true,total_positive=int(y.sum()),false_active=false,total_active=int(active.sum()),
            near_positive=near_true,near_total=int(near.sum()))))
    return max(candidates,key=lambda pair:pair[0])[1]


def fit(n):
    folder=OUT/f"q{n}";folder.mkdir(exist_ok=True)
    if (folder/"frozen.json").exists():
        return
    original=ORIGINAL/f"q{n}"
    if not (original/"frozen.json").exists():
        raise SystemExit(75)
    base=json.loads((original/"frozen.json").read_text());files=[Path(p) for p in base["design"]["training_rgb"]]
    valid=[CAMERA_DATA/"validation"/p.name for group in successful("validation",4) for p in group]
    design=dict(source=digest(original/"frozen.json"),protocol=digest(OUT/"protocol.json"),
                gate_source=digest(Path(__file__)),validation=[str(p) for p in valid],seed=SEED,
                updates=2250 if n==64 else 5000)
    freeze(folder/"fit-design.json",design)
    with np.load(original/"foreground-moments.npz") as d:
        transform=d["transform"]
    x,y,_,groups=prepare(files,transform);val=prepare(valid,transform)
    rng=np.random.default_rng(SEED);torch.manual_seed(SEED)
    model=ParkingCNN();opt=torch.optim.AdamW(model.parameters(),lr=.00045,weight_decay=.0001)
    best=(-1,-1,-1,-9999);start=0;resume=folder/"resume.pt";selected=folder/"best-visual-gate.pt"
    if resume.exists():
        ck=torch.load(resume,map_location="cpu",weights_only=False)
        model.load_state_dict(ck["model"]);opt.load_state_dict(ck["opt"])
        start=ck["step"];rng.bit_generator.state=ck["rng"];best=tuple(ck["rank"])
    for step in range(start+1,design["updates"]+1):
        ids=np.concatenate([rng.choice(g,16,replace=True) for g in groups])
        model.train();opt.zero_grad(set_to_none=True)
        cost=F.binary_cross_entropy_with_logits(model(x[ids]),y[ids].float());cost.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
        if step%250==0:
            model.eval();metrics=calibration(model,val)
            rank=(int(metrics["false_active"]/metrics["total_active"]<=.01),
                  metrics["positive"],metrics["near_positive"],-metrics["false_active"])
            if rank>best:
                best=rank
                save(selected,dict(model=model.state_dict(),step=step,validation=metrics))
            save(resume,dict(model=model.state_dict(),opt=opt.state_dict(),rng=rng.bit_generator.state,
                             rank=best,step=step))
            print("camera visual parking validation",n,step,metrics,flush=True)
    chosen=torch.load(selected,map_location="cpu",weights_only=True)
    freeze(folder/"frozen.json",dict(design=design,checkpoint_sha256=digest(selected),
           validation=chosen["validation"],selected_update=chosen["step"]))


class VisualGateCycles(PixelCycles):
    """The same learned lift-cycle motor heads, with an explicit observable-only parking decision."""
    def act_with_gate(self,s,rest):
        if not self.pending:
            if rest:
                self.intent=None;desc=np.zeros(4)
            else:
                if self.intent is None or self.remaining<=0:
                    _,i=self.chooser.query(segment(s));self.intent=self.intents[i]
                    self.remaining=self.durations[i]+self.commit
                desc=self.intent
            q=np.r_[motion_key(s,self.previous if self.previous is not None else s,self.action),desc]
            tree,map_ids=self.tables[int(rest)];dist,i=tree.query(q);idx=map_ids[i]
            if self.index is not None:
                nxt=self.index+self.commit
                if nxt<self.ends[self.index] and self.modes[nxt]==rest and np.linalg.norm(self.features[nxt]-q)<=dist+.6:
                    idx=nxt
            self.index=idx;acts=self.commands[idx].copy();acts[:,:2]=world(acts[:,:2],s[-2:])
            self.pending.extend(acts)
        action=self.pending.pop(0).copy();j=self.commit-1-len(self.pending)
        target=world(self.target[self.index,j],s[-2:])
        action[:2]=np.clip((action[:2]+(target-s[:2]/5)/DELTA_XY_METERS)/2,-1,1)
        if self.was_down and action[2]>0:
            self.intent=None
        self.was_down=action[2]<=0;self.remaining-=1;self.action=action;self.previous=s
        return action


@torch.inference_mode()
def score(n,stage,block):
    folder=OUT/f"q{n}";frozen=folder/"frozen.json";spec=json.loads(frozen.read_text())
    if stage!="dev":
        d=json.loads((folder/"dev.json").read_text())
        if n!=256 or d["n"]!=12 or d["finished"]<9:raise ValueError("Development gate must pass")
    if stage=="test":
        d=json.loads((folder/"replication.json").read_text())
        if d["n"]!=20 or d["finished"]<14 or os.environ["ICL_BC_RENDERER"]!="Mesa software EGL":
            raise ValueError("Qualification requires passed replication and stock Mesa")
    original=ORIGINAL/f"q{n}";base=json.loads((original/"frozen.json").read_text());model=ParkingCNN().eval()
    if digest(frozen.parent/"best-visual-gate.pt")!=spec["checkpoint_sha256"] or digest(Path(__file__))!=spec["design"]["gate_source"]:
        raise ValueError("Frozen visual gate changed")
    if digest(original/"frozen.json")!=spec["design"]["source"]:raise ValueError("Base motor BC changed")
    if any(digest(Path(p))!=h for p,h in base["design"]["codes"].items()):raise ValueError("Frozen base code changed")
    if digest(original/"foreground-moments.npz")!=base["representation"]:raise ValueError("Optical representation changed")
    ck=torch.load(folder/"best-visual-gate.pt",map_location="cpu",weights_only=True)
    model.load_state_dict(ck["model"]);cut=ck["validation"]["cut"]
    with np.load(original/"foreground-moments.npz") as d:visual=MomentEncoder(dict(d))
    pairs=[]
    for p,h in base["records"].items():
        if digest(Path(p))!=h:raise ValueError("Frozen camera record changed")
        with np.load(p) as d:pairs.append((d["camera_history"],d["action"]))
    motor=VisualGateCycles(pairs);out=folder/f"{stage}.json"
    r=json.loads(out.read_text()) if out.exists() else dict(manifest_sha256=digest(frozen),rows=[])
    if r["manifest_sha256"]!=digest(frozen):raise ValueError("Conflicting policy in score history")
    done={row["seed"] for row in r["rows"]};start,count=SPLITS[stage]
    env=DeltaXY("camera","full")
    try:
        for i in range(count):
            for q in range(1,5):
                seed=start+10000*q+i
                if seed in done:continue
                motor.reset();visual.reset();env.unwrapped.quadrants=(q,)
                peak=move=0.;touch=False;park=False;park_ticks=0
                with camera_turn():
                    obs,_=env.reset(seed=seed);assert_hidden_target(env)
                    for t in range(150):
                        if set(obs)!={"rgb","proprio","goal"}:raise ValueError("Unexpected camera inputs")
                        z=visual.observe(obs["rgb"],obs["proprio"],obs["goal"])
                        if not motor.pending:
                            patch=crop(obs["rgb"],obs["goal"],visual.transform)
                            park=model(torch.from_numpy(patch[None])).sigmoid().item()>=cut
                        park_ticks+=int(park)
                        obs,_,term,trunc,info=env.step(motor.act_with_gate(z,park))
                        if (term or trunc)!=(t==149):raise ValueError("Unexpected duration")
                        peak=max(peak,float(info["peak"]));move=max(move,float(info["displacement"]))
                        touch|=bool(info["contact"])
                r["rows"].append(dict(seed=seed,quadrant=q,renderer=os.environ["ICL_BC_RENDERER"],peak=peak,
                        final=float(info["overlap"]),finished=bool(info["success"]),reached=peak>=.9,
                        moved=move>.02,contact=touch,park_ticks=park_ticks))
                r.update(n=len(r["rows"]),**{k:sum(v[k] for v in r["rows"]) for k in
                         ("finished","reached","contact","moved")})
                write(out,r);print(out,seed,r["rows"][-1],flush=True);block-=1
                if not block:return
    finally:env.close()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("prepare","dev","replication","test"));p.add_argument("per_q",type=int,choices=(64,256))
    p.add_argument("--block",type=int,default=2);a=p.parse_args();torch.set_num_threads(1)
    OUT.mkdir(parents=True,exist_ok=True);freeze(OUT/"protocol.json",PROTOCOL)
    if a.stage=="prepare":fit(a.per_q)
    else:score(a.per_q,a.stage,a.block)

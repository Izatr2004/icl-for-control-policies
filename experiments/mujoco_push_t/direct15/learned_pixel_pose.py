"""Learn optical pose relative to demonstrated terminal images, using only recorded RGB and goals."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
import torch
from torch import nn
from torch.nn import functional as F

from bc_data import CAMERA_DATA,successful
from benchmark import write
from env import CENTER
from motor_bc import save
from pixel_intent import OUT as ORIGINAL,digest,freeze
from pixel_moments import foreground,points
from script_demos import ROOT

OUT=ROOT/"learned-camera-embedding"
SIZE=40
CANVAS=58
BINS=48
SEED=223609


def crop_mask(mask,center,size):
    x=center[0]+np.arange(size)-(size-1)/2;y=center[1]+np.arange(size)-(size-1)/2
    xi=np.floor(x).astype(int);yi=np.floor(y).astype(int);dx=(x-xi)[None];dy=(y-yi)[:,None]
    def sample(ys,xs):
        okx=(xs>=0)&(xs<mask.shape[1]);oky=(ys>=0)&(ys<mask.shape[0])
        return mask[ys.clip(0,mask.shape[0]-1)[:,None],xs.clip(0,mask.shape[1]-1)[None,:]]*oky[:,None]*okx[None,:]
    a=sample(yi,xi)*(1-dx)+sample(yi,xi+1)*dx
    b=sample(yi+1,xi)*(1-dx)+sample(yi+1,xi+1)*dx
    return np.rint(255*(a*(1-dy)+b*dy)).astype(np.uint8)


def sources(paths,transform):
    rng=np.random.default_rng(SEED);background=[]
    for p in paths[::max(1,len(paths)//60)]:
        with np.load(p) as d:
            a=d["obs_rgb"];background.append(a[rng.integers(150)])
    bg=np.median(np.stack(background),axis=0).astype(np.int16)
    clouds=[];masks=[]
    for p in paths:
        with np.load(p) as d:imgs=d["obs_rgb"];g=d["obs_goal"][-1];low=np.flatnonzero(d["action"][:,2]<=0)
        if not len(low):continue
        ticks=np.unique(np.linspace(low[-1]+1,149,min(8,149-low[-1]),dtype=int))
        for t in ticks:
            uv=points(foreground(imgs[t]))
            if len(uv)>=22:
                # Goal center and relative heading are defined by the successful
                # demonstration; no simulated current object position or angle is read.
                metric=(uv@transform[:2]+transform[2]-g)/5
                clouds.append(metric[:,0]+1j*metric[:,1])
        for t in rng.integers(0,150,8):
            red=foreground(imgs[t]);uv=points(red)
            if len(uv)<22:continue
            change=np.abs(imgs[t].astype(np.int16)-bg).max(axis=-1)>19
            mask=crop_mask(change&~red,uv.mean(0),CANVAS)>127
            if mask.mean()>.04:masks.append(mask)
    return clouds,np.stack(masks)


def raster(cloud,inv,center):
    xy=np.column_stack((cloud.real,cloud.imag))@inv+center
    start=np.floor(xy).astype(int);weight=xy-start
    canvas=np.zeros((CANVAS,CANVAS),np.float32)
    for dx,dy in ((0,0),(0,1),(1,0),(1,1)):
        x=start[:,0]+dx;y=start[:,1]+dy
        valid=(x>=0)&(x<CANVAS)&(y>=0)&(y<CANVAS)
        w=(weight[:,0] if dx else 1-weight[:,0])*(weight[:,1] if dy else 1-weight[:,1])
        np.add.at(canvas,(y[valid],x[valid]),w[valid])
    return canvas


def examples(paths,M,n):
    clouds,occlusion=sources(paths,M);rng=np.random.default_rng(SEED+1)
    area=np.array([len(z) for z in clouds]);full=np.flatnonzero(area>=np.quantile(area,.64))
    xs=[];ys=[];inv=np.linalg.inv(M[:2])*5
    while len(xs)<n:
        k=len(xs);idx=rng.choice(full) if k%3 else rng.integers(len(clouds))
        angle=rng.uniform(-np.pi,np.pi);center=(CANVAS-1)/2+rng.uniform(-.5,.5,2)
        z=clouds[idx]*np.exp(1j*angle)
        red=raster(z,inv,center)>rng.uniform(.35,.66)
        if k%4!=0:
            occ=occlusion[rng.integers(len(occlusion))]
            if rng.random()<.5:occ=np.rot90(occ,rng.integers(1,4))
            red &= ~np.roll(occ,rng.integers(-4,5,size=2),axis=(0,1))
        pix=points(red)
        if len(pix)<18:continue
        mean=pix.mean(axis=0)
        delta=-(mean-center)@M[:2]/5
        xs.append(crop_mask(red,mean,SIZE));ys.append([angle,*delta])
    return torch.from_numpy(np.stack(xs)),torch.from_numpy(np.array(ys,np.float32))


class OpticalCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.shared=nn.Sequential(nn.Conv2d(1,16,3,padding=1),nn.GroupNorm(4,16),nn.SiLU(),
            nn.Conv2d(16,20,3,stride=2,padding=1),nn.GroupNorm(4,20),nn.SiLU(),
            nn.Conv2d(20,32,3,stride=2,padding=1),nn.GroupNorm(4,32),nn.SiLU(),
            nn.Flatten(),nn.Linear(32*10*10,192),nn.LayerNorm(192),nn.SiLU(),nn.Linear(192,144),nn.SiLU())
        self.logits=nn.Linear(144,BINS);self.offset=nn.Linear(144,2*BINS);self.residual=nn.Linear(144,BINS)
        self.register_buffer("angles",torch.arange(BINS)*2*np.pi/BINS)
    def forward(self,image):
        z=self.shared(image.float()[:,None]/255)
        return self.logits(z),self.offset(z).reshape(-1,BINS,2),self.residual(z)


def objective(net,x,y):
    logits,offset,angular=net(x);diff=y[:,:1]-net.angles
    diff=torch.atan2(diff.sin(),diff.cos());w=(diff.cos()*145.).softmax(1)
    z=F.smooth_l1_loss(offset,(y[:,None,1:]/.04).expand_as(offset),beta=.12,reduction="none").mean(-1)
    a=F.smooth_l1_loss(angular,(diff/.12).clamp(-2.,2.),beta=.3,reduction="none")
    return (w*(-logits.log_softmax(1)+1.7*z+.10*a)).sum(1).mean()


class LearnedEncoder:
    def __init__(self,net,transform,mass):
        self.net=net.eval();self.M=transform;self.mass=float(mass);self.angles=np.arange(BINS)*2*np.pi/BINS
        self.reset()
    def reset(self):
        self.prior=None;self.previous=None;self.center=None;self.heading=None;self.previous_mass=0;self.raw=None
    def prepare(self,im):
        mask=foreground(im);uv=points(mask)
        if len(uv)<12:return mask,None,None,0
        mean=uv.mean(axis=0);center=CENTER+(mean@self.M[:2]+self.M[2])/5
        return mask,crop_mask(mask,mean,SIZE),center,len(uv)
    def advance(self,info,pro,g,values):
        mask,patch,center,mass=info
        if self.previous is None or not np.array_equal(mask,self.previous):
            if patch is not None:
                logits,off,res=values
                like=np.exp((logits-logits.max())*.85)
                if self.prior is not None:like*=.99*gaussian_filter1d(self.prior,1.6,mode="wrap")+.01/BINS
                self.prior=like/like.sum()
                direction=self.prior@np.exp(1j*(self.angles+np.clip(res,-2,2)*.12))
                self.heading=np.array([direction.imag,direction.real])/max(abs(direction),1e-6)
                estimate=center+.04*(self.prior@off)
                if self.raw is not None:
                    shared=np.count_nonzero(mask&self.previous)
                    added=mass-shared;removed=self.previous_mass-shared
                    balanced=1.-abs(added-removed)/max(1,added+removed)
                    confidence=.15+.78*np.clip(mass/self.mass,0,1)**3
                    estimate=confidence*estimate+(1-confidence)*(self.center+(center-self.raw)*balanced)
                self.raw=center;self.previous_mass=mass;self.center=estimate
            if self.center is None:self.center=pro[12:14].copy();self.heading=np.array([0.,1.])
            self.previous=mask
        return np.r_[5*(pro[12:14]-self.center),10*pro[14],5*(CENTER+g/5-self.center),self.heading].astype(np.float32)
    @torch.inference_mode()
    def observe(self,im,pro,g):
        info=self.prepare(im);patch=info[1]
        vals=tuple(v[0].numpy() for v in self.net(torch.from_numpy(patch[None]))) if patch is not None else None
        return self.advance(info,pro,g,vals)
    @torch.inference_mode()
    def trajectory(self,ims,prs,gs):
        self.reset();info=[self.prepare(im) for im in ims];valid=[i[1] for i in info if i[1] is not None]
        output=[];values=iter(zip(*(v.numpy() for v in self.net(torch.from_numpy(np.stack(valid)))))) if valid else iter(())
        for f,pro,g in zip(info,prs,gs):
            output.append(self.advance(f,pro,g,next(values) if f[1] is not None else None))
        return np.stack(output)


def validation_arrays(paths):
    smoke=[]
    for p in paths:
        with np.load(p) as d:smoke.append(tuple(d[k] for k in ("obs_rgb","obs_proprio","obs_goal")))
    return smoke


def validate(net,M,mass,val):
    encoder=LearnedEncoder(net,M,mass);errors=[]
    for row in val:
        s=encoder.trajectory(*row)[-1]
        errors.append([float(np.linalg.norm(s[3:5])/5),float(abs(np.arctan2(s[-2],s[-1]))*180/np.pi)])
    quant=np.percentile(errors,[50,90,100],axis=0)
    return dict(terminal_goal_xy_m=quant[:,0].tolist(),relative_heading_deg=quant[:,1].tolist(),n=len(errors))


def fit(n):
    folder=OUT/f"q{n}";folder.mkdir(parents=True,exist_ok=True);original=ORIGINAL/f"q{n}"
    if not (original/"frozen.json").exists():raise SystemExit(75)
    if (folder/"result.json").exists():return
    src=original/"frozen.json";m=json.loads(src.read_text())
    paths=[Path(p) for p in m["design"]["training_rgb"]]
    valid=[CAMERA_DATA/"validation"/p.name for group in successful("validation",4) for p in group]
    freeze(folder/"design.json",dict(input_manifest=digest(src),source=digest(Path(__file__)),
           optical_supervision="visible successful terminal goal, relative rotation of raw observations, distractors from other RGB frames",
           validation=[p.name for p in valid],seed=SEED))
    with np.load(original/"foreground-moments.npz") as d:M=d["transform"];mass=float(d["mass"])
    torch.manual_seed(SEED);rng=np.random.default_rng(SEED)
    x,y=examples(paths,M,32000 if n==64 else 64000)
    val=validation_arrays(valid);net=OpticalCNN()
    opt=torch.optim.AdamW(net.parameters(),lr=.0004,weight_decay=.0001)
    best=1e8;last=folder/"resume.pt";step0=0
    if last.exists():
        ck=torch.load(last,map_location="cpu",weights_only=False);net.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"]);rng.bit_generator.state=ck["rng"];step0=ck["step"];best=ck["best"]
    end=3000 if n==64 else 6000
    for step in range(step0+1,end+1):
        ids=rng.integers(len(x),size=64)
        net.train();opt.zero_grad(set_to_none=True);loss=objective(net,x[ids],y[ids])
        loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
        if step%500==0:
            net.eval();metrics=validate(net,M,mass,val)
            # Offline terminal validation only. Approximate errors include the
            # recorded demonstrator's residual to its requested placement.
            err=metrics["terminal_goal_xy_m"][1]*100.+metrics["relative_heading_deg"][1]/10.
            if err<best:
                best=err;save(folder/"optics.pt",dict(model=net.state_dict(),metrics=metrics,step=step))
            save(last,dict(model=net.state_dict(),opt=opt.state_dict(),rng=rng.bit_generator.state,step=step,best=best))
            print("frozen-pixel validation",n,step,metrics,flush=True)
    chosen=torch.load(folder/"optics.pt",map_location="cpu",weights_only=True)
    write(folder/"result.json",dict(metrics=chosen["metrics"],selected_update=chosen["step"],sha256=digest(folder/"optics.pt")))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("per_q",type=int,choices=(64,256))
    a=p.parse_args();torch.set_num_threads(1);fit(a.per_q)

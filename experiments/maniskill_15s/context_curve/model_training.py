"""Train one goal-blind motor ICL per source and a goal-conditioned BC on scripted episodes."""
import argparse
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from icl_model import Learner
from protocol import EPISODES, IMAGE_SIZE, ROOT, STEPS, TIMES, group_file, groups, hidden, write_json

UPDATES, BATCH, QUERIES = 24000, 16, 16
VALID_EVERY = 1000
LAGS = (8, 4, 1, 0)
BC_PATH = ROOT / "bc" / "best.pt"


def save_weights(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    torch.save(data, temp)
    temp.replace(path)


def experiment_dir(source, seed):
    return ROOT / "models" / source / f"seed-{seed}"


class Bank:
    def __init__(self, source, split):
        self.groups = [g for g in groups() if g.split == split]
        states, actions, images = [], [], []
        for g in self.groups:
            with np.load(group_file(source,g)) as d:
                obs = d["obs"][:EPISODES]
                if source == "neil":
                    states.append(obs[..., :21])
                    images.append(d["rgb"][:EPISODES])
                else:
                    states.append(hidden(obs))
                actions.append(d["action"][:EPISODES])
            assert np.allclose(obs[...,21:23],g.xy,atol=2e-5)
        self.states = torch.from_numpy(np.stack(states)).cuda()
        self.actions = torch.from_numpy(np.stack(actions)).cuda()
        self.images = torch.from_numpy(np.stack(images)).cuda() if images else None
        t = torch.tensor(TIMES,device="cuda")
        self.demo_states = self.features(self.states[:,:,t], self.images[:,:,t] if images else None)
        self.demo_actions = self.actions[:,:,t]

    @staticmethod
    def features(state, rgb):
        return torch.cat((state,rgb.float()/255),dim=-1) if rgb is not None else state

    def stats(self):
        std,mean = torch.std_mean(self.states,dim=(0,1,2),unbiased=False)
        if self.images is not None:
            # Frames already lie in [0,1], the input scale for the NatureCNN.
            return (torch.cat((mean,mean.new_zeros(3*IMAGE_SIZE**2))),
                    torch.cat((torch.where(std<.01,1.,std),std.new_ones(3*IMAGE_SIZE**2))))
        return mean, torch.where(std<.01,1.,std)

    def sample(self, gen, k, batch=BATCH, queries=QUERIES):
        g = torch.randint(len(self.groups),(batch,),device="cuda",generator=gen)
        order = torch.rand(batch,EPISODES,device="cuda",generator=gen).argsort(1)
        ep = order.gather(1,torch.randint(k,EPISODES,(batch,queries),device="cuda",generator=gen))
        t = torch.randint(STEPS,(batch,queries),device="cuda",generator=gen)
        ind = (g[:,None],ep,t)
        query = self.features(self.states[ind],self.images[ind] if self.images is not None else None)
        context = (g[:,None],order[:,:k])
        return self.demo_states[context].flatten(1,2), self.demo_actions[context].flatten(1,2), query, self.actions[ind]


class CameraEncoder(nn.Module):
    """Neil's NatureCNN layout, summed with a separate robot-state projection."""
    def __init__(self,width):
        super().__init__()
        self.robot=nn.Linear(21,width)
        self.cnn=nn.Sequential(nn.Conv2d(3,32,8,4),nn.ReLU(),nn.Conv2d(32,64,4,2),nn.ReLU(),
                               nn.Conv2d(64,64,3,1),nn.ReLU(),nn.Flatten())
        with torch.no_grad():
            flat=self.cnn(torch.zeros(1,3,IMAGE_SIZE,IMAGE_SIZE)).shape[1]
        self.project=nn.Linear(flat,width)

    def forward(self,x):
        robot=self.robot(x[...,:21])
        if not x.numel():
            return robot
        frame=x[...,21:].reshape(-1,3,IMAGE_SIZE,IMAGE_SIZE).contiguous(memory_format=torch.channels_last)
        return robot+self.project(self.cnn(frame)).reshape_as(robot)


class IndependentQueries(Learner):
    """Pack independent query states behind one causal context, with identical query positions."""
    def __init__(self, mean, scale):
        super().__init__(len(mean),7)
        if len(mean)==21+3*IMAGE_SIZE**2:
            self.state_encoder=CameraEncoder(self.backbone.config.n_embd)
        self.register_buffer("mean",mean)
        self.register_buffer("scale",scale)
        self.masks = {}
        if self.backbone.config._attn_implementation != "sdpa":
            raise RuntimeError("Packed independent queries require SDPA")

    def multi(self,s,a,q):
        g = self.backbone
        pairs = torch.stack((self.state_encoder((s-self.mean)/self.scale),self.action_encoder(a)),dim=2).flatten(1,2)
        n, m = pairs.shape[1], q.shape[1]
        if n + 1 > g.config.n_positions:
            raise ValueError("Support exceeds position budget")
        key = (n,m,q.device)
        if key not in self.masks:
            mask = torch.ones(n+m,n+m,dtype=torch.bool,device=q.device).tril()
            mask[n:,n:] = torch.eye(m,dtype=torch.bool,device=q.device)
            pos = torch.arange(n+m,device=q.device).clamp_max(n)
            self.masks[key] = mask[None,None],pos
        mask,pos = self.masks[key]
        z = torch.cat((pairs,self.state_encoder((q-self.mean)/self.scale)),dim=1) + g.wpe(pos)
        for layer in g.h:
            z=layer(z,attention_mask=mask,use_cache=False)[0]
        return self.action_head(g.ln_f(z[:,n:]))

    def context(self,s,a):
        return self.cache_context((s-self.mean)/self.scale,a)

    def encoded_context(self,encoded,a):
        if not encoded.shape[1]:
            return None
        pairs=torch.stack((encoded,self.action_encoder(a)),dim=2).flatten(1,2)
        return self.backbone(inputs_embeds=pairs,use_cache=True).past_key_values

    def online(self,cache,q):
        x = self.state_encoder((q-self.mean)/self.scale)[:,None]
        z = self.backbone(inputs_embeds=x,past_key_values=cache,use_cache=False).last_hidden_state
        return self.action_head(z[:,0]).float().clamp(-1,1)


@torch.inference_mode()
def validation(model,bank):
    model.eval()
    gen=torch.Generator(device="cuda").manual_seed(161239)
    losses=[]
    with torch.autocast("cuda",dtype=torch.bfloat16):
        for k in (0,1,4,8,12,16,20):
            for _ in range(2):
                s,a,q,y=bank.sample(gen,k,12,16)
                losses.append((model.multi(s,a,q).float()-y).square().mean())
    model.train()
    return torch.stack(losses).mean().item()


def fit_student(source,seed):
    out=experiment_dir(source,seed)
    out.mkdir(parents=True,exist_ok=True)
    training,val=Bank(source,"train"),Bank(source,"val")
    torch.manual_seed(seed)
    model=IndependentQueries(*training.stats()).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=0,fused=True)
    gen=torch.Generator(device="cuda").manual_seed(seed+900)
    rng=np.random.default_rng(seed+801)
    best=float("inf")
    start=0
    if (out/"last.pt").is_file():
        ck=torch.load(out/"last.pt",weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        gen.set_state(ck["gen"].cpu())
        rng.bit_generator.state=ck["rng"]
        start,best=ck["step"],ck["best"]
    write_json(out/"config.json",dict(source=source,seed=seed,updates=UPDATES,prompts_per_step=BATCH,
        independent_queries_per_prompt=QUERIES,train_goals=len(training.groups),episodes_per_goal=EPISODES,
        time_indices=TIMES.tolist(),context_counts=list(range(21)),layers=12,width=256,heads=8,
        student_view="goal-hidden 64x64 RGB NatureCNN plus 21 robot fields" if source=="neil" else "28 goal-hidden state fields",
        normalization="training only",checkpoint_selection="mean held-out Q1-Q3 action MSE",teacher_actions="7 joint deltas"))
    rate_start=time.monotonic()
    for step in range(start+1,UPDATES+1):
        k=int(rng.integers(21))
        s,a,q,y=training.sample(gen,k)
        warm=min(1.,step/600)
        cosine=.1+.9*(1+math.cos(math.pi*max(0,step-600)/(UPDATES-600)))/2
        for group in opt.param_groups:
            group["lr"]=1e-4*warm*cosine
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            loss=(model.multi(s,a,q).float()-y).square().mean()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        if step%50==0 or step==1:
            rate=(step-start)/(time.monotonic()-rate_start)
            write_json(out/"progress.json",dict(step=step,total=UPDATES,updates_per_second=rate,
                       seconds_left=(UPDATES-step)/rate,updated=time.time(),loss=loss.item()))
        if step%VALID_EVERY==0 or step==UPDATES:
            score=validation(model,val)
            if score<best:
                best=score
                save_weights(out/"best.pt",dict(model=model.state_dict(),step=step,validation_mse=best))
            print("update",step,"validation MSE",score,"best",best,flush=True)
        if step%250==0:
            save_weights(out/"last.pt",dict(model=model.state_dict(),opt=opt.state_dict(),gen=gen.get_state(),
                         rng=rng.bit_generator.state,step=step,best=best))
    if not (out/"best.pt").is_file():
        raise RuntimeError("Missing validation-selected weights")


def load_student(source,seed):
    ck=torch.load(experiment_dir(source,seed)/"best.pt",map_location="cuda",weights_only=True)
    model=IndependentQueries(ck["model"]["mean"],ck["model"]["scale"]).cuda()
    model.load_state_dict(ck["model"])
    return model.eval()


def endpoint_path(src):
    return ROOT/"models"/src/"endpoint_bc.pt"


def fit_endpoint(src):
    """Numerical control baseline on the same Q1–Q3 source trajectories as its ICL."""
    from pusht_state_bc import BCPolicy,compute_state_stats
    def data(split):
        x,y=[],[]
        for g in groups():
            if g.split==split:
                with np.load(group_file(src,g)) as d:
                    s=d["obs"][:EPISODES].reshape(-1,31)
                    x.append(np.concatenate((hidden(s),s[:,21:23]),axis=1))
                    y.append(d["action"][:EPISODES].reshape(-1,7))
        return np.concatenate(x),np.concatenate(y)
    xp,yp=data("train")
    xv,yv=data("val")
    mean,_,scale=compute_state_stats(xp)
    model=BCPolicy(30,7,mean,scale,hidden=256,depth=3).cuda()
    x,y,v,t=(torch.from_numpy(z).cuda() for z in (xp,yp,xv[::11],yv[::11]))
    opt=torch.optim.AdamW(model.parameters(),lr=3e-4,fused=True)
    best=float("inf")
    for i in range(1,5001):
        ix=torch.randint(len(x),(512,),device="cuda")
        loss=(model(x[ix])-y[ix]).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if i%500==0:
            with torch.no_grad():
                error=(model(v)-t).square().mean().item()
            if error<best:
                best=error
                save_weights(endpoint_path(src),dict(config=model.config,state_dict=model.state_dict(),
                             extra=dict(step=i,validation_mse=error)))


class BCRollout:
    """Build the same four causal state frames used by offline BC training."""
    def __init__(self,model):
        self.model=model
        self.reset()

    def reset(self):
        self.history=[]

    def __call__(self,obs):
        if not self.history:
            self.history=[obs]*max(LAGS)
        self.history.append(obs)
        state=torch.cat([self.history[-1-lag] for lag in LAGS],-1)
        self.history.pop(0)
        return self.model.act(state)


def load_bc():
    from pusht_state_bc import load_policy
    return BCRollout(load_policy(BC_PATH,"cuda").eval())


def fit_bc():
    from pusht_state_bc import BCPolicy, compute_state_stats
    from collect import read_rows,restore,sim_env
    training_x,training_y=[],[]
    counts={}
    t=np.maximum(np.arange(STEPS)[:,None]-np.array(LAGS),0)
    for g in groups():
        if g.split not in ("train","bc_q4"):
            continue
        with np.load(group_file("script",g)) as d:
            use=d["overlap"][:,-1]>=.90
            st=d["obs"][use]
            training_x.append(st[:,t].reshape(-1,31*len(LAGS)))
            training_y.append(d["action"][use].reshape(-1,7))
            counts[g.split]=counts.get(g.split,0)+int(use.sum())
    x=np.concatenate(training_x)
    mean,_,scale=compute_state_stats(x)
    x=torch.from_numpy(x).cuda()
    y=torch.from_numpy(np.concatenate(training_y)).cuda()
    torch.manual_seed(381)
    # Keep one candidate per training budget and choose using closed-loop task success.
    model=BCPolicy(31*len(LAGS),7,mean,scale,hidden=512,depth=3).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.0004,weight_decay=.00001,fused=True)
    val_groups=[g for g in groups() if g.split=="val"]
    ids=np.arange(8)
    rowlist=[read_rows(g,ids) for g in val_groups]
    rows={k:np.concatenate([r[k] for r in rowlist]) for k in rowlist[0]}
    goals=np.repeat([g.xy for g in val_groups],len(ids),axis=0)
    env=sim_env(len(goals),"jimmy")
    best=(-1,float("-inf"))
    scores=[]
    start=time.monotonic()
    try:
        for i in range(1,12001):
            selected=torch.randint(len(x),(768,),device="cuda")
            predict=model(x[selected])
            loss=(predict-y[selected]).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if i%1000:
                continue
            with torch.inference_mode():
                driver=BCRollout(model.eval())
                obs,_=restore(env,rows,goals)
                for _ in range(STEPS):
                    obs,_,_,trunc,info=env.step(driver(obs))
                assert trunc.all()
                distance=(obs[:,24:26]-obs[:,21:23]).norm(dim=-1).mean().item()
                n=int(info["success"].sum())
            scores.append(dict(step=i,finished=n,episodes=len(goals),final_distance_m=distance))
            if (n,-distance)>best:
                best=(n,-distance)
                save_weights(BC_PATH,dict(config=model.config,state_dict=model.state_dict(),extra=scores[-1]))
            write_json(ROOT/"bc"/"validation.json",dict(training_episodes=counts,history_lags=LAGS,
                selection="native finish count, then mean final distance",scores=scores,
                elapsed_seconds=time.monotonic()-start))
            model.train()
    finally:
        env.close()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("bc","train"))
    p.add_argument("source",nargs="?")
    p.add_argument("seed",type=int,nargs="?")
    args=p.parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    if args.stage=="bc":
        fit_bc()
    else:
        fit_student(args.source,args.seed)
        if args.seed==11 and args.source!="neil":
            fit_endpoint(args.source)

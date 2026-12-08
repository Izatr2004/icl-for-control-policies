"""Fine-tune the direct-script transformer on active contacts and demonstrated withdrawal."""
import argparse
import json
import math
import time
import numpy as np
import torch
from torch.nn import functional as F
from collect import sim_env
from model_training import save_weights
from protocol import STEPS, write_json
from repair_eval import Cohort
from repair_policy import LAGS, FUTURE, CHUNK, body, yaw_basis
from repair_train import ScriptData, rollout
from refit_policy import CONTACTS, Execution, RefitMotor
from refit_run import EXTRA_EPISODES, OUT, bank_path, old_file, study_groups

MILESTONES={"base":(0,1500,4200), "expanded":(2500,7000,13000,18500)}
READOUTS=("inverse@0.46","inverse@0.76","direct@0.46","direct@0.76")


def rank(row):
    return row["finished"],row["reached"],row["peak"],-row["finish_cm"]


def choose(pool,n):
    return pool[torch.randint(len(pool),(n,),device=pool.device)]


def fit_centers(points):
    # Fit contact classes to observed stick locations on training pushes.
    v=points[::9].contiguous()
    v=v[v.norm(dim=-1)<.17]
    centres=[v[v.square().sum(-1).argmin()]]
    for _ in range(CONTACTS-1):
        d=torch.cdist(v,torch.stack(centres)).amin(-1)
        centres.append(v[d.argmax()])
    centres=torch.stack(centres)
    for _ in range(25):
        cls=torch.cdist(v,centres).argmin(-1)
        centres=torch.stack([v[cls==i].mean(0) for i in range(CONTACTS)])
    if not torch.isfinite(centres).all():
        raise ValueError("Empty observed contact class")
    return centres


class Examples:
    def __init__(self,data,model,initialize):
        self.data=data
        data.infer_training_anchors(model)
        x,y=data.x,data.y
        cur=x[:,:-1]
        rot=yaw_basis(x)
        basis=rot[:,:-1]
        rel_tip=body(cur[...,14:16]-cur[...,21:23],basis)
        dist=(x[:,1:,21:23]-cur[...,21:23]).norm(dim=-1)
        rot_step=body(rot[:,1:],basis)
        turn=torch.atan2(rot_step[...,1],rot_step[...,0]).abs()
        moving=(dist+.065*turn>.0015)&(cur[...,16]<.05)&(rel_tip.norm(dim=-1)<.18)&((cur[...,23]-.02).abs()<.015)
        if initialize:
            model.contact_centers.copy_(fit_centers(rel_tip[moving]))
            mean=rot[data.success,-1].mean(0)
            model.terminal_basis.copy_(F.normalize(mean,dim=0))
        t=torch.arange(STEPS,device=x.device)[None,:]
        nxt=torch.where(moving,t,STEPS).flip([1]).cummin(1).values.flip([1])
        future_site=rel_tip.gather(1,nxt.clamp_max(STEPS-1)[...,None].expand(-1,-1,2))
        cls=torch.cdist(future_site.reshape(-1,2),model.contact_centers).argmin(-1).reshape_as(nxt)
        self.contact=torch.where((nxt<STEPS)&(nxt-t<80),cls,CONTACTS)
        delta=(cur[...,21:23]-x[:,-1:,21:23]).norm(dim=-1)
        angle=body(basis,rot[:,-1:])
        pose_error=delta+.065*torch.atan2(angle[...,1],angle[...,0]).abs()
        # The block has settled when the rest of a successful demonstration stays
        # within 5 mm equivalent pose error of its own observed final position.
        self.settled=(pose_error.flip([1]).cummax(1).values.flip([1])<.005)&data.success[:,None]
        norm=y.norm(dim=-1)
        reference=data.tokens[:,:,:2].quantile(.5,dim=1).repeat_interleave(data.per_goal,dim=0)
        close=(cur[...,21:23]-reference[:,None]).norm(dim=-1)<.045
        indices=lambda mask: torch.where(mask.flatten())[0]
        self.active=indices((norm>.15)&~self.settled)
        self.push=indices((norm>.15)&~self.settled&(nxt-t<=2)&(nxt<STEPS))
        self.fine=indices((norm>.12)&close&~self.settled)
        self.lifting=indices(self.settled&(norm>.075))
        self.quiet=indices(self.settled&(norm<=.075))
        self.hard=indices(close&~self.settled)
        self.negative=indices(~self.settled)
        self.uniform=torch.arange(len(x)*STEPS,device=x.device)
        self.lags=torch.tensor(LAGS,device=x.device)
        self.future=torch.tensor(FUTURE,device=x.device)
        self.chunk=torch.arange(CHUNK,device=x.device)
        self.counts={s:int(len(getattr(self,s))) for s in ("active","push","fine","lifting","quiet","hard","negative","uniform")}
        if min(self.counts.values())<1:
            raise ValueError(self.counts)

    def sample(self,n,terminal=False):
        if terminal:
            pools=(self.lifting,self.quiet,self.hard,self.negative)
            sizes=(3*n//10,2*n//10,3*n//10)
        else:
            pools=(self.active,self.push,self.fine,self.uniform)
            sizes=(4*n//10,2*n//10,2*n//10)
        nrows=(*sizes,n-sum(sizes))
        ix=torch.cat([choose(p,k) for p,k in zip(pools,nrows)])
        ep,t=ix//STEPS,ix%STEPS
        x,y=self.data.x,self.data.y
        h=x[ep[:,None],(t[:,None]-self.lags).clamp_min(0)]
        h=torch.where(torch.rand(n,1,1,device=x.device)<(.06 if terminal else .15),h[:,-1:],h)
        if terminal:
            # Use more reliable, distinct supports to learn the alignment boundary.
            aid=torch.randint(len(self.data.anchors)//2,len(self.data.anchors),(n,),device=x.device)
        else:
            aid=torch.randint(len(self.data.anchors),(n,),device=x.device)
        goal=self.data.anchors[aid,ep]
        yy=y[ep[:,None],(t[:,None]+self.chunk).clamp_max(STEPS-1)]
        if terminal:
            return h,goal,yy,self.settled[ep,t]
        poses=x[ep[:,None],(t[:,None]+self.future).clamp_max(STEPS),14:17]
        return h,goal,yy,poses,self.contact[ep,t]


def sample(banks,n,terminal=False):
    base=banks[0].sample(n//len(banks),terminal)
    if len(banks)==1:
        return base
    second=banks[1].sample(n-n//2,terminal)
    return tuple(torch.cat((a,b),dim=0) for a,b in zip(base,second))


def directory(stage,seed):
    return OUT/"models"/f"seed-{seed}"/stage


def train(stage,seed):
    root=directory(stage,seed)
    root.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(seed+21840)
    model=RefitMotor().cuda()
    prev=old_file(seed) if stage=="base" else directory("base",seed)/"best.pt"
    ck=torch.load(prev,map_location="cuda",weights_only=True)
    missing,extra=model.load_state_dict(ck["model"],strict=stage!="base")
    if stage=="base" and (extra or any(not n.startswith(("contact_","settled.","withdraw.","terminal_basis")) for n in missing)):
        raise ValueError((missing,extra))
    model.context.requires_grad_(False)
    model.context.eval()
    full=MILESTONES[stage][-1]
    if (root/"completed.json").exists():
        return
    original=ScriptData("train",True)
    banks=[Examples(original,model,initialize=stage=="base")]
    if stage=="expanded":
        more=ScriptData("extra",True,group_list=study_groups("extra"),archive=lambda g:bank_path("data",g),per_goal=EXTRA_EPISODES)
        banks.append(Examples(more,model,initialize=False))
    extra_params=list(model.settled.parameters())+list(model.withdraw.parameters())
    new_ids={id(p) for p in extra_params}
    motor_params=[p for p in model.parameters() if p.requires_grad and id(p) not in new_ids]
    motor_opt=torch.optim.AdamW(motor_params,lr=.00017,weight_decay=.0008,fused=True)
    terminal_opt=torch.optim.AdamW(extra_params,lr=.00055,weight_decay=.0008,fused=True)
    saved=root/"resume.pt"
    history=[]; first=0; best=None
    cohort=Cohort("val"); val=ScriptData("val")
    conditions=[(16,"correct",mode) for mode in READOUTS]
    env=sim_env(cohort.n*len(conditions),"script")
    start=time.monotonic()
    if saved.exists():
        state=torch.load(saved,map_location="cuda",weights_only=False)
        model.load_state_dict(state["model"])
        motor_opt.load_state_dict(state["motor"]);terminal_opt.load_state_dict(state["terminal"])
        torch.cuda.set_rng_state(state["rng"].cpu())
        first,history,best=state["step"]+1,state["history"],state["best"]
    write_json(root/"config.json",dict(seed=seed,stage=stage,initial_weights=str(prev),
        validation_starts=cohort.n,milestones=MILESTONES[stage],readouts=READOUTS,
        teacher_data=[b.counts for b in banks],support_exclusion="Query episode excluded from all its support banks"))
    def update_terminal(n):
        loss=model.terminal_loss(*sample(banks,n,True))
        terminal_opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(extra_params,3.)
        terminal_opt.step()
        return loss
    try:
        if first==0 and stage=="base":
            for _ in range(1400):
                update_terminal(384)
        for step in range(first,full+1):
            if step:
                for pg in motor_opt.param_groups:
                    pg["lr"]=(.000035 if stage=="base" else .000045)+(.00010 if stage=="base" else .00018)*(1+math.cos(math.pi*step/full))/2
                for pg in terminal_opt.param_groups:
                    pg["lr"]=.00012+.00022*(1+math.cos(math.pi*step/full))/2
                loss=model.active_loss(*sample(banks,320))
                motor_opt.zero_grad(set_to_none=True);loss.backward()
                torch.nn.utils.clip_grad_norm_(motor_params,3.)
                motor_opt.step()
                update_terminal(256)
            if step in MILESTONES[stage]:
                scores=[r for _,r in rollout(model,env,cohort,val,conditions,runner=Execution)]
                for row in scores:
                    row.update(step=step,stage=stage)
                    if step>0 and (best is None or rank(row)>rank(best)):
                        best=row
                        save_weights(root/"best.pt",dict(model=model.state_dict(),selection=row,seed=seed))
                history.extend(scores)
                write_json(root/"validation.json",history)
                print("validation",step,[(r["mode"],r["finished"],r["reached"]) for r in scores],flush=True)
                model.train();model.context.eval()
            if step%400==0 or step in MILESTONES[stage]:
                save_weights(saved,dict(step=step,model=model.state_dict(),motor=motor_opt.state_dict(),
                    terminal=terminal_opt.state_dict(),rng=torch.cuda.get_rng_state(),history=history,best=best))
                print("step",step,"elapsed",round(time.monotonic()-start),flush=True)
        if best is None:
            raise ValueError("No validation-selected retrained checkpoint")
        write_json(root/"completed.json",best)
    finally:
        env.close()


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=tuple(MILESTONES));p.add_argument("seed",type=int)
    args=p.parse_args()
    torch.set_num_threads(1);torch.set_float32_matmul_precision("high")
    train(args.stage,args.seed)

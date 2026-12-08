"""Learn contact choice and withdrawal from the motion in direct script trajectories."""
import torch
from torch import nn
from torch.nn import functional as F
from repair_policy import MotorTransformer, arm_features, body, mlp, yaw_basis

CONTACTS = 12


class RefitMotor(MotorTransformer):
    def __init__(self):
        super().__init__()
        self.contact_scores=nn.Linear(192,CONTACTS+1)
        self.contact_feature=mlp((CONTACTS+1,64,192))
        nn.init.zeros_(self.contact_feature[-1].weight)
        nn.init.zeros_(self.contact_feature[-1].bias)
        self.settled=mlp((6,96,96,64,1))
        self.withdraw=mlp((27,192,192,96,8))
        self.register_buffer("terminal_basis",torch.tensor([1.,0.]))
        self.register_buffer("contact_centers",torch.zeros(CONTACTS,2))

    def motor(self,h,goal):
        z=self.encode_history(h,goal)
        logits=self.contact_scores(z)
        z=z+self.contact_feature(logits.softmax(-1))
        return (*self.readouts(z,h[:,-1]),logits)

    def terminal_features(self,x,goal):
        current=yaw_basis(x)
        rel=body(goal-x[:,21:23],current)/.015
        angle=body(self.terminal_basis.expand_as(current),current)
        return torch.cat((rel,torch.asinh(rel),angle[:,1:]/.11,(1-angle[:,:1])/.08),-1).clamp(-20,20)

    def stop_outputs(self,h,goal):
        x=h[:,-1]
        tip=x[:,14:17]
        motion=(tip-h[:,1,14:17])/.04
        robot=torch.cat((arm_features(x),body(tip[:,:2]-x[:,21:23],yaw_basis(x))/.12,
                         (tip[:,2:3]-.02)/.05,motion,(x[:,23:24]-.02)/.03),-1)
        withdraw=self.withdraw(robot)
        return self.settled(self.terminal_features(x,goal)).squeeze(-1),withdraw[:,:7],withdraw[:,7]

    def active_loss(self,h,goal,y,poses,contact):
        scores,paths,commands,logits=self.motor(h,goal)
        target=self.targets(h[:,-1],poses)
        per_path=F.smooth_l1_loss(paths,target[:,None].expand_as(paths),beta=.2,reduction="none").mean((-1,-2))
        per_action=F.smooth_l1_loss(commands,y[:,None].expand_as(commands),beta=.25,reduction="none").mean((-1,-2))
        best=(per_path+.35*per_action).detach().argmin(-1)
        ix=torch.arange(len(y),device=y.device)
        inverse=self.inverse_action(h[:,-1],target[:,0])
        return ((per_path[ix,best]+per_action[ix,best]).mean()+.20*F.cross_entropy(scores,best)+
                F.smooth_l1_loss(inverse,y[:,0],beta=.20)+.18*F.cross_entropy(logits,contact))

    def terminal_loss(self,h,goal,y,settled):
        classification,actions,active=self.stop_outputs(h,goal)
        loss=F.binary_cross_entropy_with_logits(classification,settled.float())
        # A withdrawing stick moves for just a few ticks, then stays still.
        # Both portions of the demonstrated action sequence are supervised.
        targets=y[:,0]
        is_moving=targets.norm(dim=-1)>.075
        error=F.smooth_l1_loss(actions,targets,beta=.18,reduction="none").mean(-1)
        motor=(error+.12*F.binary_cross_entropy_with_logits(active,is_moving.float(),reduction="none"))
        return loss+(motor*settled).sum()/settled.sum().clamp_min(1)


class Execution:
    """A frozen student acts using only its inferred goal and causal observation history."""
    def __init__(self,model,inferred,conditions,n):
        self.model,self.goal=model,inferred
        modes=[c[-1] for c in conditions for _ in range(n)]
        self.inverse=torch.tensor([m.startswith("inverse") for m in modes],device=inferred.device)[:,None]
        self.threshold=torch.tensor([float(m.split("@")[1]) for m in modes],device=inferred.device)
        self.withdrawing=torch.zeros(len(modes),dtype=torch.bool,device=inferred.device)

    def __call__(self,h):
        model=self.model
        scores,paths,cmds,_=model.motor(h,self.goal)
        ix=torch.arange(len(h),device=h.device)
        best=scores.argmax(-1)
        inv=model.inverse_action(h[:,-1],paths[ix,best,0])
        action=torch.where(self.inverse,inv,cmds[ix,best,0])
        confidence,withdraw,active=model.stop_outputs(h,self.goal)
        prob=confidence.sigmoid()
        self.withdrawing=(prob>=self.threshold)|(self.withdrawing&(prob>=.23))
        withdrawal=withdraw*active.sigmoid()[:,None]
        return torch.where(self.withdrawing[:,None],withdrawal,action).clamp(-1,1)

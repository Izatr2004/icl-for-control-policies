"""A goal-hidden transformer for direct motor imitation, conditioned on observed demonstrations."""
from collections import deque

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from icl_model import Learner


HORIZON = 150
SUPPORT = np.linspace(0, HORIZON-1, 25, dtype=int)
PAST = np.array([6, 2, 0])
PREDICT = 6
COMMIT = 3
MODES = 5
DELTA = .02
UNIT = .06


def body(xy, yaw):
    s,c = yaw.split(1,dim=-1)
    x,y = xy.split(1,dim=-1)
    return torch.cat((c*x+s*y,-s*x+c*y),dim=-1)


def world_np(xy, yaw):
    s,c = yaw
    return np.stack((c*xy[...,0]-s*xy[...,1],s*xy[...,0]+c*xy[...,1]),axis=-1)


class DemonstrationEncoder(nn.Module):
    """Attend to two trajectories separately; pool observable endpoints using learned confidence."""
    def __init__(self):
        super().__init__()
        self.gpt = Learner(9, 3, width=48, layers=2, heads=4)
        self.empty = nn.Parameter(torch.zeros(2))

    def demo_features(self, states, actions):
        b,k,n,_ = states.shape
        # Center the trace on its own end so confidence transfers to new goal locations.
        end = states[:,:,-1,3:5]
        centered = torch.cat(((states[...,:2]-end[:,:,None])/.12, states[...,2:3]/.06,
                              (states[...,3:5]-end[:,:,None])/.12, states[...,5:7], states[...,7:9]/.10),dim=-1)
        encoded = centered.reshape(b*k,n,9)
        out = self.gpt(encoded, actions.reshape(b*k,n,3), encoded[:,-1]).reshape(b,k,3)
        center = end + .025*torch.tanh(out[...,:2])
        return center,out[...,2:]

    def forward(self, states, actions):
        if states.shape[1] == 0:
            return self.empty.expand(states.shape[0],2)
        center,confidence=self.demo_features(states,actions)
        return (confidence.softmax(dim=1)*center).sum(dim=1)


def physical_features(states, old, previous, anchor):
    yaw = states[...,5:7]
    tip = body(states[...,7:9],yaw)
    goal = body(anchor[:,None,:]-states[...,3:5],yaw)
    tip_motion = body(states[...,:2]-old[...,:2],yaw)
    obj_motion = body(states[...,3:5]-old[...,3:5],yaw)
    relative_yaw = states[...,5]*old[...,6]-states[...,6]*old[...,5]
    scene = torch.cat((goal/.08, torch.asinh(goal/.012), yaw),dim=-1)
    each = torch.cat((scene, tip/.08, states[...,2:3]/.06, tip_motion/.02, obj_motion/.014,
                      relative_yaw[...,None]/.15, body(previous[...,:2],yaw),previous[...,2:]),dim=-1)
    return each,scene[:,-1]


class ChunkStudent(nn.Module):
    def __init__(self):
        super().__init__()
        self.context = DemonstrationEncoder()
        d = 96
        self.embed = nn.Sequential(nn.Linear(17,d),nn.LayerNorm(d),nn.SiLU(),nn.Linear(d,d))
        self.lag = nn.Parameter(torch.zeros(1,len(PAST),d))
        block = nn.TransformerEncoderLayer(d,4,3*d,dropout=0.,activation=F.gelu,
                                           batch_first=True,norm_first=True)
        self.motor_transformer = nn.TransformerEncoder(block,2,enable_nested_tensor=False)
        self.trunk = nn.Sequential(nn.Linear(d+17,192),nn.LayerNorm(192),nn.SiLU(),nn.Linear(192,192),nn.SiLU())
        self.park = nn.Sequential(nn.Linear(6,96),nn.SiLU(),nn.Linear(96,64),nn.SiLU(),nn.Linear(64,1))
        self.intent = nn.Linear(192,2*MODES*2)
        self.score = nn.Linear(192,2*MODES)
        self.commands = nn.Sequential(nn.Linear(192+2*MODES*2,192),nn.LayerNorm(192),nn.SiLU(),
                                      nn.Linear(192,2*MODES*PREDICT*3))

    def motor_features(self, history, old, previous, anchor):
        x, scene = physical_features(history,old,previous,anchor)
        h = self.motor_transformer(self.embed(x)+self.lag)[:,-1]
        h = self.trunk(torch.cat((h,x[:,-1]),dim=-1))
        return h,scene

    def motor_heads(self,h,scene):
        intent = self.intent(h)
        commands = self.commands(torch.cat((h,intent),dim=-1)).reshape(-1,2,MODES,PREDICT,3)
        return self.park(scene).squeeze(-1), self.score(h).reshape(-1,2,MODES), commands, intent.reshape(-1,2,MODES,2)

    def motor(self, history, old, previous, anchor):
        return self.motor_heads(*self.motor_features(history,old,previous,anchor))

    def forward(self, support, action, history, old, previous):
        anchor = self.context(support,action)
        return (*self.motor(history,old,previous,anchor),anchor)


def loss(model,b,*,immediate=False):
    if "anchor" in b:
        center=b["anchor"]
        gate,scores,commands,intents=model.motor(b["history"],b["old"],b["previous"],center)
    else:
        gate,scores,commands,intents,center=model(b["support"],b["support_actions"],b["history"],b["old"],b["previous"])
    ix=torch.arange(len(gate),device=gate.device)
    mode=b["park"].long()
    pred=commands[ix,mode]
    target=b["commands"][:,None].expand_as(pred)
    xyerr=F.smooth_l1_loss(pred[...,:2],target[...,:2],beta=.15,reduction="none")
    lifterr=F.binary_cross_entropy_with_logits(pred[...,2],(target[...,2]>0).float(),reduction="none")
    if immediate:
        weights=pred.new_tensor((4.,2.,1.,1.,1.,1.))/10.
        xyerr=xyerr.mean(-1)
        xy=(xyerr*weights).sum(-1)+xyerr[...,0]
        lift=(lifterr*weights).sum(-1)
    else:
        xy=xyerr.mean((-1,-2))
        lift=lifterr.mean(-1)
    way=intents[ix,mode]
    aim=F.smooth_l1_loss(way,b["intent"][:,None].expand_as(way),beta=.15,reduction="none").mean(-1)
    cost=xy+.65*lift+.35*aim
    best=cost.detach().argmin(-1)
    value=cost[ix,best].mean()+.32*F.cross_entropy(scores[ix,mode],best)
    value+=.65*F.binary_cross_entropy_with_logits(gate,b["park"].float())
    # Cross-episode supervision comes exclusively from a separate completed query trace.
    if "anchor" not in b and b["support"].shape[1]:
        err=F.smooth_l1_loss(center/.04,b["end"]/.04,beta=.25,reduction="none").mean(-1)
        value+=.45*(err*b["finished"]).sum()/b["finished"].sum().clamp_min(1)
    return value


class Actor:
    def __init__(self,model,states,actions,commit=COMMIT):
        self.model=model
        self.commit=commit
        self.center=model.context(torch.tensor(states[None]),torch.tensor(actions[None]))
        self.states=deque(maxlen=int(PAST.max())+2)
        self.issued=deque(maxlen=int(PAST.max())+2)
        self.prev=np.zeros(3,np.float32)
        self.pending=deque()

    def observe(self,state):
        if not self.states:
            self.states.extend([state]*(self.states.maxlen-1))
            self.issued.extend([self.prev]*(self.issued.maxlen-1))
        self.states.append(state); self.issued.append(self.prev)

    def motor_inputs(self):
        def history(seq,extra=0):
            return torch.from_numpy(np.stack([seq[-1-int(k)-extra] for k in PAST])[None])
        return history(self.states),history(self.states,1),history(self.issued),self.center

    def predict_targets(self,state,n):
        gate,scores,pred,_=self.model.motor(*self.motor_inputs())
        parked=int(gate[0].sigmoid()>=.65)
        winner=int(scores[0,parked].argmax())
        chunk=pred[0,parked,winner,:n].numpy()
        return state[:2]+UNIT*world_np(chunk[:,:2],state[5:7]),chunk[:,2]

    def issue(self,state,target,lift):
        self.prev=np.r_[np.clip((target-state[:2])/DELTA,-1.,1.),1. if lift>0 else -1.].astype(np.float32)
        return self.prev

    @torch.inference_mode()
    def __call__(self,state):
        self.observe(state)
        if not self.pending:
            targets,logits=self.predict_targets(state,self.commit)
            self.pending.extend(zip(targets,logits))
        target, lift=self.pending.popleft()
        return self.issue(state,target,lift)


class TemporalEnsemble(Actor):
    """Reobserve each tick and average the causally available predictions for that tick."""
    def __init__(self,model,states,actions,commit=1):
        if commit!=1:raise ValueError("The temporal ensemble must reobserve every tick")
        super().__init__(model,states,actions,commit)
        self.predictions=deque(maxlen=PREDICT)

    @torch.inference_mode()
    def __call__(self,state):
        self.observe(state)
        self.predictions.appendleft(self.predict_targets(state,PREDICT))
        ages=np.arange(len(self.predictions))
        weights=np.exp(-ages/2.)
        xy,logits=zip(*[(targets[age],lifts[age]) for age,(targets,lifts) in enumerate(self.predictions)])
        target=np.average(xy,axis=0,weights=weights)
        lift=np.average(np.tanh(np.asarray(logits)/2.),weights=weights)
        return self.issue(state,target,lift)

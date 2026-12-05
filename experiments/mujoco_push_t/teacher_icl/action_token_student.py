"""Learn a goal from observed contact-transition tokens and training-only pseudo-labels."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import GPT2Config,GPT2Model

from data import ROOT,group_path,groups,student_state,episode_seed,stroke_paths
from state_student import save,write


TICKS=32
FEATURES=20
STEPS=1600
BASE=ROOT/'action-token-student'
CONTEXTS=('none','one','correct','wrong')
CONFIG=dict(width=64,layers=2,heads=4,backbone_positions=128,
            tokens_per_complete_demonstration=TICKS,query_tokens=1,max_prompt_tokens=2*TICKS+1,
            support_token='single observed pose, motor command and finite differences per selected timestamp',
            selection='clock coverage, first low-height commands after lowering and latest T movement',
            coordinate_frame='physical last observed displacement heading of each support',
            target='inverse estimate on three training demonstrations; training code does not read true goals',
            validation='first two indices in each of Q1,Q2,Q3; query slot 3; next of two indices for wrong context',
            training_steps=STEPS,checkpoint='fixed final step without validation selection',
            source_seeds=dict(ppo=22821,bc=84739))


def support_tokens(state,action):
    """Pure observation preprocessing shared by training and deployment."""
    tip=state[:,:2]
    xy=state[:,3:5]
    endpoint=xy[-1]
    vel=np.diff(xy,axis=0,prepend=xy[:1])
    lifted=action[:,2]>0
    moved=np.flatnonzero(np.linalg.norm(vel,axis=1)>.0004)
    if len(moved):
        final=moved[-1]
        heading=xy[final]-xy[max(0,final-4)]
        if np.linalg.norm(heading)<.0004:heading=vel[final]
        heading=heading/np.linalg.norm(heading)
    else:
        heading=np.array([1.,0.])
    dx,dy=heading
    frame=np.array([[dx,-dy],[dy,dx]],np.float32)
    issued=action[:,:2]*np.array([.30,.40],np.float32)
    seq=np.arange(len(state))
    first_push=np.zeros(len(state),bool)
    for t in np.flatnonzero(~lifted & np.r_[True,lifted[:-1]]):
        j=t
        while j<len(state) and not lifted[j] and state[j,2]>=.025:j+=1
        if j<len(state) and not lifted[j] and j>t:first_push[j]=True
    # Reserve first/last frames, the last five push onsets and their neighboring
    # commands, late observable movement, then fill remaining slots by time coverage.
    ids={0,len(state)-1}
    for j in np.flatnonzero(first_push)[-5:]:
        ids.update(np.clip([j-1,j,j+1],0,len(state)-1).tolist())
    ids.update(moved[-8:].tolist())
    while len(ids)<TICKS:
        distance=np.min(np.abs(seq[:,None]-np.array(sorted(ids))[None,:]),axis=1)
        ids.add(int(distance.argmax()))
    t=np.array(sorted(ids))
    assert len(t)==TICKS
    tail=0
    for a in action[::-1]:
        if not lifted[-1] or not np.array_equal(a,action[-1]):break
        tail+=1
    yaw=np.arctan2(state[:,5],state[:,6])-np.arctan2(dy,dx)
    prev=np.maximum(seq-1,0)
    x=np.column_stack([((xy-endpoint)@frame)/.045,((tip-xy)@frame)/.12,
        ((issued-tip)@frame)/.070,((issued-xy)@frame)/.12,
        ((issued-issued[prev])@frame)/.035,(vel@frame)/.006,
        np.sin(yaw),np.cos(yaw),state[:,2]/.08,action[:,2],first_push.astype(float),
        seq/(len(seq)-1),np.full(len(seq),dx),np.full(len(seq),dy)])
    assert x.shape[1]==FEATURES
    return np.clip(x[t],-10,10).astype(np.float32),endpoint.astype(np.float32),frame,np.float32(min(tail/12,1))


class ActionTokenStudent(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone=GPT2Model(GPT2Config(vocab_size=1,n_positions=128,n_embd=64,n_layer=2,n_head=4,
                                n_inner=256,resid_pdrop=0,embd_pdrop=0,attn_pdrop=0,use_cache=False))
        self.encode=nn.Linear(FEATURES+3,64)
        self.query=nn.Linear(9,64)
        self.reliability=nn.Linear(64,1)
        self.local_offset=nn.Linear(64,2)
        self.prior=nn.Linear(64,2)
        self.face=nn.Linear(64,8)
        self.hold_scale=nn.Parameter(torch.zeros(()))
        self.register_buffer('query_scale',torch.tensor([.2,.3,.1,.2,.3,1.,1.,.2,.3]))
        for layer in (self.reliability,self.local_offset,self.face):
            nn.init.zeros_(layer.bias)
            nn.init.zeros_(layer.weight)

    def forward(self,x,endpoint,frame,held,initial):
        b,k=x.shape[:2]
        query=self.query(initial/self.query_scale)[:,None,:]
        if k:
            difference=endpoint-endpoint.mean(dim=1,keepdim=True)
            local=(difference.unsqueeze(-2)@frame).squeeze(-2).clamp(-.15,.15)/.03
            descriptors=torch.cat((local,held[...,None]),dim=-1)
            inp=torch.cat((x,descriptors[:,:,None].expand(-1,-1,TICKS,-1)),dim=-1)
            prompt=torch.cat((self.encode(inp).reshape(b,k*TICKS,64),query),dim=1)
        else:prompt=query
        h=self.backbone(inputs_embeds=prompt).last_hidden_state
        last=h[:,-1]
        if k:
            ends=h[:,TICKS-1:-1:TICKS]
            offset=.024*self.local_offset(ends).tanh()
            corrections=endpoint+(offset.unsqueeze(-2)@frame.transpose(-1,-2)).squeeze(-2)
            scores=self.reliability(ends).squeeze(-1)+self.hold_scale*held
            goal=(scores.softmax(1)[:,:,None]*corrections).sum(dim=1)
        else:
            corrections=endpoint
            goal=.18*self.prior(last).tanh()
        return goal,self.face(last),corrections


def load_training(source):
    items=[]
    for q,i in groups('train'):
        # An explicit allowlist keeps metadata targets and success out of training.
        trajectory,events=stroke_paths(source,'train',q,i)
        with np.load(trajectory) as raw:
            state=raw['state'];action=raw['action'];digest=str(raw['checkpoint_sha256'])
        with np.load(BASE/source/'train-pseudolabels'/f'q{q}-{i:03d}.npz') as f:
            assert str(f['trajectory_sha256'])==hashlib.sha256(state.tobytes()+action.tobytes()).hexdigest()
            target=(f['estimated_goal']-np.array([.44,0])).astype(np.float32)
            confidence=np.float32(1 if f['reliable_terminal_holds']>0 else .2)
        with np.load(events) as ev:
            assert digest==str(ev['checkpoint_sha256'])
            slots=ev['episode'];features=ev['options'];face=ev['selected_face'].astype(np.int64)
        views=[support_tokens(s,a) for s,a in zip(state,action)]
        items.append(dict(views=tuple(np.stack(vals) for vals in zip(*views)),initial=state[:,0],
                          slots=slots,options=features,face=face,target=target,confidence=confidence,digest=digest))
    if len(items)!=72 or len({i['digest'] for i in items})!=1:raise RuntimeError('Expected 72 source-matched goals')
    return items


def batch(items,rng,k,n=24):
    rows=[]
    for j in rng.integers(len(items),size=n):
        item=items[j]; e=rng.integers(len(item['face'])); slot=item['slots'][e]
        supports=rng.permutation(np.flatnonzero(np.arange(3)!=slot))[:k]
        views=[v[supports] for v in item['views']]
        rows.append((*views,item['initial'][slot],item['options'][e],item['face'][e],item['target'],item['confidence']))
    return tuple(torch.from_numpy(np.stack(c)) for c in zip(*rows))


def train(source,folder,resume=False,max_updates=None):
    items=load_training(source)
    seed=CONFIG['source_seeds'][source.split('-')[1]]
    torch.manual_seed(seed);rng=np.random.default_rng(seed)
    model=ActionTokenStudent()
    optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=.01)
    start=1
    progress=folder/'training-progress.pt'
    if resume and progress.is_file():
        ck=torch.load(progress,map_location='cpu',weights_only=True)
        if ck['config']!=CONFIG or ck['source']!=source or ck['teacher_sha256']!=items[0]['digest']:
            raise RuntimeError('Training resume point differs from the registered method or teacher')
        model.load_state_dict(ck['model'])
        optimizer.load_state_dict(ck['optimizer'])
        rng.bit_generator.state=ck['numpy_rng']
        torch.set_rng_state(ck['torch_rng'])
        start=ck['step']+1
    end=min(STEPS,start+max_updates-1) if max_updates else STEPS
    for step in range(start,end+1):
        k=int(rng.choice([0,1,2],p=[.10,.30,.60]))
        x,end,frames,held,initial,options,face,target,conf=batch(items,rng,k)
        goal,coef,individual=model(x,end,frames,held,initial)
        scale=.005 if k else .09
        err=F.smooth_l1_loss(goal/scale,target/scale,reduction='none').mean(1)
        loss=(err*conf).sum()/conf.sum()
        if k:
            valid=(held>=.6)*conf[:,None]
            single=F.smooth_l1_loss(individual/.005,target[:,None].expand_as(individual)/.005,
                                    reduction='none').mean(-1)
            loss=loss+.25*(single*valid).sum()/valid.sum().clamp_min(1)
        loss=loss+F.cross_entropy((coef[:,None]*options).sum(-1),face)
        optimizer.zero_grad(set_to_none=True);loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
        if step%400==0:print(source,'training',step,float(loss.detach()),flush=True)
        if resume and (step%400==0 or step==end):
            save(progress,dict(config=CONFIG,source=source,teacher_sha256=items[0]['digest'],step=step,
                 model=model.state_dict(),optimizer=optimizer.state_dict(),
                 numpy_rng=rng.bit_generator.state,torch_rng=torch.get_rng_state()))
    if end<STEPS:return
    save(folder/'frozen.pt',dict(model=model.state_dict(),step=STEPS,config=CONFIG,teacher_sha256=items[0]['digest']))
    write(folder/'protocol.json',dict(config=CONFIG,training_groups=len(items),train_episodes=3*len(items),
          face_events=sum(len(i['face']) for i in items),parameters=sum(p.numel() for p in model.parameters()),
          pseudo_high_confidence=sum(bool(i['confidence']==1) for i in items)))


@torch.inference_mode()
def validate(source,folder):
    from control import SharedXY
    from env import CENTER
    from goal_baseline import query
    from strokes import Selector
    ck=torch.load(folder/'frozen.pt',map_location='cpu',weights_only=True)
    if ck['config']!=CONFIG:raise RuntimeError('Checkpoint protocol changed')
    model=ActionTokenStudent().eval();model.load_state_dict(ck['model'])
    caches={}
    for q,i in groups('validation'):
        if i>=2:continue
        with np.load(group_path(source,'validation',q,i)) as d:
            assert str(d['checkpoint_sha256'])==ck['teacher_sha256']
            views=[support_tokens(s,a) for s,a in zip(d['state'][:2],d['action'][:2])]
            caches[q,i]=tuple(np.stack(v) for v in zip(*views))
    current=ROOT/'diagnostics'/f'{source}-development-goal-selector.json'
    original=json.loads(current.read_text())
    refs={r['seed']:r for r in original['rows'] if r['target']=='estimated' and r['selector']=='student'}
    env=SharedXY(True,'state');rows=[]
    try:
        for (q,i),correct in caches.items():
            seed=episode_seed('validation',q,i,3)
            # The true goal is restricted to creating/scoring the physical benchmark.
            env.unwrapped.quadrants=(q,)
            env.reset(seed=seed,options={'goal_xy':np.asarray(refs[seed]['goal_xy'])})
            initial=torch.from_numpy(student_state(env.unwrapped)[None])
            for context in CONTEXTS:
                k={'none':0,'one':1,'correct':2,'wrong':2}[context]
                view=caches[q,(i+1)%2] if context=='wrong' else correct
                inputs=tuple(torch.from_numpy(v[None,:k]) for v in view)
                goal,w,_=model(*inputs,initial)
                selector=Selector(use_metric=True)
                selector.actor.weight.copy_(w)
                result=query(env,selector,'validation',q,i,CENTER+goal[0].numpy())
                rows.append(dict(context=context,**result))
            print(source,'validated all contexts for seed',seed,flush=True)
    finally:env.close()
    summary={}
    for c in CONTEXTS:
        z=[r for r in rows if r['context']==c]
        summary[c]=dict(n=len(z),reached=sum(r['reached'] for r in z),finished=sum(r['finished'] for r in z),
                          median_error_mm=float(1000*np.median([r['goal_error_m'] for r in z])),
                          mean_final=float(np.mean([r['final_overlap'] for r in z])))
    write(folder/'validation.json',dict(conditions=summary,rows=rows,source=source,
          original_correct=original['conditions']['estimated-student']))
    print(source,'validation',summary,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',choices=('state-ppo','state-bc'),nargs='+')
    args=p.parse_args()
    sys.path.append(str(Path('.local/mujoco-oc/venv/lib/python3.11/site-packages').resolve()))
    torch.set_num_threads(1)
    for source in args.source:
        folder=BASE/source
        folder.mkdir(parents=True,exist_ok=True)
        if not (folder/'frozen.pt').exists():train(source,folder)
        if not (folder/'validation.json').exists():validate(source,folder)

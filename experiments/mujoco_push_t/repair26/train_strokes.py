"""On-policy PPO over eight physically distinct contact faces at stroke boundaries."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from benchmark import OUT, write
from control import SharedXY
from env import TARGET_YAW
from strokes import Selector, StrokeActor

ROOT = OUT/'repair26'/'state'


def run_episode(env, selector, seed, q, mode, observation=None):
    env.unwrapped.quadrants = (q,)
    obs, _ = env.reset(seed=seed)
    sim = env.unwrapped
    def inputs():
        if observation is not None:
            return observation(obs)
        return (*sim.block_pose, sim.tip, sim.goal_xy)
    actor = StrokeActor(selector, *inputs(), seed=seed+1, mode=mode)
    rewards = []
    peak = 0.
    def potential():
        xy, yaw = sim.block_pose
        return 2*sim.overlap - 6*np.linalg.norm(xy-sim.goal_xy) + .5*np.cos(yaw-TARGET_YAW)
    before = potential()
    for t in range(150):
        action = actor.act(*inputs())
        obs, _, term, trunc, info = env.step(action)
        after = potential()
        rewards.append(after-before + .15*info['success'] + 3.*(t==149 and info['success']))
        before = after
        peak = max(peak, info['peak'])
        if bool(term or trunc) != (t==149):
            raise RuntimeError('Incorrect episode duration')
    row = dict(seed=seed, quadrant=q, reached=bool(peak>=.90), finished=bool(info['success']),
               peak=float(peak), final=float(info['overlap']), decisions=len(actor.events))
    trace = []
    future = 0.
    for i in reversed(range(len(actor.events))):
        start, x, face, logp, value = actor.events[i]
        end = actor.events[i+1][0] if i+1<len(actor.events) else 150
        for t in reversed(range(start,end)):
            future = rewards[t] + .99*future
        trace.append((x,face,logp,value,future))
    return row,trace


def score(env,model,base,n,mode='greedy'):
    rows = [run_episode(env,model,base+(i%4+1)*10000+i//4,i%4+1,mode)[0] for i in range(n)]
    return dict(episodes=n, reached=sum(r['reached'] for r in rows), finished=sum(r['finished'] for r in rows),
                peak=float(np.mean([r['peak'] for r in rows])),rows=rows)


def update(model,opt,trace):
    x,actions,oldp,values,returns = [torch.as_tensor(np.asarray(k)) for k in zip(*trace)]
    returns = returns.float()
    adv = (returns-values).float()
    adv = (adv-adv.mean())/(adv.std()+1e-6)
    for _ in range(12):
        for batch in torch.randperm(len(x)).split(48):
            dist,v = model(x[batch])
            ratio=(dist.log_prob(actions[batch])-oldp[batch]).exp()
            objective=torch.minimum(ratio*adv[batch],ratio.clamp(.8,1.2)*adv[batch]).mean()
            loss=-objective+.05*(v-returns[batch]).square().mean()-.002*dist.entropy().mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()


def save(path, obj):
    tmp=path.with_suffix('.tmp')
    torch.save(obj,tmp)
    os.replace(tmp,path)


def train(root, batches, batch_size, use_metric=False):
    root.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.manual_seed(1741)
    model=Selector(use_metric)
    opt=torch.optim.Adam([{'params':model.actor.parameters(),'lr':.05},
                          {'params':model.value.parameters(),'lr':.012}])
    env=SharedXY(True,'state')
    try:
        last=root/'latest.pt'
        start=0
        if last.exists():
            d=torch.load(last,map_location='cpu',weights_only=True)
            model.load_state_dict(d['model'])
            opt.load_state_dict(d['optimizer'])
            torch.set_rng_state(d['rng'])
            start=d['batch']
        for b in range(start,batches):
            episodes,trace=[],[]
            for i in range(batch_size):
                j=b*batch_size+i + (50_000 if use_metric else 0)
                row,t=run_episode(env,model,34_000_000+j,j%4+1,'sample')
                episodes.append(row)
                trace.extend(t)
            update(model,opt,trace)
            save(last,dict(model=model.state_dict(),optimizer=opt.state_dict(),batch=b+1,rng=torch.get_rng_state()))
            save(root/f'policy-{b+1}.pt',model.state_dict())
            log=dict(batch=b+1,episodes=batch_size,finishes=sum(r['finished'] for r in episodes),
                     decisions=len(trace),weights=model.actor.weight.detach().numpy().tolist())
            write(root/f'rollouts-{b+1}.json',dict(**log,rows=episodes))
            print(log,flush=True)
            if b in ([1,3,7] if use_metric else [0,1,3,7,15]) or b+1==batches:
                report=score(env,model,2_200_000 if use_metric else 1601000,40 if use_metric else 16)
                write(root/f'validation-{b+1}.json',report)
                print('validation',b+1,report['finished'],report['episodes'],flush=True)
        reports=list(root.glob('validation-*.json'))
        best=max(reports,key=lambda p:(lambda r:(r['finished'],r['reached'],r['peak']))(json.loads(p.read_text())))
        selected=int(best.stem.rsplit('-',1)[1])
        model.load_state_dict(torch.load(root/f'policy-{selected}.pt',map_location='cpu',weights_only=True))
        print('selected',selected,flush=True)
        save(root/'selected.pt',model.state_dict())
        test=score(env,model,22_200_000 if use_metric else 1801000,100)
        write(root/'test.json',dict(**test,selected=selected))
        print('test',test['finished'],'/',test['episodes'],flush=True)
    finally: env.close()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=ROOT)
    p.add_argument('--batches',type=int,default=8)
    p.add_argument('--batch-size',type=int,default=8)
    p.add_argument("--use-metric", action="store_true")
    a=p.parse_args()
    if a.use_metric and a.out == ROOT:
        a.out = ROOT.parent/"state-metric"
    train(a.out,a.batches,a.batch_size,a.use_metric)

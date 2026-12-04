"""On-policy refinement from an independently trained RGB actor using a frozen pose observer."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

from camera_capacity import defer_if_busy
from benchmark import OUT, write
from camera_observer import PoseObserverActor
from camera_scratch import training_env
from camera_train import evaluate, number_scored
from control import SharedXY
from env import TARGET_YAW
from strokes import Selector
from train_strokes import save, update


ROOT=OUT/'repair26/camera-observer-ppo'
STEPS=150
BATCHES=4
BATCH_SIZE=8
DEV_BASE=103_400_000
TEST_BASE=104_600_000


def collect(env, model, seed, quadrant):
    env.unwrapped.quadrants=(quadrant,)
    obs,_=env.reset(seed=seed)
    camera=PoseObserverActor(model,mode='sample')
    decisions=[]; rewards=[]; reached=False
    def potential():
        xy,yaw=env.unwrapped.block_pose
        return 2*env.unwrapped.overlap-6*np.linalg.norm(xy-env.unwrapped.goal_xy)+.5*np.cos(yaw-TARGET_YAW)
    prev=potential()
    try:
        for tick in range(STEPS):
            previous_events=len(camera.actor.events) if camera.actor is not None else 0
            action,_,_=camera.step(obs)
            if camera.actor is not None:
                for _,features,face,logp,value in camera.actor.events[previous_events:]:
                    decisions.append((tick,features,face,logp,value))
            obs,_,term,trunc,info=env.step(action)
            if bool(term or trunc)!=(tick==STEPS-1):raise RuntimeError('Unexpected horizon')
            current=potential()
            rewards.append(current-prev+.15*info['success']+3.*(tick==STEPS-1 and info['success']))
            prev=current
            reached |= info['peak']>=.9
    finally:
        camera.close()
    returns=np.zeros(STEPS+1)
    for t in range(STEPS-1,-1,-1):
        returns[t]=rewards[t]+.99*returns[t+1]
    trace=[(features,face,logp,value,returns[t]) for t,features,face,logp,value in decisions]
    row=dict(seed=seed,quadrant=quadrant,first_selector_tick=(decisions[0][0] if decisions else None),
             decisions=len(decisions),reached=bool(reached),finished=bool(info['success']))
    return row,trace


def warmup_ok():
    root=OUT/'repair26/camera-observer-dev'
    base=json.loads((root/'FixedSeedTracker.json').read_text())
    improved=json.loads((root/'PoseObserverActor.json').read_text())
    return base['episodes']==improved['episodes']==16 and improved['finished']>=base['finished']+2


def main():
    if defer_if_busy():
        return
    ROOT.mkdir(parents=True,exist_ok=True)
    if not warmup_ok():
        write(ROOT/'complete.json',dict(status='observer did not qualify'))
        return
    initial=OUT/'repair26/camera-metric/selected.pt'
    model=Selector(use_metric=True)
    torch.manual_seed(8842)
    torch.set_num_threads(1)
    if not (ROOT/'initial.pt').exists():
        save(ROOT/'initial.pt',torch.load(initial,map_location='cpu',weights_only=True))
    if not (ROOT/'design.json').exists():
        write(ROOT/'design.json',dict(initial_checkpoint=str(initial),state_weights=False,
             observer_sha256=hashlib.sha256(Path(__file__).with_name('camera_observer.py').read_bytes()).hexdigest(),
             batches=BATCHES,batch_size=BATCH_SIZE,development_episodes=16,development_base=DEV_BASE,
             promotion='at least two more 15-second finishes than initializer',test_base=TEST_BASE,test_episodes=40))
    model.load_state_dict(torch.load(ROOT/'initial.pt',map_location='cpu',weights_only=True))
    opt=torch.optim.Adam([{'params':model.actor.parameters(),'lr':.015},{'params':model.value.parameters(),'lr':.01}])
    for b in range(BATCHES):
        ckpt=ROOT/f'batch-{b+1}.pt'
        if ckpt.is_file():
            d=torch.load(ckpt,map_location='cpu',weights_only=True)
            model.load_state_dict(d['weights'])
            opt.load_state_dict(d['optimizer'])
            torch.set_rng_state(d['rng'])
            continue
        env=training_env()
        try:
            records=[]; trace=[]
            for j in range(BATCH_SIZE):
                index=b*BATCH_SIZE+j
                row,events=collect(env,model,102_500_000+index,index%4+1)
                records.append(row);trace.extend(events)
                print('train',b,j,row,flush=True)
            update(model,opt,trace)
            write(ROOT/f'rollout-{b+1}.json',dict(episodes=BATCH_SIZE,face_decisions=len(trace),rows=records))
            save(ckpt,dict(weights=model.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state()))
        finally: env.close()
        return
    refined=ROOT/'refined.pt'
    if not refined.exists():save(refined,model.state_dict())
    names=[('initial',ROOT/'initial.pt'),('refined',refined)]
    pending=[(name, checkpoint) for name, checkpoint in names if number_scored(ROOT/f'{name}-dev.json')<16]
    if pending:
        pending.sort(key=lambda x:number_scored(ROOT/f'{x[0]}-dev.json'))
        env=training_env()
        try:
            for name, checkpoint in pending:
                if os.getloadavg()[0]>.75*len(os.sched_getaffinity(0)):
                    break
                model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True))
                evaluate(env,model,ROOT/f'{name}-dev.json',DEV_BASE,16,actor_class=PoseObserverActor)
        finally:env.close()
        return
    summaries={name:json.loads((ROOT/f'{name}-dev.json').read_text())['finished'] for name,_ in names}
    eligible=summaries['refined']>=summaries['initial']+2
    if not (ROOT/'selection.json').exists():
        write(ROOT/'selection.json',dict(refined_qualifies=eligible,development_finishes=summaries,
               refined_sha256=hashlib.sha256(refined.read_bytes()).hexdigest()))
    if eligible:
        env=SharedXY(True,'camera')
        try:
            test=ROOT/'test.json'
            evaluate(env,model,test,TEST_BASE,40,actor_class=PoseObserverActor)
            if number_scored(test)<40:return
        finally:env.close()
    write(ROOT/'complete.json',dict(refined_qualifies=eligible,development_finishes=summaries))


if __name__=='__main__':
    main()

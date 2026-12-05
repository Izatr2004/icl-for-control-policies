"""Recover hidden-goal camera features from recorded sensors and force only recorded actions."""
import argparse
import fcntl
import hashlib
import os
from pathlib import Path
import time

import numpy as np
import torch

from camera_collect import DEPLOYMENTS, schedule, sensor_input
from camera_eval import load_deployment
from camera_observer import PoseObserverActor
from control import CENTER_XY, HALF_RANGE, PUSH_Z, LIFT_Z
from data import (HORIZON, ROOT, STATE_DIM, episode_seed, group_path, save_group, write_events)
from env import CENTER


def allowed_observation(obs, supplied_goal):
    rgb,proprio=sensor_input(obs)
    return dict(rgb=rgb,proprio=proprio,goal=(np.asarray(supplied_goal)-CENTER).astype(np.float32)*5.)


def physical_features(observer, obs):
    # A neutral goal initializes this separate private model; only RGB, robot joints
    # and previously applied actions ever constrain its T-pose estimate.
    xy,yaw,tip,_,_=observer.observe(allowed_observation(obs,CENTER))
    return np.asarray([*(tip[:2]-CENTER),tip[2],*(xy-CENTER),np.sin(yaw),np.cos(yaw),
                       *(tip[:2]-xy)],dtype=np.float32)


def forecast_recorded(observer, action):
    target=np.r_[CENTER_XY+HALF_RANGE*np.clip(action[:2],-1.,1.), LIFT_Z if action[2]>0 else PUSH_Z]
    for _ in range(5):
        observer.shadow.step(observer.shadow.joint_position_action(target,0.,.8))


def hidden_initial(obs):
    observer=PoseObserverActor(None)
    try:
        return physical_features(observer,obs)
    finally:
        observer.close()


def rollout_with_goal(env, obs, selector, inferred_goal_xy):
    """Run the student's supplied selector and its inferred goal from the current reset."""
    actor=PoseObserverActor(selector)
    peak=0.
    try:
        for tick in range(HORIZON):
            action,_,_=actor.step(allowed_observation(obs,inferred_goal_xy))
            obs,_,term,trunc,info=env.step(action)
            peak=max(peak,info['peak'])
            if (term or trunc)!=(tick==HORIZON-1):
                raise RuntimeError('Unexpected camera episode length')
        return dict(reached=bool(peak>=.90),finished=bool(info['success']),peak=float(peak),
                    final=float(info['overlap']),contact_decisions=len(actor.actor.events) if actor.actor else 0)
    finally:
        actor.close()


def derive(teacher, split, q, i, source, dest, events):
    use_labels=split in ('train','validation')
    deployment=DEPLOYMENTS[teacher]
    with np.load(source) as saved:
        rgb,proprio,actions=(saved[k] for k in ('rgb','proprio','action'))
        goal=saved['goal_xy'].copy()
        seeds=saved['seeds'].copy()
        if not np.array_equal(seeds,[episode_seed(split,q,i,s) for s in range(3)]):
            raise ValueError(f'Unexpected trajectory seeds in {source}')
        digest=str(saved['checkpoint_sha256'])
        if hashlib.sha256((deployment/'selected.pt').read_bytes()).hexdigest()!=digest:
            raise RuntimeError(f'Frozen camera source differs from {source}')
        exact=saved['exact_action_sha256'].tolist() if 'exact_action_sha256' in saved else ['', '', '']
        row={k:saved[k] for k in ('action','seeds','goal_xy','quadrant','teacher','checkpoint_sha256',
                                   'finished','reached','overlap')}
    model,constructor=load_deployment(deployment) if use_labels else (None,None)
    state=np.empty((3,HORIZON,STATE_DIM),np.float32)
    records=[]
    for slot in range(3):
        observer=PoseObserverActor(None)
        expert=constructor(model, int(seeds[slot])+1) if use_labels else None
        action_digest=hashlib.sha256()
        try:
            for tick in range(HORIZON):
                obs=dict(rgb=rgb[slot,tick],proprio=proprio[slot,tick])
                state[slot,tick]=physical_features(observer,obs)
                if expert is not None:
                    # True goal enters the expert side channel only to reproduce
                    # its original labels and check every recorded command.
                    previous=len(expert.actor.events) if expert.actor else 0
                    actual,_,_=expert.step(allowed_observation(obs,goal))
                    if not np.array_equal(np.asarray(actual,np.float32),actions[slot,tick]):
                        raise RuntimeError(f'Camera command replay mismatch at {source}, {slot}, {tick}')
                    action_digest.update(np.asarray(actual,dtype='<f8').tobytes())
                    for _,options,face,_,_ in (expert.actor.events[previous:] if expert.actor else []):
                        # Actor-internal event ticks start after any camera-clearance maneuver.
                        records.append((slot,tick,options,face))
                forecast_recorded(observer,actions[slot,tick])
            if expert is not None and exact[slot] and action_digest.hexdigest()!=exact[slot]:
                raise RuntimeError(f'Unrounded camera motor command digest mismatch at {source}, slot {slot}')
        finally:
            observer.close()
            if expert is not None:
                expert.close()
    row.update(state=state,index=i,split=split,observation='RGB/proprio and recorded actions; neutral observer goal')
    if use_labels:
        write_events(events,row,records)
    save_group(dest,**row)
    print('derived',teacher,split,q,i,flush=True)


def service(teachers, per_quadrant, watch, opportunistic=False):
    pending=schedule(per_quadrant)
    while True:
        open_work=False
        progress=False
        for split,q,i in pending:
            for teacher in teachers:
                source=group_path(teacher,split,q,i)
                relative=Path(teacher,split,source.name)
                dest=ROOT/'stroke-data'/relative
                events=ROOT/'stroke-events'/relative
                if dest.exists() and (split not in ('train','validation') or events.exists()):
                    continue
                open_work=True
                if not source.exists(): continue
                if opportunistic and os.getloadavg()[0] >= .625 * len(os.sched_getaffinity(0)):
                    continue
                dest.parent.mkdir(parents=True,exist_ok=True)
                with dest.with_suffix('.lock').open('a') as lock:
                    try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError: continue
                    if dest.exists() and (split not in ('train','validation') or events.exists()): continue
                    derive(teacher,split,q,i,source,dest,events)
                    progress=True
        if not watch or not open_work:
            return
        if not progress:time.sleep(10)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('teachers',choices=tuple(DEPLOYMENTS),nargs='+')
    p.add_argument('--per-quadrant',type=int,default=24)
    p.add_argument('--watch',action='store_true')
    p.add_argument('--opportunistic',action='store_true',help='Auxiliary CPU yields between groups under host load')
    args=p.parse_args()
    torch.set_num_threads(1)
    service(args.teachers,args.per_quadrant,args.watch,args.opportunistic)

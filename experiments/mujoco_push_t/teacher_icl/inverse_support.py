"""Development-only inversion of the two observed state/action support demonstrations."""
import json
import sys
from pathlib import Path

import numpy as np


def annotations(states, actions):
    from control import CENTER_XY, HALF_RANGE
    from env import CENTER, TARGET_YAW
    from scripted import planar_model, rotation, wrap
    model=planar_model()
    contacts=[]; settled=[]; active=[]; endpoints=[]
    entries=model.points-.012*model.normal
    for st,ac in zip(states,actions):
        xy=st[:,3:5].astype(float)+CENTER
        tip=st[:,:2].astype(float)+CENTER
        yaw=np.arctan2(st[:,5].astype(float),st[:,6].astype(float))
        target=CENTER_XY+ac[:,:2].astype(float)*HALF_RANGE
        raised=ac[:,2]>0
        terminal_hold=False
        for t in np.flatnonzero(raised & np.r_[True,~raised[:-1]]):
            stop=t+1
            while stop<len(st) and raised[stop] and np.array_equal(ac[t],ac[stop]):
                stop+=1
            # Withdraw initiates exactly 12 mm from the measured tip and holds
            # for six mandatory commands. Further commands require target success.
            if stop-t>6 and abs(np.linalg.norm(target[t]-tip[t])-.012)<.00015:
                settled.extend([(xy[j],yaw[j]) for j in sorted({t+6,stop-1})])
                terminal_hold |= stop==len(st)
        endpoints.append((xy[-1],terminal_hold))
        near=(np.linalg.norm(xy-xy[-1],axis=1)<.035)&(np.abs(wrap(yaw-TARGET_YAW))<.42)
        # A low command excludes the success region at its pre-action pose.
        for j in np.flatnonzero(near & ~raised)[::2]:
            active.append((xy[j],yaw[j]))
        for start in np.flatnonzero(~raised & np.r_[True,raised[:-1]]):
            tick=start
            while tick<len(st) and not raised[tick] and st[tick,2]>=.025:
                tick+=1
            if tick==start or tick==len(st) or raised[tick] or not near[tick]:
                continue
            prev=tick-1
            entry=(target[prev]-xy[prev])@rotation(yaw[prev])
            errors=np.linalg.norm(entries-entry,axis=1)
            contact=int(np.argmin(errors))
            if errors[contact]>.00010:
                continue
            contacts.append((xy[tick],yaw[tick],tip[tick],target[tick],contact))
    return contacts,settled,active,endpoints


def push_residual(goals, observation):
    from env import TARGET_YAW
    from scripted import planar_model, rotation, wrap
    m=planar_model()
    xy,yaw,tip,issued,i=observation
    frame=rotation(yaw)
    theta=wrap(TARGET_YAW-yaw)
    err=(goals-xy)@frame+rotation(theta)@m.com-m.com
    half=.4*theta
    if abs(half)>1e-5:
        err=err@rotation(-half).T*(half/np.sin(half))
    lever=m.lever[i]
    weight=m.yaw_scale**2
    gain=weight*(theta-err@lever)/(1+weight*np.dot(lever,lever))
    force=err+gain[:,None]*lever
    normal,tangent=m.normal[i],m.tangent[i]
    ratio=np.clip((force@tangent)/np.maximum(force@normal,1e-8),-.42,.42)
    direction=normal+ratio[:,None]*tangent
    spin=direction@lever
    magnitude=np.maximum((np.sum(direction*err,axis=1)+weight*spin*theta)/
                         (np.sum(direction*direction,axis=1)+weight*spin**2),0.)
    move=(direction+spin[:,None]*m.arm_perp[i])*magnitude[:,None]
    length=np.linalg.norm(move,axis=1)
    # Near the goal the upper speed cap is rarely active. The inlier loss
    # tolerates clipped strokes and distant two-stroke subgoals.
    projected=(move@frame.T)*(np.clip(.65*length,.0025,.041)/np.maximum(length,1e-8))[:,None]
    target=xy+m.points[i]@frame.T+projected
    target+=np.clip(.10*(target-tip),-.008,.008)
    return np.linalg.norm(target-issued,axis=1)


def geometry_score(goals, contacts, settled, active, center):
    import shapely
    from env import SHAPE,TARGET_YAW
    from scripted import BOUNDARY,rotation
    outlines=shapely.polygons(BOUNDARY@rotation(TARGET_YAW).T+goals[:,None,:])
    violations=np.zeros(len(goals))
    for samples,success in ((settled,True),(active,False)):
        for xy,yaw in samples:
            shape=shapely.polygons(BOUNDARY@rotation(yaw).T+xy)
            overlap=shapely.area(shapely.intersection(outlines,shape))/SHAPE.area
            violations+=np.maximum(.9-overlap,0) if success else np.maximum(overlap-.9,0)
    if contacts:
        error=np.stack([push_residual(goals,c) for c in contacts])
        # Misidentified intermediate subgoals have a bounded influence.
        inliers=np.exp(-.5*(error/.00065)**2).sum(axis=0)
    else:
        inliers=np.zeros(len(goals))
    return inliers-180.*violations-.01*np.linalg.norm(goals-center,axis=1)/.005


def estimate(states, actions):
    contacts,settled,active,endpoints=annotations(states,actions)
    reliable=[point for point,held in endpoints if held]
    anchors=reliable or [point for point,_ in endpoints]
    center=np.mean(anchors,axis=0)
    # All bounds, spacings and loss constants are fixed before reading
    # development target metadata, which is reserved for scoring below.
    def offsets(radius,step):
        axis=np.arange(-radius,radius+step/2,step)
        xx,yy=np.meshgrid(axis,axis)
        return np.stack((xx.ravel(),yy.ravel()),axis=1)
    broad=offsets(.022,.002)
    candidates=np.concatenate([a+broad for a in [center,*anchors]])
    rank=geometry_score(candidates,contacts,settled,active,center)
    coarse=candidates[int(rank.argmax())]
    fine=coarse+offsets(.0024,.0003)
    ranked=geometry_score(fine,contacts,settled,active,center)
    best=fine[int(ranked.argmax())]
    return best,dict(usable_pushes=len(contacts),settled_constraints=len(settled),
                     active_constraints=len(active),reliable_terminal_holds=len(reliable))


def main():
    from benchmark import write
    from control import SharedXY
    from data import ROOT,episode_seed,group_path,student_state
    from env import CENTER
    from goal_baseline import query
    from state_student import SUPPORT
    from stroke_student import StrokeStudent
    from strokes import Selector
    import torch
    torch.set_num_threads(1)
    for source in ('state-ppo','state-bc'):
        student_folder=ROOT/'stroke-student'/source
        chosen=json.loads((student_folder/'selection.json').read_text())['checkpoint']
        state=torch.load(student_folder/chosen,map_location='cpu',weights_only=True)
        student=StrokeStudent().eval()
        student.load_state_dict(state['model'])
        previous=json.loads((ROOT/'diagnostics'/f'{source}-development-goal-selector.json').read_text())
        ref={r['seed']:r for r in previous['rows'] if r['target']=='estimated' and r['selector']=='student'}
        reports=[]
        env=SharedXY(True,'state')
        try:
            for index in range(2):
                for q in (1,2,3):
                    path=group_path(source,'validation',q,index)
                    with np.load(path) as f:
                        # The inverse estimator receives neither goal metadata
                        # nor overlap, finish, planner labels or teacher weights.
                        supports,actions=f['state'][:2],f['action'][:2]
                    goal,diagnostic=estimate(supports,actions)
                    seed=episode_seed('validation',q,index,3)
                    original=ref[seed]
                    env.unwrapped.quadrants=(q,)
                    env.reset(seed=seed,options={'goal_xy':np.asarray(original['goal_xy'])})
                    with torch.inference_mode():
                        _,w=student(torch.from_numpy(supports[:,SUPPORT][None]),
                                    torch.from_numpy(actions[:,SUPPORT][None]),
                                    torch.from_numpy(student_state(env.unwrapped)[None]))
                        selector=Selector(use_metric=True)
                        selector.actor.weight.copy_(w)
                        row=query(env,selector,'validation',q,index,goal)
                    reports.append(dict(original=original,inverse=row,diagnostics=diagnostic))
                    print(source,q,index,'inverse target mm',round(1000*row['goal_error_m'],3),flush=True)
        finally:
            env.close()
        results={}
        for condition in ('original','inverse'):
            rows=[r[condition] for r in reports]
            results[condition]=dict(median_goal_error_mm=float(1000*np.median([x['goal_error_m'] for x in rows])),
                mean_goal_error_mm=float(1000*np.mean([x['goal_error_m'] for x in rows])),
                finished=sum(x['finished'] for x in rows),reached=sum(x['reached'] for x in rows),
                mean_final_overlap=float(np.mean([x['final_overlap'] for x in rows])))
        write(ROOT/'diagnostics'/f'{source}-development-inverse-support.json',
              dict(source=source,split='validation',checkpoint=chosen,summary=results,rows=reports))
        print(source,results,flush=True)


if __name__=='__main__':
    sys.path.append(str(Path('.local/mujoco-oc/venv/lib/python3.11/site-packages').resolve()))
    main()

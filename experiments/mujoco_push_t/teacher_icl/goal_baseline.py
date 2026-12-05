"""Infer goal XY from the final visible T centers and run the frozen state teacher."""
import argparse
import fcntl
import hashlib
import json
import numpy as np
import torch

from benchmark import write
from control import SharedXY
from data import (HORIZON, ROOT, SPLITS, STATE_CHECKPOINTS, episode_seed, goal_for, group_path, groups)
from env import CENTER
from strokes import Selector, StrokeActor


CONDITIONS = ('true', 'correct', 'wrong', 'none')


def infer_goal(teacher, split, quadrant, index):
    with np.load(group_path(teacher, split, quadrant, index)) as d:
        expected = [episode_seed(split, quadrant, index, slot) for slot in (0, 1)]
        if not np.array_equal(d['seeds'][:2], expected):
            raise ValueError('Support seeds do not match the selected group')
        # state holds the movable T center relative to CENTER. Slot two is a query.
        last_observed_xy = d['state'][:2, -1, 3:5].astype(np.float64) + CENTER
        return last_observed_xy.mean(axis=0)


def query(env, model, split, quadrant, index, actor_goal):
    true_goal = goal_for(split, quadrant, index)
    seed = episode_seed(split, quadrant, index, 3)
    sim = env.unwrapped
    sim.quadrants = (quadrant,)
    env.reset(seed=seed, options={'goal_xy': true_goal})
    actor = StrokeActor(model, *sim.block_pose, sim.tip, actor_goal, seed=seed+1)
    peak = 0.
    for step in range(HORIZON):
        # Actor's overlap/stop logic, including the goal shape, uses actor_goal.
        command = actor.act(*sim.block_pose, sim.tip, actor_goal)
        _, _, terminated, truncated, info = env.step(command)
        peak = max(peak, info['peak'])
        if (terminated or truncated) != (step == HORIZON-1):
            raise RuntimeError('Unexpected rollout duration')
    return dict(seed=seed, quadrant=quadrant, index=index, goal_xy=true_goal.tolist(),
                actor_goal_xy=actor_goal.tolist(), goal_error_m=float(np.linalg.norm(actor_goal-true_goal)),
                reached=bool(peak>=.90), finished=bool(info['success']), peak_overlap=float(peak),
                final_overlap=float(info['overlap']))


def summary(rows):
    return dict(episodes=len(rows), reached=sum(r['reached'] for r in rows),
                finished=sum(r['finished'] for r in rows),
                average_final_overlap=float(np.mean([r['final_overlap'] for r in rows])) if rows else None,
                average_goal_error_m=float(np.mean([r['goal_error_m'] for r in rows])) if rows else None)


def run(teacher):
    ck = STATE_CHECKPOINTS[teacher]
    model=Selector(use_metric=True)
    model.load_state_dict(torch.load(ck, map_location='cpu', weights_only=True))
    model.eval()
    fingerprint=hashlib.sha256(ck.read_bytes()).hexdigest()
    out=ROOT/'goal-baseline'/teacher
    out.mkdir(parents=True, exist_ok=True)
    prior=np.mean([goal_for('train',q,i) for q,i in groups('train')],axis=0)
    protocol=dict(teacher=teacher,checkpoint_sha256=fingerprint,query_slot=3,support_slots=[0,1],
                  support_last_pre_action_tick=HORIZON-1,train_goal_prior=prior.tolist(),
                  wrong_support='next index modulo quadrant group count; same teacher, split and quadrant')
    with (out/'writer.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        env=SharedXY(True,'state')
        try:
            for split in ('test-in','test-q4'):
                path=out/f'{split}.json'
                previous=json.loads(path.read_text()) if path.exists() else {}
                if previous and previous['protocol']!=protocol:
                    raise ValueError(f'Changed baseline protocol in {path}')
                rows=previous.get('rows',[])
                finished={(r['quadrant'],r['index'],r['condition']) for r in rows}
                count=SPLITS[split][2]
                for q,index in groups(split):
                    wrong_index=(index+1)%count
                    goals={'true':goal_for(split,q,index),'correct':infer_goal(teacher,split,q,index),
                           'wrong':infer_goal(teacher,split,q,wrong_index),'none':prior}
                    for condition in CONDITIONS:
                        if (q,index,condition) in finished:
                            continue
                        row=query(env,model,split,q,index,goals[condition])
                        rows.append(dict(condition=condition,**row))
                        write(path,dict(split=split,protocol=protocol,
                              conditions={c:summary([r for r in rows if r['condition']==c]) for c in CONDITIONS},
                              rows=rows))
                    print(teacher,split,q,index,'paired diagnostic saved',flush=True)
                true=[r for r in rows if r['condition']=='true']
                if len(rows)!=sum(1 for _ in groups(split))*len(CONDITIONS):
                    raise RuntimeError(f'Incomplete final cohort for {split}')
                write(out/f'{split}-teacher-ceiling.json',dict(protocol=protocol,split=split,**summary(true),rows=true))
        finally:
            env.close()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('teacher',choices=tuple(STATE_CHECKPOINTS))
    torch.set_num_threads(1)
    run(p.parse_args().teacher)

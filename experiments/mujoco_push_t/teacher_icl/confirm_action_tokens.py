"""One registered, paired ID/Q4 confirmation of the two frozen numerical students."""
import fcntl
import hashlib
import json
from math import comb
from pathlib import Path
import sys

import numpy as np
import torch

from action_token_student import ActionTokenStudent,BASE,CONTEXTS,support_tokens
from data import HORIZON,ROOT,STATE_CHECKPOINTS,save_group,student_state
from state_student import SUPPORT
from stroke_student import StrokeStudent


DIRECTORY=ROOT/'confirmation-numerical-actions-v1'
SPLITS={'id':(0,(1,2,3),8),'q4':(1,(4,),24)}
MODELS=('old','new')


def cases():
    return [(split,q,i) for split,(_,quadrants,count) in SPLITS.items()
            for i in range(count) for q in quadrants]


def coordinates(split,q,i):
    from env import CENTER,SIGNS
    number,quadrants,count=SPLITS[split]
    if q not in quadrants or i not in range(count):raise ValueError((split,q,i))
    offset=20_000_000*number+1_000_000*q+100*i
    goal_seed=1_130_000_000+offset
    rng=np.random.default_rng(goal_seed)
    goal=CENTER+SIGNS[q-1]*rng.uniform([.025,.035],[.095,.17])
    return goal_seed,goal,1_240_000_000+offset


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def register():
    from benchmark import write
    source_files={}
    for source,teacher_path in STATE_CHECKPOINTS.items():
        oldfolder=ROOT/'stroke-student'/source
        oldpath=oldfolder/json.loads((oldfolder/'selection.json').read_text())['checkpoint']
        paths={'teacher':teacher_path,'old':oldpath,'new':BASE/source/'frozen.pt'}
        source_files[source]={m:dict(path=str(p),sha256=digest(p)) for m,p in paths.items()}
    seeds=[]
    for split,q,i in cases():
        goal_seed,goal,base=coordinates(split,q,i)
        seeds.append(dict(split=split,quadrant=q,index=i,goal_seed=goal_seed,goal_xy=goal.tolist(),
                          support_seeds=[base,base+1],fresh_query_seed=base+2,
                          same_quadrant_wrong_index=(i+1)%SPLITS[split][2]))
    assert len(seeds)==48 and len({tuple(r['goal_xy']) for r in seeds})==48
    assert len({v for r in seeds for v in [*r['support_seeds'],r['fresh_query_seed']]})==144
    protocol=dict(study='Independent numerical student confirmation; fixed after original development',
        goals_namespace=1_130_000_000,episodes_namespace=1_240_000_000,
        sampling='CENTER + quadrant signs times independent uniform offsets [.025,.095]m along X and [.035,.17]m along Y; original natural randomized T yaw, arm and T positions; fixed target yaw',
        support='two unfiltered independent demonstrations of each frozen teacher per target; slot zero used for one support',
        query='same fresh natural reset (slot two) for every system, context and source',
        conditions=list(CONTEXTS),wrong='both demonstrations from next goal cyclically in the same source, split and quadrant',
        endpoint='90% overlap after all 150 10-Hz commands; within-episode reach also recorded',
        primary='two correct versus zero and two wrong, within student and split; old versus new under identical correct support',
        secondary='one versus two correct supports, goal error, final and peak overlap and true-target teacher ceiling',
        model_selection='All six checkpoint digests frozen before confirmation; no retraining or selection on these starts',
        reporting='Per-seed rows and paired exact two-sided sign/binomial discordance p-values; descriptive, without multiplicity adjustment',
        cases=seeds,source_files=source_files)
    path=DIRECTORY/'manifest.json'
    if path.exists():
        if json.loads(path.read_text())!=protocol:raise RuntimeError('Registered protocol or weights changed')
    else:write(path,protocol)
    return protocol


def paths(source,split,q,i,directory=DIRECTORY):
    tag=f'q{q}-{i:03d}'
    return directory/'supports'/source/split/f'{tag}.npz',directory/'outcomes'/source/split/f'{tag}.json'


def load_models(files):
    from strokes import Selector
    models={'teacher':Selector(use_metric=True).eval(),'old':StrokeStudent().eval(),'new':ActionTokenStudent().eval()}
    for name,model in models.items():
        p=Path(files[name]['path'])
        if digest(p)!=files[name]['sha256']:raise RuntimeError(f'Frozen parameter mismatch: {p}')
        ck=torch.load(p,map_location='cpu',weights_only=True)
        if name!='teacher' and ck['teacher_sha256']!=files['teacher']['sha256']:raise ValueError('Mismatched data source')
        model.load_state_dict(ck if name=='teacher' else ck['model'])
    return models


def episode(env,selector,true_target,execution_target,seed,q,record=False):
    from strokes import StrokeActor
    sim=env.unwrapped
    sim.quadrants=(q,)
    env.reset(seed=seed,options={'goal_xy':true_target})
    actor=StrokeActor(selector,*sim.block_pose,sim.tip,execution_target,seed=seed+1)
    states=[];actions=[];peak=0.
    for tick in range(HORIZON):
        action=actor.act(*sim.block_pose,sim.tip,execution_target)
        if record:
            states.append(student_state(sim));actions.append(action)
        _,_,term,trunc,info=env.step(action)
        peak=max(peak,info['peak'])
        if (term or trunc)!=(tick==HORIZON-1):raise RuntimeError('Incorrect confirmation horizon')
    outcome=dict(seed=seed,finished=bool(info['success']),reached=bool(peak>=.9),peak=float(peak),
                 final=float(info['overlap']),actor_goal_xy=execution_target.tolist(),
                 goal_error_mm=float(1000*np.linalg.norm(execution_target-true_target)))
    return outcome,np.asarray(states,np.float32),np.asarray(actions,np.float32)


def collect(env,source,models,protocol,split,q,i):
    dest,_=paths(source,split,q,i)
    if dest.exists():return
    _,goal,base=coordinates(split,q,i)
    states=[];actions=[];finishes=[]
    for slot in range(2):
        r,s,a=episode(env,models['teacher'],goal,goal,base+slot,q,record=True)
        states.append(s);actions.append(a);finishes.append(r['finished'])
    save_group(dest,state=np.stack(states),action=np.stack(actions),finished=finishes,seeds=[base,base+1],
               quadrant=q,index=i,goal_xy=goal,source_sha256=protocol['source_files'][source]['teacher']['sha256'])


def load_support(source,split,q,i,teacher_digest,directory=DIRECTORY):
    path,_=paths(source,split,q,i,directory)
    _,goal,base=coordinates(split,q,i)
    with np.load(path) as f:
        assert np.array_equal(f['seeds'],[base,base+1]) and np.array_equal(f['goal_xy'],goal)
        if str(f['source_sha256'])!=teacher_digest:raise RuntimeError('Unmatched support teacher')
        s=f['state'];a=f['action']
    return prepare_support(s,a)


def prepare_support(s,a):
    converted=[support_tokens(obs,actions) for obs,actions in zip(s,a)]
    return dict(raw_s=s,raw_a=a,converted=tuple(np.stack(x) for x in zip(*converted)))


def predict(name,model,d,initial,cond):
    from env import CENTER
    from strokes import Selector
    k={'none':0,'one':1,'correct':2,'wrong':2}[cond]
    if name=='old':
        s=torch.from_numpy(d['raw_s'][:k,SUPPORT][None])
        a=torch.from_numpy(d['raw_a'][:k,SUPPORT][None])
        offset,coef=model(s,a,initial)
    elif name=='new':
        inputs=tuple(torch.from_numpy(v[None,:k]) for v in d['converted'])
        offset,coef,_=model(*inputs,initial)
    else:
        raise ValueError(name)
    selector=Selector(use_metric=True)
    selector.actor.weight.copy_(coef)
    return CENTER+offset[0].numpy(),selector


def evaluate_case(env,source,models,protocol,split,q,i):
    from benchmark import write
    _,dest=paths(source,split,q,i)
    if dest.exists():return
    _,true_target,base=coordinates(split,q,i)
    query_seed=base+2
    env.unwrapped.quadrants=(q,)
    env.reset(seed=query_seed,options={'goal_xy':true_target})
    initial=torch.from_numpy(student_state(env.unwrapped)[None])
    teacher_digest=protocol['source_files'][source]['teacher']['sha256']
    own=load_support(source,split,q,i,teacher_digest)
    wrong_i=(i+1)%SPLITS[split][2]
    different=load_support(source,split,q,wrong_i,teacher_digest)
    rows=[]
    for name in MODELS:
        for cond in CONTEXTS:
            d=different if cond=='wrong' else own
            inferred,selector=predict(name,models[name],d,initial,cond)
            out,_,_=episode(env,selector,true_target,inferred,query_seed,q)
            rows.append(dict(model=name,context=cond,**out))
    ceiling,_,_=episode(env,models['teacher'],true_target,true_target,query_seed,q)
    rows.append(dict(model='teacher',context='true-goal',**ceiling))
    write(dest,dict(source=source,split=split,index=i,quadrant=q,true_goal_xy=true_target.tolist(),rows=rows))
    print(source,split,q,i,'confirmation case committed',flush=True)


def paired(a,b):
    n=len(a)
    first=sum(x and not y for x,y in zip(a,b))
    second=sum(y and not x for x,y in zip(a,b))
    discord=first+second
    probability=min(1.,2*sum(comb(discord,k) for k in range(min(first,second)+1))/2**discord)
    return dict(episodes=n,both=sum(x and y for x,y in zip(a,b)),first_only=first,second_only=second,
                neither=sum(not x and not y for x,y in zip(a,b)),first_minus_second_pp=100*(first-second)/n,
                two_sided_exact_p=probability)


def summarize(directory=DIRECTORY,sources=STATE_CHECKPOINTS):
    from benchmark import write
    reports={}
    for source in sources:
        reports[source]={}
        for split in SPLITS:
            cohorts=[]
            for which,q,i in cases():
                if which!=split:continue
                _,p=paths(source,split,q,i,directory)
                case=json.loads(p.read_text());_,_,base=coordinates(split,q,i)
                by={(r['model'],r['context']):r for r in case['rows']}
                assert len(by)==9 and all(r['seed']==base+2 for r in by.values())
                cohorts.append(by)
            assert len(cohorts)==24
            cells={}
            for key in cohorts[0]:
                rr=[c[key] for c in cohorts]
                cells['/'.join(key)]=dict(n=len(rr),finished=sum(r['finished'] for r in rr),
                       reached=sum(r['reached'] for r in rr),median_goal_error_mm=float(np.median([r['goal_error_mm'] for r in rr])),
                       mean_final=float(np.mean([r['final'] for r in rr])),mean_peak=float(np.mean([r['peak'] for r in rr])))
            contrasts={}
            pairs=[((m,'correct'),(m,c)) for m in MODELS for c in ('none','wrong','one')]
            pairs.extend((('new',c),('old',c)) for c in CONTEXTS)
            for first,second in pairs:
                key='/'.join(first)+' vs '+'/'.join(second)
                contrasts[key]=paired([r[first]['finished'] for r in cohorts],[r[second]['finished'] for r in cohorts])
            reports[source][split]=dict(cells=cells,paired_finishes=contrasts)
    write(directory/'summary.json',dict(manifest_sha256=digest(directory/'manifest.json'),reports=reports))


@torch.inference_mode()
def main():
    from control import SharedXY
    torch.set_num_threads(1)
    DIRECTORY.mkdir(parents=True,exist_ok=True)
    with (DIRECTORY/'writer.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        protocol=register()
        print('registered confirmation SHA',digest(DIRECTORY/'manifest.json'),flush=True)
        models={s:load_models(protocol['source_files'][s]) for s in STATE_CHECKPOINTS}
        env=SharedXY(True,'state')
        try:
            for split,q,i in cases():
                for s in models:collect(env,s,models[s],protocol,split,q,i)
            print('all 192 fresh support episodes complete',flush=True)
            for split,q,i in cases():
                for s in models:evaluate_case(env,s,models[s],protocol,split,q,i)
        finally:env.close()
        summarize()


if __name__=='__main__':
    sys.path.append(str(Path('.local/mujoco-oc/venv/lib/python3.11/site-packages').resolve()))
    main()

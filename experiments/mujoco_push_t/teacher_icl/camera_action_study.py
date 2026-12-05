"""Registered camera counterpart to the numerical contact/motion-token study."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

from camera_runtime import use_collector_runtime

OBSERVER_VERSIONS=None
if os.environ.get('ICL_CAMERA_OBSERVER_RUNTIME')=='1' or (len(sys.argv)>1 and sys.argv[1] in ('validate','confirm','register')):
    OBSERVER_VERSIONS=use_collector_runtime()

import numpy as np
import torch

sys.path.append(str(Path('.local/mujoco-oc/venv/lib/python3.11/site-packages').resolve()))

from action_token_student import ActionTokenStudent, BASE, CONFIG, CONTEXTS, train
from benchmark import write
from camera_collect import DEPLOYMENTS, assert_hidden_target, record_episode, render_capacity
from camera_eval import load_deployment
from camera_observer import PoseObserverActor
from camera_stroke_data import allowed_observation, forecast_recorded, hidden_initial, physical_features, rollout_with_goal
from confirm_action_tokens import (DIRECTORY as NUMERICAL, SPLITS, cases, coordinates, digest, load_models,
                                  load_support, paths, predict, prepare_support, summarize)
from control import SharedXY
from data import HORIZON, ROOT, episode_seed, goal_for, groups, save_group, stroke_paths
from support_pseudolabels import build

DIRECTORY = ROOT / 'confirmation-camera-actions-v1'
NUMERICAL_MANIFEST_SHA = '5a4d1221b9203a4cd580d857cb40d6722bd985d4866526a40174b6fd6068d1da'
SOURCES = ('camera-ppo', 'camera-bc')


def read(path):
    return json.loads(path.read_text())


def register_file(path, value):
    if path.is_file():
        if read(path) != value:
            raise ValueError(f'Registered protocol changed: {path}')
    else:
        write(path, value)


def plan():
    original = NUMERICAL / 'manifest.json'
    if digest(original) != NUMERICAL_MANIFEST_SHA:
        raise ValueError('Numerical confirmation registration does not match the fixed reference')
    protocol = read(original)
    protocol.pop('source_files')
    protocol.update(study='Matched model-assisted camera confirmation, separate from raw-pixel and numerical students',
                    numerical_protocol_sha256=NUMERICAL_MANIFEST_SHA, source_names=list(SOURCES),
                    student_inputs='RGB and proprioception only, with goal-neutral private model and past commands for pose tracking',
                    comparison='Same source-specific camera supports for the old and new students; same 48 reset/goal cases as numerical',
                    query_renderer='All nine methods and both sources at each reset use the same stock EGL renderer and device',
                    trace_reuse='A second camera teacher may reuse a recorded path only after replaying all 150 exact float64 commands on the same observed sensors',
                    training=CONFIG, confirmation_checkpoint='fixed contact/motion-token model at step 1600; old baseline uses its original development selection',
                    ordering='original raw-pixel and stroke experiments for both sources precede fresh camera confirmation')
    register_file(DIRECTORY / 'plan.json', protocol)
    return protocol


def camera_checkpoint(source):
    return DEPLOYMENTS[source] / 'selected.pt'


def original_finished():
    for source in SOURCES:
        older = ROOT/'stroke-student'/source
        pixels = ROOT/'students'/source/'full'
        for flag in [older/'test-in-summary.json', older/'test-q4-summary.json',
                     pixels/'test-in-4perq-rollouts.done', pixels/'test-q4-12perq-rollouts.done']:
            if not flag.is_file():
                return False
    return True


def register():
    protocol = plan()
    if not original_finished():
        raise RuntimeError('Fresh camera confirmation is queued behind the original full camera studies')
    files = {}
    constructors = {}
    for source in SOURCES:
        old_folder = ROOT / 'stroke-student' / source
        selected = read(old_folder/'selection.json')['checkpoint']
        weights = dict(teacher=camera_checkpoint(source), old=old_folder/selected, new=BASE/source/'frozen.pt')
        if not (BASE/source/'validation.json').is_file():
            raise RuntimeError(f'Waiting for fixed camera validation of {source}')
        files[source] = {k:dict(path=str(p),sha256=digest(p)) for k,p in weights.items()}
        constructors[source] = dict(path=str(DEPLOYMENTS[source]/'selection.json'),
                                   sha256=digest(DEPLOYMENTS[source]/'selection.json'))
        if read(DEPLOYMENTS[source]/'selection.json')['actor_class'] != 'PoseObserverActor':
            raise ValueError('The registered camera learner/teacher require the calibrated pose observer')
    if not OBSERVER_VERSIONS:raise ValueError('Camera confirmation requires the original observer runtime')
    protocol.update(source_files=files, teacher_constructors=constructors, observer_runtime=OBSERVER_VERSIONS,
                    plan_sha256=digest(DIRECTORY/'plan.json'))
    register_file(DIRECTORY/'manifest.json', protocol)
    return protocol


def inputs_ready(source):
    return all(trajectory.is_file() and events.is_file() and (BASE/source/'train-pseudolabels'/trajectory.name).is_file()
               for q,i in groups('train') for trajectory,events in [stroke_paths(source,'train',q,i)])


def training(source):
    folder=BASE/source
    folder.mkdir(parents=True,exist_ok=True)
    if not inputs_ready(source):
        return
    teacher_hash=digest(camera_checkpoint(source))
    for q,i in groups('train'):
        trajectory,_=stroke_paths(source,'train',q,i)
        with np.load(trajectory) as f:
            if str(f['teacher'])!=source or str(f['checkpoint_sha256'])!=teacher_hash:
                raise RuntimeError('Training observations do not belong to the declared frozen teacher')
    if not (folder/'protocol.json').exists():
        train(source,folder,resume=True,max_updates=125)
        if not (folder/'protocol.json').is_file():return
    ck=torch.load(folder/'frozen.pt',map_location='cpu',weights_only=True)
    if ck['config']!=CONFIG or ck['teacher_sha256']!=teacher_hash or ck['step']!=1600:
        raise RuntimeError('Incomplete or mismatched camera checkpoint')


def renderer():
    value=os.environ['ICL_RENDER_BACKEND']
    if value=='stock software EGL' and os.getenv('LIBGL_ALWAYS_SOFTWARE')=='1':
        return value
    if value.startswith('stock hardware EGL, ') and not os.getenv('LIBGL_ALWAYS_SOFTWARE'):
        return value
    raise RuntimeError('A camera query must run under a named guarded renderer')


def reset_query(env,q,goal,seed):
    env.unwrapped.quadrants=(q,)
    env.unwrapped.goal_visible=False
    obs,_=env.reset(seed=seed,options={'goal_xy':goal})
    assert_hidden_target(env)
    if set(obs)!={'rgb','proprio'}:
        raise ValueError('The hidden-goal camera student received an unexpected field')
    return obs


def student_episode(env,model,name,context,support,q,seed,true_goal):
    obs=reset_query(env,q,true_goal,seed)
    initial=torch.from_numpy(hidden_initial(obs)[None])
    inferred,selector=predict(name,model,support,initial,context)
    metrics=rollout_with_goal(env,obs,selector,inferred)
    return dict(model=name,context=context,seed=seed,actor_goal_xy=inferred.tolist(),
                goal_error_mm=float(np.linalg.norm(inferred-true_goal)*1000),renderer=renderer(),**metrics)


def validation(source,block):
    folder=BASE/source
    if (folder/'validation.json').is_file(): return
    ck_path=folder/'frozen.pt'
    ck=torch.load(ck_path,map_location='cpu',weights_only=True)
    teacher_hash=digest(camera_checkpoint(source))
    if ck['teacher_sha256']!=teacher_hash or ck['config']!=CONFIG: raise ValueError('Unmatched fixed camera model')
    model=ActionTokenStudent().eval()
    model.load_state_dict(ck['model'])
    validation_plan=dict(source=source,checkpoint_sha256=digest(ck_path),teacher_sha256=teacher_hash,
        observer_runtime=OBSERVER_VERSIONS,
        split='validation',goals_per_quadrant=2,query_slot=3,conditions=list(CONTEXTS),
        wrong='next of the two development goals in the same quadrant',fixed_checkpoint_step=ck['step'],
        inputs='neutral-observer pose and proprioception from RGB and prior commands')
    register_file(folder/'validation-plan.json',validation_plan)
    results=folder/'validation-cases'
    results.mkdir(exist_ok=True)
    env=None
    try:
        for i in range(2):
            for q in (1,2,3):
                dest=results/f'q{q}-{i:03d}.json'
                if dest.is_file(): continue
                budget_path=dest.with_suffix('.partial.json')
                partial=read(budget_path) if budget_path.is_file() else dict(renderer=renderer(),rows=[])
                if partial['renderer']!=renderer():continue
                ctx={}
                for j in (i,1-i):
                    data,_=stroke_paths(source,'validation',q,j)
                    if not data.exists():break
                    with np.load(data) as d:
                        if str(d['checkpoint_sha256'])!=teacher_hash:raise ValueError('Unexpected camera support source')
                        ctx[j]=prepare_support(d['state'][:2],d['action'][:2])
                if len(ctx)!=2:continue
                if env is None:env=SharedXY(True,'camera')
                done={r['context'] for r in partial['rows']}
                seed=episode_seed('validation',q,i,3)
                for cond in CONTEXTS:
                    if cond in done:continue
                    with render_capacity():
                        row=student_episode(env,model,'new',cond,ctx[1-i if cond=='wrong' else i],
                                            q,seed,goal_for('validation',q,i))
                    partial['rows'].append(row)
                    write(budget_path,partial)
                    block-=1
                    if len(partial['rows'])==4:write(dest,partial)
                    if block==0:return
    finally:
        if env is not None: env.close()
    items=list(results.glob('q*-???.json'))
    if len(items)!=6:return
    rows=[row for path in sorted(items) for row in read(path)['rows']]
    summary={}
    for cond in CONTEXTS:
        values=[r for r in rows if r['context']==cond]
        assert len(values)==6
        summary[cond]=dict(n=6,finished=sum(r['finished'] for r in values),reached=sum(r['reached'] for r in values),
                           median_error_mm=float(np.median([r['goal_error_mm'] for r in values])),
                           mean_final=float(np.mean([r['final'] for r in values])))
    write(folder/'validation.json',dict(source=source,conditions=summary,rows=rows,protocol=validation_plan))


def trace_files(source,split,q,i,slot):
    folder=DIRECTORY/'teacher-trajectories'/split/f'q{q}-{i:03d}'/f'slot-{slot}'
    return folder/f'{source}.npz',folder/f'{source}.json'


def certified_trace(path,model,constructor,goal,seed):
    """Replay the candidate on every observed frame. One differing command forces its own rollout."""
    with np.load(path) as f:
        images,robot,commands=f['rgb'],f['proprio'],f['audit_action_f64']
        if commands.shape!=(HORIZON,3) or str(f['exact_action_sha256'])!=hashlib.sha256(commands.tobytes()).hexdigest():
            raise ValueError('Underlying teacher trajectory failed its recorded command digest')
        if int(f['seed'])!=seed or not np.array_equal(f['true_goal_xy'],goal):
            raise ValueError('Underlying teacher trajectory belongs to another reset or goal')
        actor=constructor(model,seed+1)
        try:
            for tick in range(HORIZON):
                obs=allowed_observation(dict(rgb=images[tick],proprio=robot[tick]),goal)
                command,_,_=actor.step(obs)
                if np.asarray(command,dtype='<f8').tobytes()!=commands[tick].tobytes():
                    return False,tick
            return True,HORIZON
        finally:
            actor.close()


def neutral_trace(raw):
    observer=PoseObserverActor(None)
    try:
        states=[]
        for rgb,robot,action in zip(raw['rgb'],raw['proprio'],raw['action']):
            states.append(physical_features(observer,dict(rgb=rgb,proprio=robot)))
            forecast_recorded(observer,action)
        return np.stack(states)
    finally:
        observer.close()


def pinned(path):
    if path.is_file():
        return read(path)['renderer']==renderer()
    write(path,dict(renderer=renderer()))
    return True


def teacher_episode(env,source,deployment,split,q,i,slot,goal,seed,source_files):
    blob,receipt=trace_files(source,split,q,i,slot)
    if receipt.is_file():
        cached=read(receipt)
        if cached['source_sha256']!=source_files[source]['teacher']['sha256'] or cached['seed']!=seed:
            raise ValueError('Frozen camera teacher or reset changed')
        return cached
    if not pinned(receipt.parent/'renderer.json'):return None
    inherited=None
    mismatch=None
    if source=='camera-bc':
        _,other=trace_files('camera-ppo',split,q,i,slot)
        if not other.is_file():raise ValueError('Camera PPO must be recorded before BC certification')
        first=read(other)
        if first['renderer']!=renderer() or first['source_sha256']!=source_files['camera-ppo']['teacher']['sha256']:
            raise ValueError('Cannot certify across renderers or mismatched PPO sources')
        ref=Path(first['trace'])
        equal,verified=certified_trace(ref,*deployment,goal,seed)
        if equal:inherited=first
        else:mismatch=verified
    if inherited is None:
        env.unwrapped.goal_visible=True
        raw=record_episode(env,deployment,goal,q,seed)
        env.unwrapped.goal_visible=False
        # Query ceilings require only sensor/action traces and true simulator metrics.
        if slot<2:raw['blind_state']=neutral_trace(raw)
        save_group(blob,**raw,true_goal_xy=goal)
        item=dict(trace=str(blob),provenance='independent camera rollout',first_mismatch_tick=mismatch,
                  exact_action_sha256=raw['exact_action_sha256'],final=raw['final'],peak=raw['peak'],
                  reached=raw['reached'],finished=raw['finished'])
    else:
        item={k:inherited[k] for k in ('trace','exact_action_sha256','final','peak','reached','finished')}
        item.update(provenance='every exact camera PPO command certified by frozen camera BC',verified_commands=HORIZON)
    item.update(seed=seed,source_sha256=source_files[source]['teacher']['sha256'],renderer=renderer())
    write(receipt,item)
    return item


def pack_support(source,split,q,i,teacher_hash):
    target,_=paths(source,split,q,i,DIRECTORY)
    if target.is_file():return
    _,goal,base=coordinates(split,q,i)
    sensors=[];commands=[];finishes=[]
    for slot in range(2):
        _,receipt=trace_files(source,split,q,i,slot)
        if not receipt.is_file():return
        item=read(receipt)
        if item['source_sha256']!=teacher_hash or item['seed']!=base+slot:raise ValueError('Wrong camera support')
        with np.load(item['trace']) as raw:
            assert np.array_equal(raw['true_goal_xy'],goal) and raw['blind_state'].shape==(HORIZON,9)
            sensors.append(raw['blind_state']);commands.append(raw['action']);finishes.append(item['finished'])
    save_group(target,state=np.stack(sensors),action=np.stack(commands),source_sha256=teacher_hash,
               finished=finishes,seeds=[base,base+1],goal_xy=goal,quadrant=q,index=i,
               observation='goal-neutral RGB/proprio plus history of issued motor commands')


def students_case(env,source,models,split,q,i,teacher_hash,block):
    _,dest=paths(source,split,q,i,DIRECTORY)
    if dest.is_file():return block
    partial=dest.with_suffix('.partial.json')
    _,goal,base=coordinates(split,q,i)
    if partial.is_file():trial=read(partial)
    else:trial=dict(source=source,split=split,index=i,quadrant=q,true_goal_xy=goal.tolist(),rows=[])
    if any(r['renderer']!=renderer() for r in trial['rows']):raise ValueError('Renderer drift inside a paired camera query')
    done={(r['model'],r['context']) for r in trial['rows']}
    same=load_support(source,split,q,i,teacher_hash,DIRECTORY)
    other=load_support(source,split,q,(i+1)%SPLITS[split][2],teacher_hash,DIRECTORY)
    for name in ('old','new'):
        for cond in CONTEXTS:
            if (name,cond) in done:continue
            row=student_episode(env,models[name],name,cond,other if cond=='wrong' else same,q,base+2,goal)
            trial['rows'].append(row)
            write(partial,trial)
            block-=1
            if block==0:return 0
    _,teacher_file=trace_files(source,split,q,i,2)
    teacher=read(teacher_file)
    if teacher['renderer']!=renderer():raise ValueError('Teacher ceiling and students use different query renderers')
    metrics={k:teacher[k] for k in ('seed','reached','finished','peak','final','renderer','provenance')}
    trial['rows'].append(dict(model='teacher',context='true-goal',actor_goal_xy=goal.tolist(),goal_error_mm=0.,**metrics))
    write(dest,trial)
    return block


def confirm(block):
    protocol=register()
    if (DIRECTORY/'summary.json').is_file():return
    models={s:load_models(protocol['source_files'][s]) for s in SOURCES}
    instructors={s:load_deployment(DEPLOYMENTS[s]) for s in SOURCES}
    env=None
    try:
        for split,q,i in cases():
            _,goal,base=coordinates(split,q,i)
            for slot in range(2):
                _,first=trace_files(SOURCES[0],split,q,i,slot)
                # Sources share the same stock renderer for a matched camera trace.
                if not pinned(first.parent/'renderer.json'):continue
                for source in SOURCES:
                    _,receipt=trace_files(source,split,q,i,slot)
                    if not receipt.is_file():
                        if env is None:env=SharedXY(True,'camera')
                        with render_capacity():
                            teacher_episode(env,source,instructors[source],split,q,i,slot,goal,base+slot,protocol['source_files'])
                        block-=1
                    pack_support(source,split,q,i,protocol['source_files'][source]['teacher']['sha256'])
                    if block==0:return
        if not all(paths(s,sp,q,i,DIRECTORY)[0].is_file() for sp,q,i in cases() for s in SOURCES):return
        for split,q,i in cases():
            _,goal,base=coordinates(split,q,i)
            _,first=trace_files(SOURCES[0],split,q,i,2)
            if not pinned(first.parent/'renderer.json'):continue
            for source in SOURCES:
                _,target=paths(source,split,q,i,DIRECTORY)
                if target.is_file():continue
                if env is None:env=SharedXY(True,'camera')
                with render_capacity():
                    _,receipt=trace_files(source,split,q,i,2)
                    if not receipt.is_file():
                        teacher_episode(env,source,instructors[source],split,q,i,2,goal,base+2,protocol['source_files'])
                        block-=1
                        if block==0:return
                    block=students_case(env,source,models[source],split,q,i,
                                        protocol['source_files'][source]['teacher']['sha256'],block)
                    if block==0:return
        if all(paths(s,sp,q,i,DIRECTORY)[1].is_file() for sp,q,i in cases() for s in SOURCES):
            summarize(DIRECTORY,SOURCES)
    finally:
        if env is not None:env.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('plan','prepare','train','validate','register','confirm'))
    parser.add_argument('--source',choices=SOURCES)
    parser.add_argument('--block',type=int,default=2)
    args=parser.parse_args()
    if args.block<1:parser.error('A render block must have positive length')
    if args.stage in ('prepare','train','validate') and not args.source:parser.error('Specify a camera source')
    torch.set_num_threads(1)
    if args.stage in ('prepare','train') or (args.stage in ('validate','confirm') and os.getenv('LIBGL_ALWAYS_SOFTWARE')=='1'):
        from camera_resource import cpu_headroom
        if not cpu_headroom():raise SystemExit(0)
    if args.stage=='plan':plan()
    elif args.stage=='prepare':build(args.source,available_only=True)
    elif args.stage=='train':training(args.source)
    elif args.stage=='register':register()
    elif args.stage=='validate':
        with torch.inference_mode():validation(args.source,args.block)
    else:
        with torch.inference_mode():confirm(args.block)

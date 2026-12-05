"""Offline BC from executed script choices, with matched PPO observation and control."""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
import torch
from torch.distributions import Categorical

from benchmark import OUT, write
from camera_eval import load_deployment, rollout
from camera_observer import PoseObserverActor
from camera_scratch import training_env
from control import CENTER_XY, HALF_RANGE, LIFT_Z, PUSH_Z, Script, SharedXY
from paired_eval import summarize
from strokes import Selector, StrokeActor
from train_strokes import run_episode, save


REPAIR = OUT / 'repair26'
ROOT = REPAIR / 'matched-bc'
TRAIN_BASE, DEV_BASE, TEST_BASE = 317_000_000, 318_000_000, 319_000_000
TRAIN_EPISODES, DEV_EPISODES, TEST_EPISODES = 64, 16, 40
RIDGES = (0.0001, 0.01, 0.1)
COHORTS = ('state-ppo', 'state-bc', 'camera-ppo', 'camera-bc')
CAMERA_REFERENCE = 'camera-minimum-cost'
GUARDED = ROOT/'camera-crop-guard'
FIRST = int(os.environ.get('ICL_BC_CAMERA_START',0))
STOP = int(os.environ.get('ICL_BC_CAMERA_STOP',TEST_EPISODES))
if not 0<=FIRST<STOP<=TEST_EPISODES:
    raise ValueError('Invalid paired camera slice')
CAMERA_REPORTS = ROOT if FIRST==0 else ROOT/'slices'/f'{FIRST}-{STOP}'
CAMERA_GUARDED = CAMERA_REPORTS/'camera-crop-guard'


@contextmanager
def render_slot():
    """Share a single CPU render episode across jobs whenever the Clifford host is busy."""
    if os.environ.get('ICL_EVAL_RENDERER','software')!='software' or os.getloadavg()[0] <= .75*len(os.sched_getaffinity(0)):
        yield
        return
    with open('/tmp/icl-mujoco-primary-render.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock,fcntl.LOCK_UN)
    time.sleep(.1)


def seed_for(base, i):
    quadrant = 1 + i % 4
    return base + 10_000 * quadrant + i // 4, quadrant


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def register():
    source = {str(p): digest(p) for p in (REPAIR/'state-metric/selected.pt',
              REPAIR/'camera-final/selected.pt', REPAIR/'camera-final/selection.json')}
    contract = dict(train_base=TRAIN_BASE, dev_base=DEV_BASE, test_base=TEST_BASE,
                    train_episodes=TRAIN_EPISODES, dev_episodes=DEV_EPISODES,
                    test_episodes=TEST_EPISODES, seed_formula='base+quadrant*10000+index_in_quadrant',
                    source='Unmodified SharedXY state Script, all attempted episodes including failures',
                    labels='Executed face only at simultaneous script, state and observed-camera choice ticks',
                    filtering='Identical training and development ticks, faces and trajectories for state and camera BC',
                    selection='Smallest mean held-out categorical log loss, then larger ridge on an exact tie',
                    ridge_candidates=RIDGES, policies=COHORTS, test_selection=False,
                    success='90% area overlap at 15 seconds, 150 shared XY/lift commands, 10 starts per quadrant',
                    camera_training='Fast training renderer as used for camera PPO; use stock renderer for testing',
                    ppo=source)
    contract = json.loads(json.dumps(contract))
    path = ROOT/'design.json'
    if path.exists() and json.loads(path.read_text()) != contract:
        raise ValueError('Existing experiment contract differs')
    if not path.exists():
        write(path, contract)
    reference=ROOT/'camera-reference-design.json'
    if not reference.exists():
        write(reference,dict(base=TEST_BASE,episodes=TEST_EPISODES,method='always select minimum supplied rank',
              controller='frozen PoseObserverActor', selection=False,
              replay='If all selected faces on an already executed trace match, determinism guarantees identical commands. Other seeds receive independent rollouts.'))
    guard_contract=dict(original_frontend_sha256='ac01aa43d17ec851592606291888dd7162f7ea5cdb08fb3a1074392f66c96e2a',
        corrected_frontend_sha256=digest(Path(__file__).resolve().parent.parent/'camera_recovery.py'),
        observed_initial_failure_seed=319010000,test_base=TEST_BASE,episodes=TEST_EPISODES,
        test_seeds_dropped=0,weight_changes=False,selection=False,
        original='First negative crop ends original rollout as a failure. With zero guard hits, every action is identical.',
        corrected='A fully off-image optimizer result has negative-infinite image evidence. Revert to best coarse pixel if all fits are invalid.')
    guard_path=GUARDED/'design.json'
    if guard_path.exists() and json.loads(guard_path.read_text()) != guard_contract:
        raise ValueError('Camera tracker version changed inside the guarded comparison')
    if not guard_path.exists():
        write(guard_path,guard_contract)


class ScriptWithFaceLog(Script):
    """Observe the existing script's executed decisions without changing its choices."""
    def _choose_plan(self, xy, yaw, frame, tip):
        super()._choose_plan(xy, yaw, frame, tip)
        self.chosen_face = int(self.model.face[self.contact])


class TeacherForcedChoice:
    """Replay a demonstrated face using the ordinary StrokeActor selection entry point."""
    use_metric = True
    face = 0

    def __call__(self, x):
        logits = torch.zeros(x.shape[0])
        logits[self.face] = 1.
        return Categorical(logits=logits), torch.tensor(0.)


class DemoCamera(PoseObserverActor):
    """Drive the unmodified private observer with the recorded command during replay."""
    def __init__(self, selector):
        super().__init__(selector)
        self.inverse_kinematics = self.shadow.joint_position_action
        self.shadow.joint_position_action = self.replay_inverse_kinematics

    def replay_inverse_kinematics(self, proposed_target, *args):
        # Only the forecast uses this adapter. The real robot executes the script.
        return self.inverse_kinematics(self.recorded_target, *args)

    def replay(self, obs, issued):
        self.recorded_target = np.r_[CENTER_XY + HALF_RANGE * np.clip(issued[:2], -1., 1.),
                                     LIFT_Z if issued[2] > 0 else PUSH_Z]
        self.step(obs)


def episode(env, seed, q):
    env.unwrapped.quadrants = (q,)
    obs, _ = env.reset(seed=seed)
    sim = env.unwrapped
    script = ScriptWithFaceLog(sim, seed + 1, True)
    forced = TeacherForcedChoice()
    state = StrokeActor(forced, *sim.block_pose, sim.tip, sim.goal_xy, seed=seed+1)
    camera = DemoCamera(forced)
    state_x, camera_x, faces, matched_ticks = [], [], [], []
    expert_ticks, expert_faces, camera_ticks, issued_commands = [], [], [], []
    reached = False
    try:
        for tick in range(150):
            before = script.plans
            action = script.command(sim.get_reset_info())
            issued_commands.append(action.copy())
            expert_decides = script.plans != before
            if expert_decides:
                forced.face = script.chosen_face
                expert_ticks.append(tick)
                expert_faces.append(forced.face)
            state_count = len(state.events)
            camera_count = len(camera.actor.events) if camera.actor is not None else 0
            state_cmd = state.act(*sim.block_pose, sim.tip, sim.goal_xy)
            if expert_decides != (len(state.events) > state_count) or not np.allclose(state_cmd, action, atol=2e-6, rtol=0):
                raise RuntimeError(f'State replay diverged from actual script at seed {seed}, tick {tick}')
            camera.replay(obs, action)
            camera_decides = camera.actor is not None and len(camera.actor.events) > camera_count
            if camera_decides:
                camera_ticks.append(tick)
            if expert_decides and camera_decides:
                state_x.append(state.events[-1][1])
                camera_x.append(camera.actor.events[-1][1])
                faces.append(script.chosen_face)
                matched_ticks.append(tick)
            obs, _, term, trunc, info = env.step(action)
            if (term or trunc) != (tick == 149):
                raise RuntimeError('Demonstration horizon changed')
            reached |= info['peak'] >= .90
    finally:
        camera.close()
    return dict(seed=seed, quadrant=q, state=np.asarray(state_x,np.float32).reshape(-1,8,8),
                camera=np.asarray(camera_x,np.float32).reshape(-1,8,8), face=np.asarray(faces,np.int64),
                expert_tick=np.asarray(expert_ticks,np.int16), expert_face=np.asarray(expert_faces,np.int8),
                camera_tick=np.asarray(camera_ticks,np.int16), tick=np.asarray(matched_ticks,np.int16),
                action=np.asarray(issued_commands,np.float32), finished=bool(info['success']), reached=bool(reached))


def collect():
    for split,base,n in [('train',TRAIN_BASE,TRAIN_EPISODES),('dev',DEV_BASE,DEV_EPISODES)]:
        folder = ROOT/'data'/split
        folder.mkdir(parents=True, exist_ok=True)
        env = training_env()
        try:
            for i in range(n):
                seed,q=seed_for(base,i)
                path=folder/f'{seed}.npz'
                if path.exists():
                    continue
                with render_slot():
                    row=episode(env,seed,q)
                temp=path.with_suffix('.tmp')
                with temp.open('wb') as f:
                    np.savez_compressed(f, **row)
                os.replace(temp,path)
                print(split, i+1, seed, len(row['face']), '/', len(row['expert_face']), flush=True)
        finally:
            env.close()


def dataset(split, base, count):
    items=[]
    for i in range(count):
        seed,q=seed_for(base,i)
        with np.load(ROOT/'data'/split/f'{seed}.npz') as item:
            row={k:item[k] for k in item.files}
        assert row['seed']==seed and row['quadrant']==q
        assert len(row['face'])==len(row['tick'])==len(row['state'])==len(row['camera'])
        items.append(row)
    return items


def counts(items):
    table={}
    for q in range(1,5):
        rows=[r for r in items if r['quadrant']==q]
        expert=sum(len(r['expert_tick']) for r in rows)
        matched=sum(len(r['tick']) for r in rows)
        at_minimum={modality:sum(int((r[modality][:,:,-1].argmin(1)==r['face']).sum()) for r in rows)
                    for modality in ('state','camera')}
        table[q]=dict(episodes=len(rows), finishes=sum(bool(r['finished']) for r in rows),
                      expert_events=expert, matched_events=matched, omitted_expert_events=expert-matched,
                      camera_events=sum(len(r['camera_tick']) for r in rows),
                      demonstrated_minimum_rank=at_minimum,
                      matched_faces=np.bincount(np.concatenate([r['face'] for r in rows]),minlength=8).tolist())
    return table


def logloss(w,x,y):
    scores=x@w
    return float(np.mean(logsumexp(scores,axis=1)-scores[np.arange(len(y)),y]))


def fit():
    train=dataset('train',TRAIN_BASE,TRAIN_EPISODES)
    dev=dataset('dev',DEV_BASE,DEV_EPISODES)
    write(ROOT/'data-summary.json', dict(train=counts(train),development=counts(dev)))
    y=np.concatenate([r['face'] for r in train])
    yv=np.concatenate([r['face'] for r in dev])
    for name in ('state','camera'):
        folder=ROOT/name
        path=folder/'selected.pt'
        manifest=folder/'selection.json'
        if manifest.is_file():
            if json.loads(manifest.read_text())['sha256'] != digest(path):
                raise ValueError(f'Frozen {name} weights changed')
            continue
        x=np.concatenate([r[name] for r in train]).astype(np.float64)
        xv=np.concatenate([r[name] for r in dev]).astype(np.float64)
        candidates=[]
        for ridge in RIDGES:
            def objective(w):
                prob=softmax(x@w,axis=1)
                prob[np.arange(len(y)),y]-=1.
                grad=np.einsum('nc,nck->k',prob,x)/len(y)+ridge*w
                return logloss(w,x,y)+.5*ridge*(w@w),grad
            solved=minimize(objective,np.zeros(8),jac=True,method='L-BFGS-B',
                            options={'maxiter':500,'gtol':1e-8,'ftol':1e-12})
            if not solved.success:
                raise RuntimeError(solved.message)
            w=solved.x
            candidates.append(dict(ridge=ridge,dev_log_loss=logloss(w,xv,yv),
                       dev_accuracy=float(np.mean((xv@w).argmax(1)==yv)),
                       train_accuracy=float(np.mean((x@w).argmax(1)==y)),weights=w.tolist()))
        best=min(candidates,key=lambda c:(c['dev_log_loss'],-c['ridge']))
        torch.manual_seed(37)
        model=Selector(use_metric=True)
        with torch.no_grad():
            model.actor.weight.copy_(torch.tensor(best['weights'],dtype=torch.float32))
        folder.mkdir(exist_ok=True)
        save(path,model.state_dict())
        write(manifest,dict(solver='multinomial BC with L2 penalty',
              chosen=best,candidates=candidates,train_decisions=len(y),dev_decisions=len(yv),
              actor_class=('PoseObserverActor' if name=='camera' else 'StrokeActor'),sha256=digest(path)))


def state_policy(path):
    model=Selector(use_metric=True)
    model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    return model.eval()


def inferred_camera_row(name, seed, model):
    """Exact replay shortcut only if the greedy action agrees on every encountered decision."""
    for other in ('camera-ppo','camera-bc',CAMERA_REFERENCE):
        if other==name:
            continue
        trace_path=CAMERA_REPORTS/'test'/'camera-traces'/f'{other}-{seed}.npz'
        report=CAMERA_GUARDED/f'{other}.json'
        if not trace_path.exists() or not report.exists():
            continue
        with np.load(trace_path) as trace:
            x=torch.tensor(trace['features'])
            actions=trace['faces']
        if len(actions) and not np.array_equal(model.actor(x).detach().squeeze(-1).argmax(-1).numpy(),actions):
            continue
        other_rows=json.loads(report.read_text())['rows']
        matching=next((r for r in other_rows if r['seed']==seed),None)
        if matching is not None:
            return dict(matching, identical_trajectory_to=other)
    return None


class TimedCameraEnv(SharedXY):
    def reset(self, **kwargs):
        self.commands = 0
        self.first_reach_command = None
        return super().reset(**kwargs)

    def step(self, action):
        transition = super().step(action)
        self.commands += 1
        if self.first_reach_command is None and transition[-1]['peak'] >= .90:
            self.first_reach_command = self.commands
        return transition


def original_camera_row(row):
    frame=row['first_invalid_evidence_frame']
    if frame is None:
        return dict(row,original_frontend='identical decision path, guard never entered')
    first_reach=row['first_reach_command']
    return dict(seed=row['seed'],quadrant=row['quadrant'],finished=False,
                reached=first_reach is not None and first_reach<frame,completed_commands=frame-1,
                original_frontend='negative-dimension crop exception before next action',
                first_invalid_evidence_frame=frame)


def write_scores(path, rows):
    write(path,dict(episodes=len(rows),reached=sum(r['reached'] for r in rows),
                    finished=sum(r['finished'] for r in rows),rows=rows))


def score_policy(name, stop=TEST_EPISODES):
    for modality in ('state','camera'):
        folder=ROOT/modality
        if json.loads((folder/'selection.json').read_text())['sha256'] != digest(folder/'selected.pt'):
            raise ValueError(f'{modality} BC selection changed before scoring')
    camera=name.startswith('camera')
    ppo=name.endswith('ppo')
    if name==CAMERA_REFERENCE:
        model=Selector(use_metric=True)
        with torch.no_grad():
            model.actor.weight.zero_()
            model.actor.weight[0,-1]=-1.
        controller=PoseObserverActor
    elif camera:
        model,controller=load_deployment(REPAIR/'camera-final' if ppo else ROOT/'camera')
    else:
        path=REPAIR/'state-metric/selected.pt' if ppo else ROOT/'state/selected.pt'
        model=state_policy(path)
    model.eval()
    env=TimedCameraEnv(True,'camera') if camera else SharedXY(True,'state')
    path=(CAMERA_REPORTS if camera else ROOT)/'test'/f'{name}.json'
    snapshot=CAMERA_GUARDED/f'{name}.json' if camera else path
    rows=json.loads(snapshot.read_text())['rows'] if snapshot.exists() else []
    if camera and rows:
        write_scores(path,[original_camera_row(r) for r in rows])
    first=FIRST if camera else 0
    if [r['seed'] for r in rows] != [seed_for(TEST_BASE,i)[0] for i in range(first,first+len(rows))]:
        raise ValueError('Unexpected saved test seeds')
    try:
        for i in range(first+len(rows),stop):
            seed,q=seed_for(TEST_BASE,i)
            if camera:
                env.unwrapped.quadrants=(q,)
                row=inferred_camera_row(name,seed,model)
                if row is None:
                    with render_slot():
                        row,actor,_=rollout(env,seed,model,actor_class=controller)
                    try:
                        row.update(first_reach_command=env.first_reach_command,
                                   first_invalid_evidence_frame=actor.camera.first_invalid_evidence_frame,
                                   invalid_evidence_crops=actor.camera.invalid_evidence_crops)
                        events=actor.actor.events if actor.actor is not None else []
                        folder=CAMERA_REPORTS/'test'/'camera-traces'
                        folder.mkdir(parents=True, exist_ok=True)
                        np.savez_compressed(folder/f'{name}-{seed}.npz',
                            features=np.asarray([e[1] for e in events],np.float32).reshape(-1,8,8),
                            faces=np.asarray([e[2] for e in events],np.int64))
                    finally:
                        actor.close()
                row['quadrant']=q
                row['renderer']=os.environ.get('ICL_EVAL_RENDERER','software')
            else:
                row,_=run_episode(env,model,seed,q,'greedy')
            rows.append(row)
            write_scores(snapshot,rows)
            if camera:
                write_scores(path,[original_camera_row(r) for r in rows])
            print(name,i+1,row['finished'],flush=True)
    finally:
        env.close()


def next_camera_group():
    reports=[]
    for name in ('camera-ppo','camera-bc',CAMERA_REFERENCE):
        path=CAMERA_GUARDED/f'{name}.json'
        reports.append(json.loads(path.read_text())['rows'] if path.exists() else [])
    index=min(map(len,reports))
    if FIRST+index>=STOP:
        return FIRST+index,'done'
    renderers={rows[index].get('renderer','software') for rows in reports if len(rows)>index}
    if len(renderers)>1:
        raise RuntimeError('Camera policies used different renderers on a paired start')
    return FIRST+index,next(iter(renderers),'auto')


def merge_camera_slices():
    for name in ('camera-ppo','camera-bc',CAMERA_REFERENCE):
        for subdir in ('test','camera-crop-guard'):
            head=ROOT/subdir/f'{name}.json'
            tail=ROOT/'slices'/'20-40'/subdir/f'{name}.json'
            left=json.loads(head.read_text())['rows']
            right=json.loads(tail.read_text())['rows']
            if len(left)==TEST_EPISODES:
                if left[20:]!=right:
                    raise RuntimeError('Previously merged tail differs')
                continue
            joined=left+right
            if [r['seed'] for r in joined] != [seed_for(TEST_BASE,i)[0] for i in range(TEST_EPISODES)]:
                raise RuntimeError('Camera slices incomplete or overlap')
            # The first three PPO episodes were executed by the original
            # single software worker, before the renderer field was added.
            for r in joined:
                if subdir=='camera-crop-guard' and 'renderer' not in r:
                    if name!='camera-ppo' or r['seed'] not in {seed_for(TEST_BASE,i)[0] for i in range(3)}:
                        raise ValueError('Unrecorded renderer on an unexpected seed')
                    r['renderer']='software'
            write_scores(head,joined)


def summarize_test():
    names=COHORTS+(CAMERA_REFERENCE,)
    paths={k:ROOT/'test'/f'{k}.json' for k in names}
    corrected={k:GUARDED/f'{k}.json' if k.startswith('camera') else p for k,p in paths.items()}
    renderers={}
    for name in ('camera-ppo','camera-bc',CAMERA_REFERENCE):
        old=json.loads(paths[name].read_text())['rows']
        new=json.loads(corrected[name].read_text())['rows']
        for a,b in zip(old,new,strict=True):
            expected=original_camera_row(b)
            if any(a[key]!=expected[key] for key in ('seed','quadrant','reached','finished')):
                raise ValueError('Mismatch between original and corrected trial accounting')
            if renderers.setdefault(b['seed'],b['renderer'])!=b['renderer']:
                raise ValueError('Paired camera starts used different renderers')
    summarize(paths,ROOT/'paired.json',TEST_BASE,TEST_EPISODES//4)
    summarize(corrected,GUARDED/'paired.json',TEST_BASE,TEST_EPISODES//4)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['register','collect','fit','score','summary','renderer','camera-group','merge'])
    parser.add_argument('--policy',choices=COHORTS+(CAMERA_REFERENCE,))
    args=parser.parse_args()
    torch.set_num_threads(1)
    register()
    if args.stage=='collect':
        collect()
    elif args.stage=='fit':
        fit()
    elif args.stage=='score':
        if args.policy is None:
            parser.error('score requires --policy')
        score_policy(args.policy)
    elif args.stage=='summary':
        summarize_test()
    elif args.stage=='merge':
        merge_camera_slices()
    elif args.stage=='renderer':
        print(next_camera_group()[1])
    elif args.stage=='camera-group':
        index,backend=next_camera_group()
        if backend=='done':
            raise SystemExit(0)
        actual=os.environ.get('ICL_EVAL_RENDERER','software')
        if backend not in ('auto',actual):
            raise RuntimeError('A partially scored seed requires its original renderer')
        for policy in ('camera-ppo','camera-bc',CAMERA_REFERENCE):
            score_policy(policy,stop=index+1)

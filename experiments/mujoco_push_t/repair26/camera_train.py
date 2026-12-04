"""Fine-tune a distinct contact selector on PPO rollouts from camera-estimated poses."""
import argparse
import hashlib
import fcntl
import json
from pathlib import Path

import numpy as np
import torch

from camera_capacity import defer_if_busy
from benchmark import OUT, write
from camera_eval import CameraActor, rollout
from camera_active import ActiveCameraActor
from camera_pose import CameraPose
from control import SharedXY
from env import CENTER
from strokes import Selector
from train_strokes import run_episode, save, update

ROOT = OUT/'repair26'/'camera'


def collect(env, model, seed, quadrant):
    tracker = CameraPose()
    def pose(obs):
        xy, yaw = tracker.estimate(obs['rgb'])
        return xy, yaw, obs['proprio'][-4:-1], CENTER + obs['goal'].astype(float)/5.
    return run_episode(env, model, seed, quadrant, 'sample', observation=pose)


def evaluate(env, model, path, base, episodes, actor_class=CameraActor):
    rows = json.loads(path.read_text())['rows'] if path.exists() else []
    expected = [base+(i%4+1)*10000+i//4 for i in range(len(rows))]
    if [row['seed'] for row in rows] != expected:
        raise ValueError(f'Unexpected seeds in {path}')
    for j in range(len(rows), min(episodes, len(rows)+1)):
        q = j % 4 + 1
        env.unwrapped.quadrants = (q,)
        row, camera, _ = rollout(env, base+q*10000+j//4, model, actor_class=actor_class)
        row['reobservation_moves'] = getattr(camera, 'moves', 0)
        if hasattr(camera,'close'):
            camera.close()
        row['quadrant'] = q
        rows.append(row)
        write(path, dict(episodes=len(rows), reached=sum(r['reached'] for r in rows),
                         finished=sum(r['finished'] for r in rows), rows=rows))
        print(path.stem, len(rows), row['finished'], flush=True)


def number_scored(path):
    return json.loads(path.read_text())['episodes'] if path.exists() else 0


def select_active(env, model, folder):
    """Freeze on interleaved dev comparisons before evaluating on stock-renderer test starts."""
    folder.mkdir(parents=True,exist_ok=True)
    selection=folder/'selection.json'
    if selection.exists():
        return True
    env.unwrapped.model.vis.quality.shadowsize=128
    paired = [(folder/'passive-dev.json', CameraActor), (folder/'active-dev.json', ActiveCameraActor)]
    path, cls = min(paired,key=lambda variant:number_scored(variant[0]))
    evaluate(env,model,path,1601000,4,actor_class=cls)
    if all(number_scored(path)==4 for path,_ in paired):
        def score(path):
            d=json.loads(path.read_text())
            return (d['finished'],d['reached'],sum(row['end_overlap'] for row in d['rows']))
        chosen=score(paired[1][0]) > score(paired[0][0])
        write(selection,dict(active=chosen,passive_dev=score(paired[0][0]),active_dev=score(paired[1][0]),
                             model_sha256=hashlib.sha256((ROOT/'camera-ppo.pt').read_bytes()).hexdigest(),
                             active_source_sha256=hashlib.sha256(Path(__file__).with_name('camera_active.py').read_bytes()).hexdigest()))
    return False


def train(start, batches, episodes):
    if defer_if_busy():
        return
    torch.set_num_threads(1)
    torch.manual_seed(3145)
    model=Selector()
    initial=ROOT/'initial.pt'
    if not initial.exists():
        save(initial,torch.load(start,map_location='cpu',weights_only=True))
    if not (ROOT/'config.json').exists():
        write(ROOT/'config.json',dict(state_initialization=str(start),batch_size=4,batches=batches,
                                     test_episodes=episodes,training_shadowmap=128,
                                     validation_and_test_renderer='original'))
    config=json.loads((ROOT/'config.json').read_text())
    if (str(start),batches,episodes) != (config['state_initialization'],config['batches'],config['test_episodes']):
        raise RuntimeError('Resume with the same frozen training and test settings')
    model.load_state_dict(torch.load(initial,map_location='cpu',weights_only=True))
    opt=torch.optim.Adam([{'params':model.actor.parameters(),'lr':.012},
                          {'params':model.value.parameters(),'lr':.008}])
    env=SharedXY(True,'camera')
    try:
        # Set before the first render. Camera geometry, resolution, and physics are unchanged.
        env.unwrapped.model.vis.quality.shadowsize=128
        for b in range(1,batches+1):
            path=ROOT/f'batch-{b}.pt'
            if path.exists():
                d=torch.load(path,map_location='cpu',weights_only=True)
                model.load_state_dict(d['model']); opt.load_state_dict(d['optimizer'])
                torch.set_rng_state(d['rng'])
                continue
            trace=[]; rows=[]
            for i in range(4):
                row, rollout_trace=collect(env,model,54_000_000+4*b+i,i+1)
                trace.extend(rollout_trace); rows.append(row)
                print('camera train',b,i,row,flush=True)
            update(model,opt,trace)
            write(ROOT/f'batch-{b}.json',{'rows':rows,'decisions':len(trace)})
            save(path,dict(model=model.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state()))
            return

        if not (ROOT/'camera-ppo.pt').exists():
            save(ROOT/'camera-ppo.pt',model.state_dict())
    finally: env.close()
    env=SharedXY(True,'camera')
    try:
        test=ROOT/'test.json'
        zero=ROOT/'zero-shot-validation.json'
        count=number_scored
        active=ROOT.parent/'camera-active-v1'
        if not select_active(env,model,active):
            return
        selected=json.loads((active/'selection.json').read_text())
        if selected['model_sha256'] != hashlib.sha256((ROOT/'camera-ppo.pt').read_bytes()).hexdigest():
            raise ValueError('Held-out checkpoint must match the frozen development checkpoint')
        model.load_state_dict(torch.load(ROOT/'camera-ppo.pt',map_location='cpu',weights_only=True))
        active_won=selected['active']
        active_test=active/'test.json'
        if active_won and count(active_test)<count(test):
            evaluate(env,model,active_test,1801000,episodes,actor_class=ActiveCameraActor)
            return
        if count(test) == min(4,episodes) and count(zero)<4:
            model.load_state_dict(torch.load(initial,map_location='cpu',weights_only=True))
            evaluate(env,model,zero,1601000,4)
        else:
            evaluate(env,model,test,1801000,episodes)
        if count(test)==episodes and count(zero)==4 and (not active_won or count(active_test)==episodes):
            write(ROOT/'complete.json',dict(test_episodes=episodes))
    finally: env.close()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--start',type=Path,required=True)
    p.add_argument('--batches',type=int,default=2)
    p.add_argument('--test-episodes',type=int,default=100)
    a=p.parse_args()
    ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/'writer.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        train(a.start,a.batches,a.test_episodes)

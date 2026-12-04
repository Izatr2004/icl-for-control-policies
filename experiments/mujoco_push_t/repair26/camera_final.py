"""Freeze an independently trained RGB selector and tracker on development episodes."""
import argparse
import fcntl
import hashlib
import json
import time

import numpy as np
import torch

from benchmark import OUT, write
from camera_eval import CameraActor, rollout
from camera_recovery import BoundedRecoveryActor
from camera_observer import PoseObserverActor
from camera_scratch import heldout_episode, training_env
from strokes import SCALE, Selector
from train_strokes import save

TRIALS = OUT/'repair26'
ROOT = TRIALS/'camera-final'
TRACKER = TRIALS/'camera-recovery-metric-dev/selection.json'
CANDIDATES = ('camera-scratch','camera-metric','camera-episode','camera-metric-observer')
DEV_BASE = 95_600_000
TEST_BASE = 101_300_000
N_DEV = 8
N_TEST = 40


def load(path):
    weights = torch.load(path,map_location='cpu',weights_only=True)
    actor = Selector(weights['actor.weight'].shape[1] == len(SCALE)+2)
    actor.load_state_dict(weights)
    return actor.eval()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def select(actor_class):
    reports = {}
    for candidate in CANDIDATES:
        source = 'camera-metric' if candidate == 'camera-metric-observer' else candidate
        controller = PoseObserverActor if candidate == 'camera-metric-observer' else actor_class
        path = TRIALS/source/'selected.pt'
        if not path.exists():
            continue
        report = ROOT/f'dev-{candidate}.json'
        if not report.exists():
            model = load(path)
            rows = []
            env = training_env()
            try:
                for i in range(N_DEV):
                    q=i%4+1
                    env.unwrapped.quadrants=(q,)
                    row,actor,_=rollout(env, DEV_BASE+q*10000+i//4, model, actor_class=controller)
                    if hasattr(actor, 'close'):
                        actor.close()
                    rows.append(row)
            finally:
                env.close()
            write(report, dict(rows=rows, finished=sum(r['finished'] for r in rows),
                               reached=sum(r['reached'] for r in rows),
                               mean_final=float(np.mean([r['end_overlap'] for r in rows])),
                               sha256=digest(path)))
        reports[candidate] = json.loads(report.read_text())
    if len(reports) == len(CANDIDATES):
        chosen = max(CANDIDATES,key=lambda key: tuple(reports[key][k] for k in ('finished','reached','mean_final')))
        src = 'camera-metric' if chosen == 'camera-metric-observer' else chosen
        controller = PoseObserverActor if chosen == 'camera-metric-observer' else actor_class
        path = TRIALS/src/'selected.pt'
        if digest(path)!=reports[chosen]['sha256']:
            raise RuntimeError('The evaluated camera checkpoint changed')
        save(ROOT/'selected.pt', load(path).state_dict())
        write(ROOT/'selection.json', dict(selected=chosen,actor_class=controller.__name__,
              source=str(path),source_sha256=digest(path),test_base=TEST_BASE,test_count=N_TEST))


def main(test_only):
    ROOT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    if not TRACKER.exists():
        time.sleep(10)
        return
    classes = {cls.__name__:cls for cls in (CameraActor,BoundedRecoveryActor,PoseObserverActor)}
    actor_class = classes[json.loads(TRACKER.read_text())['actor_class']]
    if not (ROOT/'selection.json').exists():
        if not test_only:
            with (ROOT/'dev.lock').open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                if not (ROOT/'selection.json').exists():
                    select(actor_class)
        if not (ROOT/'selection.json').exists():
            time.sleep(10)
            return
    frozen = json.loads((ROOT/'selection.json').read_text())
    heldout_episode(load(ROOT/'selected.pt'),root=ROOT,base=TEST_BASE,episodes=N_TEST,
                    actor_class=classes[frozen['actor_class']])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--heldout-only',action='store_true')
    main(p.parse_args().heldout_only)

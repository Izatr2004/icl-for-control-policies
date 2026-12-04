"""Select the camera pose tracker on paired development, then test the frozen state-to-RGB transfer."""
import fcntl
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from camera_capacity import defer_if_busy
from benchmark import OUT, write
from camera_eval import CameraActor
from camera_recovery import BoundedRecoveryActor
from camera_train import evaluate
from control import SharedXY
from strokes import Selector


ROOT=OUT/'repair26'
DEV=ROOT/'camera-recovery-metric-dev'
TEST=ROOT/'camera-recovery-transfer'
BASE=96_500_000
EPISODES=20
CLASSES={'CameraActor':CameraActor,'BoundedRecoveryActor':BoundedRecoveryActor}


def freeze():
    selection=DEV/'selection.json'
    if selection.is_file():
        return json.loads(selection.read_text())
    metrics={}
    seeds=[94_100_000+(i%4+1)*10_000+i//4 for i in range(16)]
    for name in CLASSES:
        path=DEV/f'{name}.json'
        report=json.loads(path.read_text())
        rows=report['rows']
        if len(rows)<16:
            return None
        if [r['seed'] for r in rows]!=seeds:
            raise ValueError('Mismatched development cohort')
        medians=np.median([r['pose_error_percentiles'] for r in rows],axis=0)
        metrics[name]=dict(reached=report['reached'],finished=report['finished'],episodes=16,
                           median_episode_frame_p90_center_mm=medians[1,0],
                           median_episode_frame_p90_yaw_deg=medians[1,1],
                           median_episode_frame_p99_center_mm=medians[2,0])
    def rank(name):
        m=metrics[name]
        return (m['finished'],m['reached'],-m['median_episode_frame_p90_center_mm'])
    name=max(CLASSES,key=rank)
    code=Path(__file__).parent
    selected={'actor_class':name,'metrics':metrics,'development_base':94_100_000,
              'score_order':['finished','reached','lower_median_episode_frame_p90_center_mm'],
              'training':'state-metric PPO, no RGB fine-tuning in this transfer control',
              'checkpoint_sha256':hashlib.sha256((ROOT/'state-metric/selected.pt').read_bytes()).hexdigest(),
              'source_sha256':{f:hashlib.sha256((code/f).read_bytes()).hexdigest() for f in
                               ('camera_recovery.py','camera_pose.py')},
              'heldout_base':BASE,'heldout_episodes':EPISODES}
    write(selection,selected)
    return selected


def main():
    if defer_if_busy():
        return
    selected=freeze()
    if selected is None:
        return
    TEST.mkdir(exist_ok=True)
    with (TEST/'writer.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        model=Selector(use_metric=True)
        checkpoint=ROOT/'state-metric/selected.pt'
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest()!=selected['checkpoint_sha256']:
            raise RuntimeError('Transfer checkpoint changed since development selection')
        model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True))
        model.eval()
        torch.set_num_threads(1)
        env=SharedXY(True,'camera')
        try:
            out=TEST/'test.json'
            evaluate(env,model,out,BASE,EPISODES,actor_class=CLASSES[selected['actor_class']])
            d=json.loads(out.read_text())
            if d['episodes']==EPISODES:
                write(TEST/'complete.json',dict(selected_actor=selected['actor_class'],episodes=EPISODES,
                                                reached=d['reached'],finished=d['finished']))
        finally:
            env.close()


if __name__=='__main__':
    main()

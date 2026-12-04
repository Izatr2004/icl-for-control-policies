"""Compare frozen perception implementations on paired development rollouts."""
import json
import argparse
from pathlib import Path

import mujoco
import torch

from benchmark import OUT, write
from camera_eval import CameraActor, rollout
from camera_recovery import BoundedRecoveryActor, RecoveryActor
from control import SharedXY
from strokes import Selector


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--metric',action='store_true')
    args=parser.parse_args()
    root=OUT/'repair26'/('camera-recovery-metric-dev' if args.metric else 'camera-recovery-dev')
    root.mkdir(exist_ok=True)
    model=Selector(use_metric=args.metric)
    checkpoint=OUT/'repair26'/('state-metric/selected.pt' if args.metric else 'camera/camera-ppo.pt')
    model.load_state_dict(torch.load(checkpoint,weights_only=True))
    model.eval()
    env=SharedXY(True,'camera')
    e=env.unwrapped
    e.model.vis.quality.offsamples=0
    def flags(scene):
        scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW]=0
        scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION]=0
    e.camera=lambda:e.render(camera='overhead',scene_option=e._camera_option,scene_callback=flags)
    try:
        for j in range(16):
            q=j%4+1
            env.unwrapped.quadrants=(q,)
            for cls in (CameraActor, BoundedRecoveryActor if args.metric else RecoveryActor):
                path=root/(cls.__name__+'.json')
                rows=json.loads(path.read_text())['rows'] if path.exists() else []
                if len(rows)>j: continue
                row,_,_=rollout(env,(94_100_000 if args.metric else 92_000_000)+q*10_000+j//4,model,actor_class=cls)
                rows.append(row)
                write(path,dict(episodes=len(rows),reached=sum(r['reached'] for r in rows),
                                finished=sum(r['finished'] for r in rows),rows=rows))
                print(cls.__name__,j,row['finished'],row['pose_error_percentiles'],flush=True)
    finally:env.close()

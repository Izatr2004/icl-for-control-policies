"""Development-only paired placement and estimation errors for the physics observer."""
import json
from pathlib import Path

import mujoco
import torch

from benchmark import OUT, write
from camera_eval import rollout
from camera_observer import PoseObserverActor
from camera_recovery import BoundedRecoveryActor
from control import SharedXY
from strokes import Selector


class FixedSeedTracker(BoundedRecoveryActor):
    def __init__(self,model,seed=21,mode='greedy'):
        super().__init__(model,21,mode)


if __name__=='__main__':
    root=OUT/'repair26/camera-observer-dev'
    root.mkdir(parents=True,exist_ok=True)
    model=Selector(use_metric=True)
    model.load_state_dict(torch.load(OUT/'repair26/state-metric/selected.pt',weights_only=True))
    model.eval()
    env=SharedXY(True,'camera')
    e=env.unwrapped
    e.model.vis.quality.offsamples=0
    def flags(scene):
        scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW]=0
        scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION]=0
    e.camera=lambda:e.render(camera='overhead',scene_option=e._camera_option,scene_callback=flags)
    try:
        for i in range(16):
            q=i%4+1
            env.unwrapped.quadrants=(q,)
            for cls in [FixedSeedTracker,PoseObserverActor]:
                path=root/(cls.__name__+'.json')
                rows=json.loads(path.read_text())['rows'] if path.exists() else []
                if len(rows)>i:continue
                row,actor,_=rollout(env,98_000_000+10000*q+i//4,model,actor_class=cls)
                if cls==PoseObserverActor:actor.close()
                rows.append(row)
                write(path,dict(episodes=len(rows),finished=sum(r['finished'] for r in rows),
                                reached=sum(r['reached'] for r in rows),rows=rows))
                print(cls.__name__,i,row['finished'],row['pose_error_percentiles'],flush=True)
    finally:env.close()

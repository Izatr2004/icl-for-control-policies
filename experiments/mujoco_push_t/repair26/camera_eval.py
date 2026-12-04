"""Run the camera controller on real RGB/proprio/goal observations for 15 seconds."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from benchmark import write
from camera_pose import CameraPose
from control import Script, SharedXY
from env import CENTER
from strokes import SCALE, Selector, StrokeActor


class Reference(StrokeActor):
    def _choose_plan(self, xy, yaw, frame, tip):
        return Script._choose_plan(self, xy, yaw, frame, tip)


class CameraActor:
    def __init__(self, model, seed=21, mode='greedy'):
        self.tracker = CameraPose()
        self.model, self.seed, self.mode = model, seed, mode
        self.actor = None

    def step(self, obs):
        xy, yaw = self.tracker.estimate(obs['rgb'])
        tip = obs['proprio'][-4:-1]
        goal = CENTER + obs['goal'].astype(float) / 5.
        if self.actor is None:
            actor_class = Reference if self.model is None else StrokeActor
            self.actor = actor_class(self.model, xy, yaw, tip, goal, seed=self.seed, mode=self.mode)
        return self.actor.act(xy, yaw, tip, goal), xy, yaw


def rollout(env, seed, model, mode='greedy', actor_class=CameraActor):
    cam = actor_class(model, seed+1, mode)
    obs, _ = env.reset(seed=seed)
    errors = []
    rewards = []
    reached = False
    for t in range(150):
        action, xy, yaw = cam.step(obs)
        # Ground truth below is used only to score perception on frames already acted on.
        tx, ty = env.unwrapped.block_pose
        errors.append([1000*np.linalg.norm(tx-xy), np.rad2deg(abs(np.angle(np.exp(1j*(ty-yaw)))))])
        obs, reward, term, trunc, info = env.step(action)
        reached |= info['peak'] >= .9
        rewards.append(reward)
        if bool(term or trunc) != (t == 149):
            raise RuntimeError('unexpected episode horizon')
    return dict(seed=seed, reached=bool(reached), finished=bool(info['success']),
                end_overlap=float(info['overlap']),
                pose_error_percentiles=np.percentile(errors,[50,90,99],axis=0).tolist()), cam, rewards


def load_deployment(directory):
    """Return frozen weights and the per-episode observer/controller constructor."""
    from camera_observer import PoseObserverActor
    from camera_recovery import BoundedRecoveryActor
    spec = json.loads((directory/'selection.json').read_text())
    classes = {cls.__name__: cls for cls in (CameraActor, BoundedRecoveryActor, PoseObserverActor)}
    state = torch.load(directory/'selected.pt', map_location='cpu', weights_only=True)
    model = Selector(use_metric=state['actor.weight'].shape[1] == len(SCALE) + 2)
    model.load_state_dict(state)
    return model.eval(), classes[spec['actor_class']]


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path, required=True)
    source=p.add_mutually_exclusive_group(required=True)
    source.add_argument('--checkpoint',type=Path)
    source.add_argument('--deployment',type=Path,help='Frozen camera-final directory, including observer selection')
    source.add_argument('--script-reference', action='store_true')
    p.add_argument('--base',type=int,default=1601000)
    p.add_argument('--per-quadrant',type=int,default=1)
    args=p.parse_args()
    model=None
    controller = CameraActor
    if args.deployment:
        model, controller = load_deployment(args.deployment)
    if args.checkpoint:
        weights=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
        model=Selector(use_metric=weights['actor.weight'].shape[1] == len(SCALE) + 2)
        model.load_state_dict(weights)
        model.eval()
    env=SharedXY(True,'camera')
    rows=[]
    try:
        for i in range(args.per_quadrant):
            for q in range(1,5):
                env.unwrapped.quadrants=(q,)
                row,actor,_=rollout(env,args.base+q*10000+i,model,actor_class=controller)
                if hasattr(actor, 'close'):
                    actor.close()
                rows.append(row)
                print(row,flush=True)
                write(args.output,{'episodes':len(rows),'reached':sum(r['reached'] for r in rows),
                                  'finished':sum(r['finished'] for r in rows),'rows':rows})
    finally:
        env.close()

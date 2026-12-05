"""Matched public state-only controls for the clean image-derived intent study."""
import argparse
import json
from pathlib import Path

import numpy as np

from intent_memory import IntentMemory
from memory_bc import score
from pixel_cycles import PixelCycles
from pixel_intent import OUT
from script_demos import ROOT


def relative_tail(state,reference):
    s=state[...,-7:].copy()
    sn=s[...,5].copy();cs=s[...,6].copy()
    s[...,5]=sn*reference[1]-cs*reference[0]
    s[...,6]=cs*reference[1]+sn*reference[0]
    return s


class RelativeStateCycles:
    def __init__(self,paths):
        trajectories=[]
        for p in paths:
            with np.load(p) as d:
                trajectories.append((d["obs_state"],d["action"]))
        heading=np.mean([s[-1,-2:] for s,_ in trajectories],axis=0)
        self.reference=heading/np.linalg.norm(heading)
        self.model=PixelCycles([(relative_tail(s,self.reference),a) for s,a in trajectories])

    def reset(self):
        self.model.reset()

    def act(self,state):
        return self.model.act(relative_tail(state,self.reference))


def run(n):
    folder=OUT/f"q{n}";manifest=folder/"frozen.json"
    data=json.loads(manifest.read_text())
    paths=[ROOT/"demos"/"train"/Path(p).name for p in data["design"]["training_rgb"]]
    for name,cls in (("original-intent",IntentMemory),("relative-camera-intent-code",RelativeStateCycles)):
        target=folder/f"matched-state-{name}.json"
        if target.exists() and json.loads(target.read_text())["episodes"]==12:
            continue
        policy=cls(paths)
        score(policy,1_320_000_000,3,target,
              dict(teacher="state",method=name,training_count=len(paths),
                   paired_camera_manifest=str(manifest),training_seeds=[p.name for p in paths]))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("per_q",type=int,choices=(64,256))
    run(p.parse_args().per_q)

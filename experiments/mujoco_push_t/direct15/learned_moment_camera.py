"""Camera intent BC with separately learned XY and heading estimators from demonstration pixels."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from camera_actor_score import score_actor
from learned_pixel_pose import OUT as CNN,LearnedEncoder,OpticalCNN,fit as fit_cnn
from pixel_circular import CircularMoments
from pixel_cycles import PixelCycles
from pixel_intent import OUT as ORIGINAL,PROTOCOL as BASE_PROTOCOL,digest,freeze
from rich_terminal_moments import train_mixture
from script_demos import ROOT,store

OUT=ROOT/"learned-moment-camera-bc"
SPLITS={"dev":[1_320_000_000,3],"replication":[1_325_000_000,5],"test":[1_353_000_000,10]}
PROTOCOL=dict(BASE_PROTOCOL,splits=SPLITS,representation="XY estimated by CNN from cropped real foreground. Heading estimated by augmented moments of actual partially visible terminal demo images. Both learn calibration from successful training goal-image pairs. The motor BC observes only the camera-derived features, robot proprio and explicit teacher goal.",
              selection_basis="16 fixed, separate recorded RGB validation demonstrations on terminal XY and goal-relative heading residuals")


class TwoHeadVision:
    def __init__(self,base,mixed,checkpoint):
        net=OpticalCNN()
        net.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=True)["model"])
        self.position=LearnedEncoder(net,base["transform"],base["mass"])
        self.heading=CircularMoments(mixed)
    def reset(self):
        self.position.reset();self.heading.reset()
    def observe(self,image,proprio,goal):
        a=self.position.observe(image,proprio,goal);b=self.heading.observe(image,proprio,goal)
        return np.r_[a[:5],b[-2:]].astype(np.float32)
    def trajectory(self,images,proprio,goal):
        a=self.position.trajectory(images,proprio,goal);b=self.heading.trajectory(images,proprio,goal)
        return np.concatenate((a[:,:5],b[:,-2:]),axis=1)


class Actor:
    def __init__(self,vision,motor):
        self.vision=vision;self.motor=motor
    def reset(self):
        self.vision.reset();self.motor.reset()
    def act(self,obs):
        return self.motor.act(self.vision.observe(obs["rgb"],obs["proprio"],obs["goal"]))


def optics(n):
    root=ORIGINAL/f"q{n}";folder=OUT/f"q{n}";trained=CNN/f"q{n}/optics.pt"
    with np.load(root/"foreground-moments.npz") as d:base=dict(d)
    with np.load(folder/"partial-foreground-moments.npz") as d:mixed=dict(d)
    return TwoHeadVision(base,mixed,trained)


def fit(n):
    folder=OUT/f"q{n}";folder.mkdir(parents=True,exist_ok=True)
    if (folder/"frozen.json").exists():return
    original=ORIGINAL/f"q{n}"
    if not (original/"frozen.json").exists():raise SystemExit(75)
    if not (CNN/f"q{n}/result.json").exists():fit_cnn(n)
    model=json.loads((original/"frozen.json").read_text());paths=[Path(p) for p in model["design"]["training_rgb"]]
    directory=Path(__file__).resolve().parent
    sources=("learned_moment_camera.py","learned_pixel_pose.py","rich_terminal_moments.py","pixel_moments.py",
             "pixel_circular.py","pixel_cycles.py","camera_actor_score.py")
    design=dict(original_manifest=digest(original/"frozen.json"),input_paths=[str(p) for p in paths],
                cnn_sha256=digest(CNN/f"q{n}/optics.pt"),codes={str(directory/p):digest(directory/p) for p in sources},
                protocol_sha256=digest(OUT/"protocol.json"))
    freeze(folder/"fit-design.json",design)
    bank=folder/"partial-foreground-moments.npz"
    if not bank.exists():
        with np.load(original/"foreground-moments.npz") as d:base=dict(d)
        store(bank,train_mixture(paths,base))
    vision=optics(n);records={}
    for j,p in enumerate(paths):
        name=folder/"motor-history"/p.name
        if not name.exists():
            with np.load(p) as d:
                im,arm,goal,actions=(d[k] for k in ("obs_rgb","obs_proprio","obs_goal","action"))
            store(name,dict(camera_history=vision.trajectory(im,arm,goal),action=actions))
        records[str(name)]=digest(name)
        if (j+1)%64==0:print("learned optical motor records",j+1,"of",len(paths),flush=True)
    freeze(folder/"frozen.json",dict(design=design,bank_sha256=digest(bank),records=records))


def load(n):
    folder=OUT/f"q{n}";m=json.loads((folder/"frozen.json").read_text())
    if any(digest(Path(p))!=v for p,v in m["design"]["codes"].items()):raise ValueError("Frozen source changed")
    if digest(CNN/f"q{n}/optics.pt")!=m["design"]["cnn_sha256"] or digest(folder/"partial-foreground-moments.npz")!=m["bank_sha256"]:
        raise ValueError("Optical deployment parameters changed")
    original=ORIGINAL/f"q{n}";ref=original/"frozen.json"
    if digest(ref)!=m["design"]["original_manifest"] or digest(original/"foreground-moments.npz")!=json.loads(ref.read_text())["representation"]:
        raise ValueError("Camera calibration training artifact changed")
    pairs=[]
    for p,h in m["records"].items():
        if digest(Path(p))!=h:raise ValueError("Frozen demonstration trace changed")
        with np.load(p) as d:pairs.append((d["camera_history"],d["action"]))
    return Actor(optics(n),PixelCycles(pairs))


def evaluate(n,stage,block):
    folder=OUT/f"q{n}"
    if stage!="dev":
        d=json.loads((folder/"dev.json").read_text())
        if n!=256 or d["n"]!=12 or d["finished"]<9:raise ValueError("Development gate must pass first")
    if stage=="test":
        d=json.loads((folder/"replication.json").read_text())
        if d["n"]!=20 or d["finished"]<14 or os.environ["ICL_BC_RENDERER"]!="Mesa software EGL":
            raise ValueError("Qualification requires replication and stock Mesa EGL")
    base,count=SPLITS[stage]
    score_actor(load(n),folder/f"{stage}.json",digest(folder/"frozen.json"),base,count,block)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("stage",choices=("prepare","dev","replication","test"))
    p.add_argument("per_q",type=int,choices=(64,256));p.add_argument("--block",type=int,default=2)
    a=p.parse_args();torch.set_num_threads(1);OUT.mkdir(parents=True,exist_ok=True);freeze(OUT/"protocol.json",PROTOCOL)
    if a.stage=="prepare":fit(a.per_q)
    else:evaluate(a.per_q,a.stage,a.block)

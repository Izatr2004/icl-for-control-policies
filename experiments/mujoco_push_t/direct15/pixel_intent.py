"""Train and test a camera motor policy with data-derived foreground features and lift-cycle intents."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from bc_data import CAMERA_DATA, successful
from benchmark import write
from camera_collect import assert_hidden_target
from delta_control import DeltaXY
from pixel_cycles import PixelCycles
from pixel_moments import MomentEncoder, train_representation
from render_turn import camera_turn
from script_demos import ROOT, store


OUT=ROOT/"pixel-intent-bc"
SPLITS={"dev":[1_320_000_000,3],"replication":[1_325_000_000,5],"test":[1_350_000_000,10]}
PROTOCOL=dict(sizes=[64,256],splits=SPLITS,pilot_public_only=True,final_dev_gate=9,
              final_replication_gate=14,qualification_target=32,control_hz=10,episode_ticks=150,
              optics="Original stock target-hidden RGB in development, stock Mesa RGB throughout qualification",
              representation="red foreground moments and support projections. Camera-to-observed-goal map learned from terminal image/goal pairs. Orientation is relative to terminal images, trained by rotating observed foreground points. No shape dimensions, extrinsics, camera model, object-state or heading labels.",
              decisions="lift-cycle intents learned from observed tip + actual motor labels; closed-loop direct XY and binary lift")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(path,payload):
    if path.exists():
        if json.loads(path.read_text())!=payload:
            raise ValueError("Registered artifact would change: "+str(path))
    else:
        write(path,payload)


def fit(n):
    folder=OUT/f"q{n}";folder.mkdir(exist_ok=True)
    if (folder/"frozen.json").exists():
        return
    all_groups=successful("train",n)
    files=[CAMERA_DATA/"train"/p.name for group in all_groups for p in group]
    if any(len(g)!=n for g in all_groups) or not all(p.exists() for p in files):
        raise SystemExit(75)
    src=Path(__file__).resolve().parent
    design=dict(codes={str(src/k):digest(src/k) for k in
                ("pixel_intent.py","pixel_moments.py","pixel_cycles.py")},
                training_rgb={str(p):digest(p) for p in files},protocol_sha256=digest(OUT/"protocol.json"))
    freeze(folder/"fit-design.json",design)
    representation=folder/"foreground-moments.npz"
    if not representation.exists():
        corpus=train_representation(files)
        store(representation,corpus)
    with np.load(representation) as d:
        encoder=MomentEncoder(dict(d))
    records=[]
    for j,p in enumerate(files):
        track=folder/"motor-history"/p.name
        if not track.exists():
            encoder.reset()
            with np.load(p) as d:
                rgb,pro,goal,action=(d[k] for k in ("obs_rgb","obs_proprio","obs_goal","action"))
            obs=np.stack([encoder.observe(im,arm,g) for im,arm,g in zip(rgb,pro,goal)])
            store(track,dict(camera_history=obs,action=action,source=str(p)))
        records.append(track)
        if (j+1)%32==0:
            print("image-only motor trajectories",j+1,"of",len(files),flush=True)
    freeze(folder/"frozen.json",dict(design=design,representation=digest(representation),
           records={str(p):digest(p) for p in records}))


def score(n,stage,block):
    folder=OUT/f"q{n}"
    model=json.loads((folder/"frozen.json").read_text())
    if stage in ("replication","test"):
        primary=json.loads((folder/"dev.json").read_text())
        if n!=256 or primary["n"]!=12 or primary["finished"]<9:
            raise ValueError("Development gate has not passed")
    if stage=="test":
        extra=json.loads((folder/"replication.json").read_text())
        if extra["n"]!=20 or extra["finished"]<14 or os.environ["ICL_BC_RENDERER"]!="Mesa software EGL":
            raise ValueError("Qualification requires replication and stock Mesa EGL")
    if any(digest(Path(p))!=d for p,d in model["design"]["codes"].items()):
        raise ValueError("The frozen perception or control implementation changed")
    if digest(folder/"foreground-moments.npz")!=model["representation"]:
        raise ValueError("Frozen visual representation changed")
    with np.load(folder/"foreground-moments.npz") as d:
        encoder=MomentEncoder(dict(d))
    pairs=[]
    for name,checksum in model["records"].items():
        p=Path(name)
        if digest(p)!=checksum:
            raise ValueError("Frozen demonstrated sensor sequence changed")
        with np.load(p) as d:
            pairs.append((d["camera_history"],d["action"]))
    motor=PixelCycles(pairs)
    out=folder/f"{stage}.json";stamp=digest(folder/"frozen.json")
    result=json.loads(out.read_text()) if out.exists() else dict(manifest_sha256=stamp,rows=[])
    if result["manifest_sha256"]!=stamp:
        raise ValueError("Conflicting checkpoint in score history")
    done={r["seed"] for r in result["rows"]}
    base,count=SPLITS[stage]
    env=DeltaXY("camera","full")
    try:
        for i in range(count):
            for q in range(1,5):
                seed=base+10000*q+i
                if seed in done:
                    continue
                encoder.reset();motor.reset()
                env.unwrapped.quadrants=(q,)
                peak=motion=0.;contact=False
                with camera_turn():
                    obs,_=env.reset(seed=seed)
                    assert_hidden_target(env)
                    for tick in range(150):
                        if set(obs)!={"rgb","proprio","goal"}:
                            raise ValueError("Unexpected camera actor inputs")
                        numeric=encoder.observe(obs["rgb"],obs["proprio"],obs["goal"])
                        obs,_,term,trunc,info=env.step(motor.act(numeric))
                        if (term or trunc)!=(tick==149):
                            raise ValueError("Unexpected episode duration")
                        peak=max(peak,float(info["peak"]));motion=max(motion,float(info["displacement"]))
                        contact|=bool(info["contact"])
                result["rows"].append(dict(seed=seed,quadrant=q,renderer=os.environ["ICL_BC_RENDERER"],
                    peak=peak,final=float(info["overlap"]),finished=bool(info["success"]),
                    reached=peak>=.9,moved=motion>.02,contact=contact))
                result.update(n=len(result["rows"]),**{k:sum(r[k] for r in result["rows"])
                              for k in ("finished","reached","moved","contact")})
                write(out,result);print(out,seed,result["rows"][-1],flush=True)
                block-=1
                if not block:
                    return
    finally:
        env.close()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("prepare","dev","replication","test"))
    p.add_argument("per_q",type=int,choices=PROTOCOL["sizes"]);p.add_argument("--block",type=int,default=2)
    a=p.parse_args();OUT.mkdir(exist_ok=True,parents=True);freeze(OUT/"protocol.json",PROTOCOL)
    if a.stage=="prepare":
        fit(a.per_q)
    else:
        score(a.per_q,a.stage,a.block)

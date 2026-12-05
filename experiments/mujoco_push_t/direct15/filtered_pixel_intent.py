"""Fit and assess camera lift-cycle BC with causal data-derived foreground filtering."""
import argparse
import json
import os
from pathlib import Path

import numpy as np

from benchmark import write
from camera_collect import assert_hidden_target
from delta_control import DeltaXY
from pixel_circular import CircularMoments
from pixel_cycles import PixelCycles
from pixel_intent import OUT as ORIGINAL, PROTOCOL as ORIGINAL_PROTOCOL, digest, freeze
from render_turn import camera_turn
from script_demos import ROOT, store

OUT=ROOT/"filtered-pixel-intent-bc"
SPLITS={"dev":[1_320_000_000,3],"replication":[1_325_000_000,5],"test":[1_351_000_000,10]}
PROTOCOL=dict(ORIGINAL_PROTOCOL,splits=SPLITS,filter="Causal circular posterior on real foreground moments, with center smoothing based on visible pixel changes",
              optical_validation_selection="16 independent existing validation trajectories, terminal image-goal residuals only")


def fit(n):
    folder=OUT/f"q{n}";folder.mkdir(exist_ok=True)
    original=ORIGINAL/f"q{n}";source=original/"frozen.json"
    if not source.exists():
        raise SystemExit(75)
    model=json.loads(source.read_text());files=[Path(p) for p in model["design"]["training_rgb"]]
    src=Path(__file__).resolve().parent
    design=dict(sources={str(src/p):digest(src/p) for p in ("pixel_circular.py","pixel_cycles.py",
                       "pixel_moments.py","pixel_intent.py","filtered_pixel_intent.py")},
                training_seed_manifest=str(source),training_seed_sha256=digest(source),
                representation_sha256=digest(original/"foreground-moments.npz"),protocol_sha256=digest(OUT/"protocol.json"))
    freeze(folder/"fit-design.json",design)
    with np.load(original/"foreground-moments.npz") as d:
        encoder=CircularMoments(dict(d))
    checks={}
    for j,p in enumerate(files):
        result=folder/"motor-history"/p.name
        if not result.exists():
            with np.load(p) as d:
                im,pro,goal,action=(d[k] for k in ("obs_rgb","obs_proprio","obs_goal","action"))
            obs=encoder.trajectory(im,pro,goal)
            store(result,dict(camera_history=obs,action=action))
        checks[str(result)]=digest(result)
        if (j+1)%64==0:
            print("filtered observed trajectories",j+1,"of",len(files),flush=True)
    freeze(folder/"frozen.json",dict(design=design,records=checks))


def score(n,stage,block):
    folder=OUT/f"q{n}";manifest=folder/"frozen.json";m=json.loads(manifest.read_text())
    if stage!="dev":
        d=json.loads((folder/"dev.json").read_text())
        if n!=256 or d["n"]!=12 or d["finished"]<9:
            raise ValueError("Development gate must pass")
    if stage=="test":
        d=json.loads((folder/"replication.json").read_text())
        if d["n"]!=20 or d["finished"]<14 or os.environ["ICL_BC_RENDERER"]!="Mesa software EGL":
            raise ValueError("Qualification requires passed replication and stock Mesa")
    if any(digest(Path(p))!=h for p,h in m["design"]["sources"].items()):
        raise ValueError("Frozen code changed")
    rep=ORIGINAL/f"q{n}/foreground-moments.npz"
    if digest(rep)!=m["design"]["representation_sha256"]:
        raise ValueError("Frozen optical data changed")
    with np.load(rep) as d:
        visual=CircularMoments(dict(d))
    records=[]
    for p,h in m["records"].items():
        if digest(Path(p))!=h:
            raise ValueError("Frozen motor record changed")
        with np.load(p) as d:
            records.append((d["camera_history"],d["action"]))
    motor=PixelCycles(records)
    out=folder/f"{stage}.json";stamp=digest(manifest)
    report=json.loads(out.read_text()) if out.exists() else dict(manifest_sha256=stamp,rows=[])
    if report["manifest_sha256"]!=stamp:
        raise ValueError("Evaluation report belongs to another policy")
    done={r["seed"] for r in report["rows"]};base,count=SPLITS[stage]
    env=DeltaXY("camera","full")
    try:
        for i in range(count):
            for q in range(1,5):
                seed=base+10000*q+i
                if seed in done:
                    continue
                env.unwrapped.quadrants=(q,);motor.reset();visual.reset()
                peak=move=0.;touch=False
                with camera_turn():
                    obs,_=env.reset(seed=seed);assert_hidden_target(env)
                    for tick in range(150):
                        if set(obs)!={"rgb","proprio","goal"}:
                            raise ValueError("Unexpected camera actor inputs")
                        sensor=visual.observe(obs["rgb"],obs["proprio"],obs["goal"])
                        obs,_,term,trunc,info=env.step(motor.act(sensor))
                        if (term or trunc)!=(tick==149):
                            raise ValueError("Unexpected horizon")
                        peak=max(peak,float(info["peak"]));move=max(move,float(info["displacement"]))
                        touch|=bool(info["contact"])
                report["rows"].append(dict(seed=seed,quadrant=q,renderer=os.environ["ICL_BC_RENDERER"],
                        peak=peak,final=float(info["overlap"]),finished=bool(info["success"]),reached=peak>=.9,
                        moved=move>.02,contact=touch))
                report.update(n=len(report["rows"]),**{k:sum(r[k] for r in report["rows"]) for k in
                              ("finished","reached","contact","moved")})
                write(out,report);print(out,seed,report["rows"][-1],flush=True)
                block-=1
                if block==0:
                    return
    finally:
        env.close()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("stage",choices=("prepare","dev","replication","test"))
    p.add_argument("per_q",type=int,choices=(64,256));p.add_argument("--block",type=int,default=2)
    a=p.parse_args();OUT.mkdir(parents=True,exist_ok=True);freeze(OUT/"protocol.json",PROTOCOL)
    if a.stage=="prepare":
        fit(a.per_q)
    else:
        score(a.per_q,a.stage,a.block)

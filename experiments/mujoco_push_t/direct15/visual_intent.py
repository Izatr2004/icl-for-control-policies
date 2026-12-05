"""Camera-only demonstrated lift-cycle motor policy on target-hidden overhead RGB."""
import argparse
import fcntl
import json
import os
from pathlib import Path

from bc_data import CAMERA_DATA, successful
from benchmark import write
from camera_collect import assert_hidden_target
from delta_control import DeltaXY
from intent_memory import IntentMemory
from render_turn import camera_turn
from script_demos import ROOT
from visual_motor_memory import FIELD_KEYS, OUT as CACHE, Silhouette, compile_estimator, digest, features_for, freeze

OUT = ROOT / "camera-intent-bc"
SPLITS = {"dev": (1_320_000_000,3), "replication": (1_325_000_000,5), "test": (1_349_000_000,10)}
PROTOCOL = dict(pilot_successes_per_quadrant=64, final_successes_per_quadrant=256,
                development_cut=9, replication_cut=14, strong_finishes=32, seeds=SPLITS,
                steps=150, decision_hz=10, action="physical 2 cm/tick XY and learned binary lift",
                observations="original 96x96 overhead RGB, robot proprio and visible teacher goal",
                representation="fit published outline to foreground RGB, then demonstration lift-cycle intent BC",
                source="only observed images, proprio, goals and executed motor commands from the same clean demoes")


def build(n):
    paths = [CAMERA_DATA / "train" / p.name for group in successful("train",n) for p in group]
    if len(paths) != 4*n or not all(p.exists() for p in paths):
        raise SystemExit(75)
    with (CACHE / "features.writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        caches = features_for(paths)
    source = Path(__file__).resolve().parent
    names = ("visual_intent.py","visual_motor_memory.py","visual_t_pose.c","intent_memory.py",
             "sequence_memory.py","memory_bc.py")
    freeze(OUT/f"q{n}-frozen.json",dict(sources={str(source/k):digest(source/k) for k in names},
           camera_history={str(p):digest(p) for p in caches},protocol_sha256=digest(OUT/"protocol.json")))


def score(n,stage,block):
    manifest = OUT/f"q{n}-frozen.json"
    model = json.loads(manifest.read_text())
    if stage in ("replication","test"):
        primary=json.loads(report_path(n,"dev").read_text())
        if n!=PROTOCOL["final_successes_per_quadrant"] or primary["finished"]<9 or primary["n"]!=12:
            raise ValueError("The preregistered development gate must pass")
    if stage=="test":
        extra=json.loads(report_path(n,"replication").read_text())
        if extra["finished"]<14 or extra["n"]!=20:
            raise ValueError("The independent replication gate must pass first")
        if os.environ["ICL_BC_RENDERER"]!="Mesa software EGL":
            raise ValueError("Stock Mesa software EGL is required for qualification")
    for table in ("sources","camera_history"):
        if any(digest(Path(p))!=d for p,d in model[table].items()):
            raise ValueError(f"Frozen {table} changed")
    policy=IntentMemory([Path(p) for p in model["camera_history"]])
    lib=compile_estimator()
    out=report_path(n,stage)
    stamp=digest(manifest)
    result=json.loads(out.read_text()) if out.exists() else dict(manifest_sha256=stamp,rows=[])
    if result["manifest_sha256"]!=stamp:
        raise ValueError("A different camera policy produced the existing scores")
    done={r["seed"] for r in result["rows"]}
    env=DeltaXY("camera","full")
    base,count=SPLITS[stage]
    try:
        for i in range(count):
            for q in range(1,5):
                seed=base+10000*q+i
                if seed in done:
                    continue
                policy.reset()
                visual=Silhouette(lib)
                peak=move=0.
                contact=False
                env.unwrapped.quadrants=(q,)
                with camera_turn():
                    obs,_=env.reset(seed=seed)
                    assert_hidden_target(env)
                    for t in range(150):
                        if set(obs)!=FIELD_KEYS:
                            raise ValueError("Unexpected fields in camera deployment")
                        tail=visual.tail(obs["rgb"],obs["proprio"],obs["goal"])
                        obs,_,term,trunc,info=env.step(policy.act(tail))
                        if (term or trunc)!=(t==149):
                            raise ValueError("Episode horizon mismatch")
                        peak=max(peak,float(info["peak"]))
                        move=max(move,float(info["displacement"]))
                        contact|=bool(info["contact"])
                result["rows"].append(dict(seed=seed,quadrant=q,renderer=os.environ["ICL_BC_RENDERER"],
                         peak=peak,final=float(info["overlap"]),reached=peak>=.9,finished=bool(info["success"]),
                         moved=move>.02,contact=contact))
                result.update(n=len(result["rows"]),**{k:sum(r[k] for r in result["rows"])
                              for k in ("finished","reached","moved","contact")})
                write(out,result)
                print(out,seed,result["rows"][-1],flush=True)
                block-=1
                if not block:
                    return
    finally:
        env.close()


def report_path(n,stage):
    return OUT/f"q{n}-{stage}.json"


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("prepare","dev","replication","test"))
    p.add_argument("per_q",type=int,choices=(64,256))
    p.add_argument("--block",type=int,default=2)
    a=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    # JSON uses lists for the seed pairs, including after resuming a process.
    freeze(OUT/"protocol.json",json.loads(json.dumps(PROTOCOL)))
    if a.stage=="prepare":
        build(a.per_q)
    else:
        score(a.per_q,a.stage,a.block)

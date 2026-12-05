"""Validation-only failure localization by switching script/clone at a known tick."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from benchmark import write
from control import Script
from delta_control import DeltaXY
from motor_bc import BASE, DEV, Actor, MotorBC


def main(path):
    frozen = torch.load(path, map_location="cpu", weights_only=True)
    model = MotorBC(frozen["width"], False).eval()
    model.load_state_dict(frozen["model"])
    out = path.parent / f"rollin-{path.stem}.json"
    design = dict(checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  protocol="validation only, 12 identical natural starts per system; switches never enter policy training")
    report=json.loads(out.read_text()) if out.exists() else dict(**design, rows=[])
    if report["checkpoint_sha256"]!=design["checkpoint_sha256"]:raise ValueError("Candidate changed")
    env=DeltaXY()
    try:
        completed={(r["condition"],r["seed"]) for r in report["rows"]}
        for i in range(3):
            for q in range(1,5):
                seed=DEV+q*10000+i
                for expert_prefix,cut in ((True,60),(True,100),(False,60)):
                    condition=("script-then-clone" if expert_prefix else "clone-then-script")+f"-{cut}"
                    if (condition,seed) in completed:continue
                    env.unwrapped.quadrants=(q,)
                    obs,info=env.reset(seed=seed)
                    script=Script(env.unwrapped,seed+1,True)
                    clone=Actor(model)
                    at_switch=0.; peak=0.
                    for t in range(150):
                        if t==cut:
                            at_switch=float(info["overlap"])
                            if expert_prefix:
                                # Retain past measured states and actual actions; replan the first learned chunk.
                                clone.pending.clear()
                            else:
                                script=Script(env.unwrapped,seed+1,True)
                        scripted = (t < cut) == expert_prefix
                        if scripted:
                            action=env.action_from_absolute(script.command(info))
                            if expert_prefix:
                                clone.step(obs)
                                clone.prev=action
                        else:
                            action=clone.step(obs)
                        obs,_,term,trunc,info=env.step(action)
                        assert (term or trunc)==(t==149)
                        peak=max(peak,float(info["peak"]))
                    report["rows"].append(dict(seed=seed,condition=condition,overlap_at_switch=at_switch,
                                                   peak=peak,final=float(info["overlap"]),finished=bool(info["success"])))
                    write(out,report)
    finally:env.close()
    for name in sorted({r["condition"] for r in report["rows"]}):
        group=[r for r in report["rows"] if r["condition"]==name]
        print(name, "already successful at switch", sum(r["overlap_at_switch"]>=.9 for r in group),
              "finishes", sum(r["finished"] for r in group),"of",len(group),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint",type=Path)
    a=p.parse_args();torch.set_num_threads(1)
    main(a.checkpoint)

"""Freeze a visual student on six paired validation starts, using closed-loop control."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil

from camera_rollout import RUNTIME, render_capacity, renderer_bus, trial

import numpy as np
import torch
from camera_student import VisualStudent, atomic_json, load_groups
from data import episode_seed
from control import SharedXY


def select(folder, block):
    torch.set_num_threads(1)
    design = json.loads((folder/"design.json").read_text())
    trained = json.loads((folder/"trained.json").read_text())
    if trained["selection"] != "rollout":
        raise RuntimeError("Not a rollout-selected student")
    checkpoints = sorted(folder.glob("candidate-*.pt"), key=lambda p:int(p.stem.split("-")[1]))
    if len(checkpoints) != 4:
        raise RuntimeError("Selection requires the four predeclared training quartiles")
    data = load_groups(design["teacher"],"validation",2)
    env = SharedXY(True,"camera")
    env.unwrapped.goal_visible = False
    frontier = []
    renderer = "stock software EGL" if os.getenv("LIBGL_ALWAYS_SOFTWARE")=="1" else "stock hardware EGL"
    bus = renderer_bus()
    candidates = []
    try:
        for path in checkpoints:
            checkpoint = torch.load(path,map_location="cpu",weights_only=True)
            model = VisualStudent().eval()
            model.load_state_dict(checkpoint["model"])
            report_path=folder/f'{path.stem}-validation.json'
            digest=hashlib.sha256(path.read_bytes()).hexdigest()
            report=json.loads(report_path.read_text()) if report_path.exists() else dict(checkpoint=digest,numerical_runtime=RUNTIME,rows=[])
            if report['checkpoint'] != digest:
                raise RuntimeError("Candidate checkpoint changed during validation")
            candidates.append((path,model,checkpoint["validation_loss"],report,report_path))
        for group in data:
            seed=episode_seed("validation",group["q"],group["index"],3)
            scored=[row for _,_,_,report,_ in candidates for row in report["rows"] if row["seed"]==seed]
            if len(scored)==len(candidates):
                continue
            if any((r["renderer"],r["renderer_pci_bus"])!=(renderer,bus) for r in scored):
                continue
            for path,model,_,report,report_path in candidates:
                if any(r["seed"]==seed for r in report["rows"]): continue
                with render_capacity():
                    row=trial(env,model,group,group,"validation","correct",seed,"cpu")
                row.update(renderer=renderer,renderer_pci_bus=bus)
                report["rows"].append(row)
                atomic_json(report_path,report)
                block-=1
                print(path.name,"validation",row,flush=True)
                if block<=0:
                    return
        if any(len(report["rows"])!=len(data) for _,_,_,report,_ in candidates):
            return
        for path,_,loss,report,_ in candidates:
            rows=report["rows"]
            frontier.append((sum(r["finished"] for r in rows),sum(r["reached"] for r in rows),
                             float(np.mean([r["peak"] for r in rows])),-loss,path))
    finally:
        env.close()
    best=max(frontier,key=lambda row:row[:4])
    tmp=folder/"promoting.pt"
    shutil.copyfile(best[4],tmp)
    tmp.replace(folder/"selected.pt")
    atomic_json(folder/"complete.json",dict(criterion="development finishes, reaches, mean peak overlap, negative held-out action loss",
                 candidates=[dict(checkpoint=p.name,finished=f,reached=r,peak=k,validation_loss=-v) for f,r,k,v,p in frontier],
                 selected_candidate=best[4].name,checkpoint_sha256=hashlib.sha256((folder/"selected.pt").read_bytes()).hexdigest()))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--block",type=int,default=3)
    args=parser.parse_args()
    if not (args.folder/"complete.json").exists():
        select(args.folder,args.block)

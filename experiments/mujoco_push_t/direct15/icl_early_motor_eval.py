"""Paired evaluation of the first clean checkpoint with and without temporal ensembling."""
import hashlib
import json

from camera_runtime import use_collector_runtime
use_collector_runtime()
import torch

from benchmark import write
from direct15.icl_chunk_policy import Actor,TemporalEnsemble
from direct15.icl_chunk_train import OUT,load,rows,score
from direct15.icl_data import BASE,FROZEN_SHA
from direct15.icl_transition import summarize


def main():
    folder=OUT.parent/"first-checkpoint-motor"
    folder.mkdir(parents=True,exist_ok=True)
    checkpoint=OUT/"step-600.pt"
    sha=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    design=dict(sha256=sha,step=600,teacher=FROZEN_SHA,conditions=["correct","wrong","none"],
        modes=["fresh","ensemble"],cohorts=["validation","test-in","test-q4"],
        execution="Reobserve and issue one action each tick. Fresh uses the current prediction. Ensemble uses up to six forecasts for the current tick, weighted by exp(-age/2).",
        purpose="Fixed intermediate checkpoint before later training and fresh confirmation. Report every cell.")
    spec=folder/"protocol.json"
    if spec.exists() and json.loads(spec.read_text())!=design:raise ValueError("Intermediate evaluation changed")
    write(spec,design)
    model=load(checkpoint)
    for split in design["cohorts"]:
        items=rows(split)
        for mode,kind in zip(design["modes"],(Actor,TemporalEnsemble)):
            dest=folder/f"{split}-{mode}.json"
            if dest.exists():continue
            r=score(model,items,split,design["conditions"],1,kind)
            by={c:[x for x in r if x["condition"]==c] for c in design["conditions"]}
            seeds={x["seed"] for x in by["correct"]}
            if len(seeds)!=12 or any({x["seed"] for x in group}!=seeds for group in by.values()):
                raise ValueError("Mismatched query starts")
            if split.startswith("test"):
                ceiling=json.loads((BASE/f"{split}-teacher-ceiling.json").read_text())
                if {x["seed"] for x in ceiling["rows"]}!=seeds:raise ValueError("Teacher evaluated on different starts")
            totals={c:summarize(group) for c,group in by.items()}
            write(dest,dict(summary=totals,rows=r,sha256=sha,execution=mode))
            print(split,mode,totals,flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    main()

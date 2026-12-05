"""Compare two in-progress neural students on reserved physical resets of the validation goals."""
import argparse
import hashlib
import json

from camera_runtime import use_collector_runtime
use_collector_runtime()
import torch

from benchmark import write
from data import episode_seed
from delta_control import DeltaXY
from direct15.icl_chunk_policy import Actor,SUPPORT
from direct15.icl_chunk_train import OUT,load,rows,score
from direct15.icl_data import BASE,FROZEN_SHA,MANIFEST,trial
from direct15.icl_transition import score_episode,summarize
from state_student import save,wrong_context
from validate_intent import load_frozen


FOLDER=OUT.parent/"interim-validation"
ARMS=((OUT,1360),(OUT.parent/"context-motor-refit",160))
CONDITIONS=("correct","wrong","none")


def register():
    FOLDER.mkdir(parents=True,exist_ok=True)
    for folder,step in ARMS:
        snapshot=FOLDER/f"{folder.name}-{step}.pt"
        if snapshot.exists():continue
        ck=torch.load(folder/"resume.pt",map_location="cpu",weights_only=False)
        if ck["step"]!=step or ck["source"]!=FROZEN_SHA:raise ValueError("Requested intermediate checkpoint unavailable")
        save(snapshot,dict(model=ck["model"],step=step,source=FROZEN_SHA))
    spec=dict(source=FROZEN_SHA,slots=[4,5],quadrants=[1,2,3],conditions=list(CONDITIONS),
        purpose="Interim one-action diagnostics on two new resets per validation goal. These snapshots do not enter final selection.",
        models={f"{f.name}-{step}":hashlib.sha256((FOLDER/f"{f.name}-{step}.pt").read_bytes()).hexdigest() for f,step in ARMS})
    dest=FOLDER/"protocol.json"
    if dest.exists() and json.loads(dest.read_text())!=spec:raise ValueError("Interim check changed")
    write(dest,spec)
    return spec


@torch.inference_mode()
def main():
    design=register()
    items=rows("validation")
    env=DeltaXY("state","full")
    try:
        ceiling=FOLDER/"teacher.json"
        if not ceiling.exists():
            teacher=load_frozen(MANIFEST)
            results=[trial(env,teacher,"validation",int(row["quadrant"]),int(row["index"]),slot,record=False)
                     for row in items for slot in design["slots"]]
            write(ceiling,dict(rows=results,finished=sum(r["finished"] for r in results),source=FROZEN_SHA))
        expected={r["seed"] for r in json.loads(ceiling.read_text())["rows"]}
        for name,sha in design["models"].items():
            dest=FOLDER/f"{name}.json"
            if dest.exists():continue
            model=load(FOLDER/f"{name}.pt")
            results=[]
            for row in items:
                q,i=int(row["quadrant"]),int(row["index"])
                for slot in design["slots"]:
                    for condition in CONDITIONS:
                        source=wrong_context(items,row) if condition=="wrong" else row
                        k=0 if condition=="none" else 2
                        actor=Actor(model,source["state"][:k,SUPPORT],source["action"][:k,SUPPORT],commit=1)
                        results.append(score_episode(env,row,actor,"validation",condition,reset_seed=episode_seed("validation",q,i,slot)))
            totals={}
            for condition in CONDITIONS:
                r=[x for x in results if x["condition"]==condition]
                if len(r)!=24 or {x["seed"] for x in r}!=expected:raise ValueError("Mismatched validation resets")
                totals[condition]=summarize(r)
            write(dest,dict(summary=totals,rows=results,sha256=sha))
            print(name,totals,flush=True)
    finally:env.close()


def transfer():
    design=register()
    scores=[]
    for name in design["models"]:
        s=json.loads((FOLDER/f"{name}.json").read_text())["summary"]["correct"]
        scores.append(((s["finished"],s["reached"],s["mean_peak"],s["contact"]),name))
    _,name=max(scores)
    selected=dict(model=name,sha256=design["models"][name],
        rule="Best of the two intermediate snapshots on 24 validation resets, ranked by finishes, reaches, mean peak and contacts.",
        evaluation="Original distinct held-out goals in Q1–Q3 and Q4; paired correct, same-quadrant wrong, and empty prompt.")
    selection=FOLDER/"transfer-selection.json"
    if selection.exists() and json.loads(selection.read_text())!=selected:raise ValueError("Transfer model changed")
    write(selection,selected)
    model=load(FOLDER/f"{name}.pt")
    for split in ("test-in","test-q4"):
        dest=FOLDER/f"transfer-{split}.json"
        if dest.exists():continue
        outcomes=score(model,rows(split),split,CONDITIONS,1)
        ceiling=json.loads((BASE/f"{split}-teacher-ceiling.json").read_text())
        seeds={r["seed"] for r in ceiling["rows"]}
        summary={}
        for c in CONDITIONS:
            episodes=[r for r in outcomes if r["condition"]==c]
            if len(episodes)!=12 or {r["seed"] for r in episodes}!=seeds:raise ValueError("Unpaired transfer resets")
            summary[c]=summarize(episodes)
        write(dest,dict(selection=selected,summary=summary,rows=outcomes,teacher_finished=ceiling["finished"]))
        print(split,summary,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transfer",action="store_true")
    torch.set_num_threads(1)
    if parser.parse_args().transfer:transfer()
    else:main()

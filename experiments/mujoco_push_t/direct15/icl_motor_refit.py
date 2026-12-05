"""Keep the learned demonstration encoder fixed and emphasize the action executed this tick."""
import argparse
import hashlib
import json
import sys

if len(sys.argv)>1 and sys.argv[1] in ("dev","test","confirm"):
    from camera_runtime import use_collector_runtime
    use_collector_runtime()
import torch
from direct15 import icl_chunk_train as clean
from benchmark import write
from direct15.icl_data import FROZEN_SHA


OUT=clean.OUT.parent/"context-motor-refit"
STAGES=(500,1500,3200)
INITIAL=clean.OUT/"step-600.pt"


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("register","train","dev","test","confirm"))
    p.add_argument("--chunk",type=int,default=200)
    p.add_argument("--step",type=int,choices=STAGES)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    args=p.parse_args();torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True,parents=True)
    if args.mode=="register":
        spec=dict(teacher=FROZEN_SHA,parent=hashlib.sha256(INITIAL.read_bytes()).hexdigest(),
            frozen="Demonstration transformer from the first 600-update checkpoint. Cached exclusively for training.",
            trained="Neural motor transformer, matching heads and park classifier on all 1080 clean teacher episodes.",
            objective="Weight horizon components 4:2:1:1:1:1 and add first-action XY loss. Keep the learned multimodal command, contact-intent and parking heads.",
            stages=list(STAGES),seed=87211,learning_rate=.00035,commit=1,
            deployment="Online demo encoder and one directly predicted motor command per tick.",
            comparison="Report separately. Select by validation finishes, reaches, mean peak, contacts, then earliest. Paired standard tests and the 48 predeclared fresh goals.")
        path=OUT/"protocol.json"
        if path.exists() and json.loads(path.read_text())!=spec:raise ValueError("Motor-only study changed")
        write(path,spec)
    elif args.mode=="train":
        clean.train(args.chunk,args.device,out=OUT,milestones=STAGES,initial=INITIAL,motor_only=True)
    elif args.mode=="dev":
        clean.dev(args.step,OUT,arms=((1,""),))
    elif args.mode=="test":
        clean.test(1,"",out=OUT,milestones=STAGES)
    else:
        from direct15.icl_confirmation import evaluate
        rank,path,sha=clean.select(OUT,STAGES,"")
        selected=dict(path=str(path),sha256=sha,validation_finishes=rank[0],teacher_sha256=FROZEN_SHA,commit=1)
        evaluate(selected,OUT/"confirmation")

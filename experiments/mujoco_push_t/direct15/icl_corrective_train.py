"""Fine-tune the single-tick student on teacher recoveries from student-visited states."""
import argparse
import json
import sys

if len(sys.argv)>1 and sys.argv[1] in ("dev","test"):
    from camera_runtime import use_collector_runtime
    use_collector_runtime()
import torch
from direct15 import icl_chunk_train as clean
from benchmark import write
from direct15.icl_data import BASE,FROZEN_SHA


OUT=clean.OUT.parent/"context-motor-corrections"
CORRECTIONS=BASE/"corrective-train"
STAGES=(400,1200,2400)
DESIGN=dict(teacher=FROZEN_SHA,stages=STAGES,seed=615713,learning_rate=.00015,commit=1,
    parent="Select clean one-step checkpoint by validation finishes, reaches, mean peak, contacts, then earliest.",
    training="Equal numbers of examples from clean teacher rollouts and teacher-executed recovery suffixes on the 72 training goals.",
    supports="Clean training trajectories only. The target trajectory is excluded.",
    deployment="One direct motor action per 100 ms. Correct, same-quadrant wrong and empty demonstrations on paired starts.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("register","train","dev","test"))
    p.add_argument("--chunk",type=int,default=200)
    p.add_argument("--step",type=int,choices=STAGES)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    args=p.parse_args()
    torch.set_num_threads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    if args.mode=="register":
        filename=OUT/"protocol.json"
        if filename.exists() and json.loads(filename.read_text())!=json.loads(json.dumps(DESIGN)):
            raise ValueError("Corrective study design changed")
        write(filename,DESIGN)
    elif args.mode=="train":
        rank,initial,sha=clean.select(clean.OUT,clean.MILESTONES,"-one")
        write(OUT/"initial.json",dict(path=str(initial),sha256=sha,validation_rank=rank))
        clean.train(args.chunk,args.device,out=OUT,milestones=STAGES,initial=initial,corrections=CORRECTIONS)
    elif args.mode=="dev":
        clean.dev(args.step,OUT,arms=((1,""),))
    else:
        clean.test(1,"",out=OUT,milestones=STAGES)

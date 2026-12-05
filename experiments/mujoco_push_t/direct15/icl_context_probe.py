"""Test the trained demonstration encoder independently of the neural motor decoder."""
import argparse
import hashlib
import json

from camera_runtime import use_collector_runtime
use_collector_runtime()
import numpy as np
import torch

from benchmark import write
from delta_control import DeltaXY
from env import CENTER
from direct15.icl_chunk_policy import SUPPORT
from direct15.icl_chunk_train import OUT,load,rows
from direct15.icl_data import BASE,FROZEN_SHA
from direct15.icl_endpoint_baseline import fit,relative
from direct15.icl_extra_rollouts import EXTRA
from direct15.icl_transition import score_episode,summarize
from state_student import wrong_context


REPORT=OUT.parent/"context-encoder-motor-memory"


class ContextMemoryStudent:
    """Component control with a frozen demonstration transformer and a fitted motor memory."""
    def __init__(self,encoder,memory):
        self.encoder=encoder
        self.memory=memory
        self.anchor=None

    @torch.inference_mode()
    def reset(self,states,actions):
        if states.shape!=(len(states),150,9) or actions.shape!=(len(states),150,3):
            raise ValueError("Supply complete goal-hidden support trajectories and the corresponding motor commands")
        x=torch.from_numpy(states[:,SUPPORT][None])
        a=torch.from_numpy(actions[:,SUPPORT][None])
        self.anchor=self.encoder(x,a)[0].numpy()
        self.memory.reset()

    def act(self,state):
        if self.anchor is None:raise RuntimeError("Reset the student with its demonstrations before acting")
        return self.memory.act(relative(state,self.anchor))


@torch.inference_mode()
def run(confirmation=False):
    checkpoint=OUT/"step-600.pt"
    digest=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    fingers=hashlib.sha256()
    for source in sorted((BASE/"train").glob("q*-*.npz")):
        for path in (source,EXTRA/"round-0"/source.name):
            fingers.update(hashlib.sha256(path.read_bytes()).digest())
    spec=dict(context_checkpoint=digest,context_step=600,teacher=FROZEN_SHA,
        motor_training="Separate retrieval clone fitted to 432 Q1–Q3 teacher-generated episodes; leave-one-episode-out demo endpoints.",
        motor_data_sha256=fingers.hexdigest(),commit="Memory head uses three stored motor labels, with action correction from measured tip pose.",
        conditions=["correct","wrong","none"],cohorts=["validation","test-in","test-q4"],
        purpose="Component diagnosis: frozen neural context encoder with a separately fitted non-neural motor head.")
    REPORT.mkdir(parents=True,exist_ok=True)
    proto=REPORT/"protocol.json"
    if proto.exists() and json.loads(proto.read_text())!=spec:raise ValueError("Hybrid diagnostic changed")
    write(proto,spec)
    encoder=load(checkpoint).context
    memory,_,seeds=fit(1)
    if len(seeds)!=432:raise ValueError("Motor dataset size changed")
    student=ContextMemoryStudent(encoder,memory)
    if confirmation:
        from direct15.icl_confirmation import evaluate
        def build(support,k):
            student.reset(support["state"][:k],support["action"][:k])
            return student.act
        selected=dict(path=str(checkpoint),sha256=digest,teacher_sha256=FROZEN_SHA,
            motor_data_sha256=spec["motor_data_sha256"],architecture="hybrid demonstration encoder and motor retrieval",
            study="Fixed secondary reference on the 48 paired confirmation goals; model and data identical to original tests.")
        evaluate(selected,REPORT/"confirmation",build)
        return
    env=DeltaXY("state","full")
    try:
        for split in spec["cohorts"]:
            dest=REPORT/f"{split}.json"
            if dest.exists():continue
            items=rows(split)
            results=[]
            for row in items:
                for cond in spec["conditions"]:
                    support=wrong_context(items,row) if cond=="wrong" else row
                    k=0 if cond=="none" else 2
                    student.reset(support["state"][:k],support["action"][:k])
                    episode=score_episode(env,row,student.act,split,cond)
                    episode["anchor_error_cm"]=float(100*np.linalg.norm(student.anchor-(row["goal_xy"]-CENTER)))
                    results.append(episode)
            by={c:[r for r in results if r["condition"]==c] for c in spec["conditions"]}
            totals={c:dict(**summarize(group),mean_anchor_error_cm=float(np.mean([r["anchor_error_cm"] for r in group])))
                    for c,group in by.items()}
            write(dest,dict(summary=totals,rows=results,context_sha256=digest,motor_data_sha256=spec["motor_data_sha256"]))
            print(split,totals,flush=True)
    finally:env.close()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirmation",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(1)
    run(args.confirmation)

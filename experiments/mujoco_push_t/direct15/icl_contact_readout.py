"""Parametric contact-position readout on a frozen neural ICL motor transformer."""
import argparse
import hashlib
import json
import sys

if len(sys.argv)>1 and sys.argv[1] in ("dev","test","confirm"):
    from camera_runtime import use_collector_runtime
    use_collector_runtime()
import numpy as np
import torch

from direct15 import icl_chunk_train as clean
from benchmark import write
from direct15.icl_chunk_policy import Actor,DELTA,MODES,PAST,SUPPORT,UNIT,world_np
from direct15.icl_data import FROZEN_SHA
from direct15.icl_motor_refit import OUT as MOTOR
from direct15.icl_transition import summarize
from state_student import save


PARENT=MOTOR/"step-1500.pt"
OUT=MOTOR.parent/"context-contact-readout"
SCALE=.08
RIDGE=.005


def network_features(model,history,old,previous,anchor):
    h,scene=model.motor_features(history,old,previous,anchor)
    gate,scores,commands,_=model.motor_heads(h,scene)
    indices=torch.arange(len(h),device=h.device)
    mode=(gate.sigmoid()>=.65).long()
    choice=scores[indices,mode].argmax(-1)
    command=commands[indices,mode,choice,0]
    features=torch.cat((torch.ones_like(gate[:,None]),h,scene,command[:,:2]),dim=-1)
    return features,choice,command


@torch.inference_mode()
def fit(device):
    if (OUT/"step-1.pt").exists():return
    digest=hashlib.sha256(PARENT.read_bytes()).hexdigest()
    model=clean.load(PARENT).to(device)
    d=clean.Dataset(4)
    enc,_=clean.cached_context(model,d,OUT/"training-context.npz",digest,device)
    # The two supports are different rollouts and exclude the query trajectory.
    other=np.stack((np.roll(enc,-1,axis=1),np.roll(enc,-2,axis=1)),axis=2)
    weights=np.exp(other[...,2:]-other[...,2:].max(axis=2,keepdims=True))
    anchors=(weights*other[...,:2]).sum(2)/weights.sum(2)
    indices=np.argwhere(d.a[...,2]<0)
    size=1+192+6+2
    gram=np.zeros((MODES+1,size,size),np.float64)
    xy=np.zeros((MODES+1,size,2),np.float64)
    counts=np.zeros(MODES+1,dtype=int)
    for offset in range(0,len(indices),384):
        g,e,t=indices[offset:offset+384].T
        lag=t[:,None]-PAST
        prev=d.a[g[:,None],e[:,None],(lag-1).clip(0)].copy()
        prev[lag<1]=0.
        s=d.s[g,e,t]
        args=(d.s[g[:,None],e[:,None],lag.clip(0)],d.s[g[:,None],e[:,None],(lag-1).clip(0)],prev,anchors[g,e])
        z,choice,_=network_features(model,*(torch.as_tensor(v,device=device) for v in args))
        X=z.cpu().numpy().astype(np.float64)
        y=clean.frame((s[:,7:9]+DELTA*d.a[g,e,t,:2])/SCALE,s[:,5:7]).astype(np.float64)
        weight=1.+(np.linalg.norm(anchors[g,e]-s[:,3:5],axis=1)<.04)
        which=choice.cpu().numpy()
        for m in range(MODES+1):
            mask=np.ones(len(t),dtype=bool) if m==MODES else which==m
            if not mask.any():continue
            x=X[mask]
            xt=x.T*weight[mask]
            gram[m]+=xt@x
            xy[m]+=xt@y[mask]
            counts[m]+=int(mask.sum())
    output=np.empty((MODES+1,size,2),np.float32)
    for m in reversed(range(MODES+1)):
        if counts[m]<256:
            output[m]=output[-1]
            continue
        penalty=RIDGE*np.maximum(gram[m].diagonal(),1.)
        penalty[0]=1e-8
        output[m]=np.linalg.solve(gram[m]+np.diag(penalty),xy[m])
    if not np.isfinite(output).all():raise ValueError("Invalid fitted parameters")
    save(OUT/"step-1.pt",dict(weights=torch.from_numpy(output),parent=digest,source=FROZEN_SHA))
    write(OUT/"fit.json",dict(parent=digest,teacher=FROZEN_SHA,press_examples=len(indices),mode_counts=counts[:-1].tolist(),
                             trainable_coefficients=int(output[:-1].size),episodes=int(np.prod(d.s.shape[:2]))))


class ContactActor(Actor):
    def predict_targets(self,state,n):
        if n!=1:raise ValueError("The contact readout operates at every observed tick")
        features,choice,action=network_features(self.model,*self.motor_inputs())
        command=action[0].numpy()
        direct=UNIT*world_np(command[:2],state[5:7])
        if command[2]<=0.:
            body_target=(features[0]@self.model.contact_weights[choice[0]]).numpy()*SCALE
            target_delta=world_np(body_target,state[5:7])-state[7:9]
            direct=.5*(direct+target_delta)
        return (state[:2]+direct)[None],command[2:3]


def load_model():
    ck=torch.load(OUT/"step-1.pt",map_location="cpu",weights_only=True)
    if ck["source"]!=FROZEN_SHA or ck["parent"]!=hashlib.sha256(PARENT.read_bytes()).hexdigest():
        raise ValueError("Readout source or parent changed")
    model=clean.load(PARENT)
    model.register_buffer("contact_weights",ck["weights"])
    return model,hashlib.sha256((OUT/"step-1.pt").read_bytes()).hexdigest()


def evaluate(split):
    model,sha=load_model()
    conditions=("correct",) if split=="validation" else ("correct","wrong","none")
    report=clean.score(model,clean.rows(split),split,conditions,1,ContactActor)
    summary={c:summarize([r for r in report if r["condition"]==c]) for c in conditions}
    name="development-1" if split=="validation" else split
    write(OUT/f"{name}.json",dict(rows=report,summary=summary,sha256=sha))
    print(split,summary,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("register","train","dev","test","confirm"))
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--chunk",type=int,default=1)
    p.add_argument("--step",type=int,choices=(1,))
    args=p.parse_args();torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True,parents=True)
    if args.mode=="register":
        design=dict(parent=hashlib.sha256(PARENT.read_bytes()).hexdigest(),source=FROZEN_SHA,episode_count=1080,
            input="Frozen transformer hidden state, demo-derived destination, pose and predicted command. No stored examples at deployment.",
            target="Current teacher-commanded tip target in the T's frame, fitted on low commands; per-mode ridge with a pooled fallback.",
            weighting="Double weight under 4 cm from the demo-inferred target; diagonal ridge 0.005.",
            execution="One command per observed tick. For a predicted press, average direct displacement and measured-tip displacement to the predicted contact position.",
            evaluation="One fixed model, original validation and both original paired test sets. No simulator lookahead.")
        path=OUT/"protocol.json"
        if path.exists() and json.loads(path.read_text())!=design:raise ValueError("Contact readout experiment changed")
        write(path,design)
    elif args.mode=="train":fit(args.device)
    elif args.mode=="dev":evaluate("validation")
    elif args.mode=="confirm":
        from direct15.icl_confirmation import evaluate as paired
        model,sha=load_model()
        def build(src,k):
            return ContactActor(model,src["state"][:k,SUPPORT],src["action"][:k,SUPPORT],1)
        selection=dict(path=str(OUT/"step-1.pt"),sha256=sha,parent_sha256=hashlib.sha256(PARENT.read_bytes()).hexdigest(),
                       teacher_sha256=FROZEN_SHA,commit=1,study="Single fixed parametric contact readout, secondary paired confirmation.")
        paired(selection,OUT/"confirmation",build)
    else:
        for split in ("test-in","test-q4"):evaluate(split)

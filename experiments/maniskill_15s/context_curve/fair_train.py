"""One training recipe for every teacher. The RGB input projection is the only architectural change."""
import argparse
import hashlib
import math
import time

import numpy as np
import torch
from torch import nn

from fair_design import (CLIP_TIMES, STATE_15S, JIMMY_15S, OUT, TICKS, WAYPOINTS, all_groups, curves, data_file,
                         designs, queries)
from model_training import BATCH, QUERIES, UPDATES, CameraEncoder, IndependentQueries, save_weights
from protocol import EPISODES, IMAGE_SIZE, STEPS, group_file, hidden, write_json


def directory(source, seed):
    return OUT/"models"/source/f"seed-{seed}"


def provenance(source, seed):
    if source != JIMMY_15S:
        return {}
    from jimmy_15s_teacher import pinned
    return dict(teacher_sha256=pinned()["sha256"], source=source, seed=seed)


def check_provenance(ck, source, seed):
    if any(ck.get(key) != value for key, value in provenance(source, seed).items()):
        raise ValueError(f"Wrong teacher or training seed for {source} seed {seed}")


def student_state(obs, camera):
    return obs[..., :21] if camera else hidden(obs)


def features(x, rgb):
    return torch.cat((x,rgb.float()/255),-1) if rgb is not None else x


class PairedBank:
    def __init__(self, source, split):
        gs = [g for g in all_groups() if g.split==split]
        self.count = len(gs)
        self.curves = curves(gs[0])
        self.camera = source=="camera"
        self.tensors = {}
        dev = torch.device("cuda")
        if source in STATE_15S:
            from jimmy_15s_teacher import pinned
            expected_teacher = pinned(source)["sha256"]
        for i, g in enumerate(gs):
            with np.load(queries(source,g)) as d, np.load(data_file("clips",source,g)) as s, np.load(designs(g)) as design:
                if source in STATE_15S and any(str(bank["teacher_sha256"]) != expected_teacher for bank in (d, s)):
                    raise ValueError(f"Run B teacher fingerprint mismatch at {g.key}")
                qx, qa, sx, sa = d["obs"], d["action"], s["obs"], s["action"]
                if not np.array_equal(d["seed"],g.seed+np.arange(EPISODES)) or not np.array_equal(s["seed"], design["support_seed"]):
                    raise ValueError(f"Start IDs differ in {g.key}")
                # Restored archive states and GPU zero-time state agree up to quaternion sign.
                with np.load(group_file("starts",g)) as starts:
                    for arr,ref in ((qx[:,0],starts["obs"]), (sx[:,0],design["s_obs"])):
                        ids = [*range(17),*range(21,27)]
                        if np.max(np.abs(arr[:,ids]-ref[:,ids]))>5e-4:
                            raise ValueError(f"Unmatched physical start at {g.key}")
                        for sl in (slice(17,21),slice(27,31)):
                            if np.max(np.abs(np.abs((arr[:,sl]*ref[:,sl]).sum(-1))-1))>5e-4:
                                raise ValueError(f"Unmatched start orientation at {g.key}")
                if qx.shape!=(EPISODES,STEPS,31) or sx.shape!=(self.curves*WAYPOINTS,len(CLIP_TIMES),31):
                    raise ValueError(f"Unmatched action or episode budget at {g.key}")
                if not (np.allclose(qx[...,21:23],g.xy,atol=2e-5) and np.allclose(sx[...,21:23],g.xy,atol=2e-5)):
                    raise ValueError(f"Teacher target mismatch at {g.key}")
                arrs = dict(qx=student_state(qx,self.camera),qa=qa,sx=student_state(sx,self.camera),sa=sa)
                if self.camera:
                    arrs.update(qrgb=d["rgb"],srgb=s["rgb"])
                for key,v in arrs.items():
                    if key[0]=="s":
                        v=v.reshape(self.curves,WAYPOINTS,*v.shape[1:])
                    tensor = torch.from_numpy(np.ascontiguousarray(v))
                    if i==0:
                        self.tensors[key] = torch.empty((len(gs),*v.shape),device=dev,dtype=tensor.dtype)
                    self.tensors[key][i].copy_(tensor)

    def stats(self):
        sd, mu = torch.std_mean(self.tensors["qx"],dim=(0,1,2),unbiased=False)
        sd = torch.where(sd<.01,1.,sd)
        if self.camera:
            mu = torch.cat((mu,mu.new_zeros(3*IMAGE_SIZE**2)))
            sd = torch.cat((sd,sd.new_ones(3*IMAGE_SIZE**2)))
        return mu, sd

    def sample(self, generator, k, batch=BATCH, queries_per=QUERIES):
        def rand(high, shape):
            return torch.randint(high,shape,device="cuda",generator=generator)
        g = rand(self.count,(batch,))
        c = rand(self.curves,(batch,))
        qidx = (g[:,None], rand(EPISODES,(batch,queries_per)),rand(STEPS,(batch,queries_per)))
        sidx = (g[:,None], c[:,None],torch.arange(k,device="cuda")[None,:])
        bank = self.tensors
        q = features(bank["qx"][qidx],bank["qrgb"][qidx] if self.camera else None)
        s = features(bank["sx"][sidx],bank["srgb"][sidx] if self.camera else None).flatten(1,2)
        return s, bank["sa"][sidx].flatten(1,2), q, bank["qa"][qidx]


def make_model(source, mean, scale):
    # Build the same GPT and action parameters, in the same RNG order, even when the camera encoder differs.
    model = IndependentQueries(torch.zeros(28),torch.ones(28))
    if source=="camera":
        model.state_encoder=CameraEncoder(model.backbone.config.n_embd)
    model.mean,model.scale = mean,scale
    return model


def shared_hash(model):
    digest=hashlib.sha256()
    for key,p in model.named_parameters():
        if not key.startswith("state_encoder."):
            digest.update(key.encode())
            digest.update(p.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


@torch.inference_mode()
def parity(model, data):
    gen=torch.Generator(device="cuda").manual_seed(60517)
    s,a,q,_ = data.sample(gen,1,2,2)
    packed = model.multi(s,a,q).clamp(-1,1)
    cache = model.context(s,a)
    live = torch.stack([model.online(cache,x) for x in q.unbind(1)],1)
    err=(live-packed).abs().max().item()
    if err>1e-4:
        raise RuntimeError(f"Offline and closed-loop actions disagree {err:.5g}")
    return err


@torch.inference_mode()
def validate(model, data):
    gen=torch.Generator(device="cuda").manual_seed(72016)
    loss=[]
    with torch.autocast("cuda",dtype=torch.bfloat16):
        for k in range(21):
            s,a,q,y=data.sample(gen,k)
            loss.append((model.multi(s,a,q).float()-y).square().mean())
    return torch.stack(loss).mean().item()


def train(source,seed):
    out=directory(source,seed)
    origin=provenance(source, seed)
    out.mkdir(parents=True,exist_ok=True)
    training,val=PairedBank(source,"train"),PairedBank(source,"val")
    torch.manual_seed(seed)
    model=make_model(source,*training.stats())
    init=shared_hash(model)
    model=model.cuda()
    err=parity(model,val)
    opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=0,fused=True)
    gen=torch.Generator(device="cuda").manual_seed(seed+900)
    rng=np.random.default_rng(seed+801)
    doses=np.concatenate([rng.permutation(21) for _ in range((UPDATES+20)//21)])[:UPDATES]
    start=0
    if (out/"resume.pt").is_file():
        ck=torch.load(out/"resume.pt",weights_only=True,map_location="cuda")
        check_provenance(ck, source, seed)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        gen.set_state(ck["generator"].cpu())
        start=ck["step"]
        del ck
    write_json(out/"config.json",dict(source=source,seed=seed,updates=UPDATES,prompts_per_update=BATCH,
        query_labels_per_prompt=QUERIES,training_goals=training.count,training_curves_per_goal=training.curves,
        support_clips=training.count*training.curves*WAYPOINTS,ticks_per_clip=TICKS,clip_frames=CLIP_TIMES.tolist(),
        training_query_episodes=training.count*EPISODES,query_steps=STEPS,transformer_layers=12,width=256,heads=8,
        context_order="nested far-to-near",context_doses="balanced permuted blocks of integers 0 to 20",
        schedule_sha256=hashlib.sha256(doses.tobytes()).hexdigest(),shared_initialization_sha256=init,
        packed_vs_online_max_abs=err,checkpoint="final fixed update",loss="native seven-joint action MSE",
        optimizer="AdamW, no weight decay, 600-update linear warmup and cosine to 1e-5",student_encoder=
        "21 robot fields and goal-hidden 64x64 RGB CNN" if source=="camera" else "28 goal-hidden numerical fields"))
    score=None
    then=time.monotonic()
    for step in range(start+1,UPDATES+1):
        s,a,q,y=training.sample(gen,int(doses[step-1]))
        cosine=.1+.9*(1+math.cos(math.pi*max(0,step-600)/(UPDATES-600)))/2
        opt.param_groups[0]["lr"]=1e-4*min(1.,step/600)*cosine
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            loss=(model.multi(s,a,q).float()-y).square().mean()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        if step%50==0 or step==1:
            rate=(step-start)/(time.monotonic()-then)
            write_json(out/"progress.json",dict(step=step,total=UPDATES,updates_per_second=rate,
                       seconds_left=(UPDATES-step)/rate,loss=loss.item(),updated=time.time()))
        if step%1000==0:
            score=validate(model,val)
            with (out/"validation.csv").open("a") as f:
                print(f"{step},{score:.8g}",file=f)
            print(step,score,flush=True)
        if step%250==0:
            save_weights(out/"resume.pt",dict(step=step,model=model.state_dict(),optimizer=opt.state_dict(),
                                               generator=gen.get_state(),**origin))
    if score is None:
        score=validate(model,val)
    save_weights(out/"final.pt",dict(step=UPDATES,model=model.state_dict(),validation_mse=score,**origin))


def load_model(source,seed):
    ck=torch.load(directory(source,seed)/"final.pt",map_location="cpu",weights_only=True)
    check_provenance(ck, source, seed)
    if ck["step"]!=UPDATES:
        raise ValueError("Unmatched training budget")
    state=ck["model"]
    model=make_model(source,state["mean"],state["scale"])
    model.load_state_dict(state)
    return model.cuda().eval()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("source")
    p.add_argument("seed",type=int)
    args=p.parse_args()
    torch.set_num_threads(1)
    train(args.source,args.seed)

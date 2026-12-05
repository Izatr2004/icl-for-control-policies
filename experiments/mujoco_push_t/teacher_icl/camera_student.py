"""Train a hidden-goal visual ICL student on one frozen teacher's executed actions."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from data import ROOT, episode_seed, group_path, groups
from icl_model import Learner


TICKS = np.linspace(0, 149, 25, dtype=int)
HISTORY = 4
IMAGE_DIM = 24*24*3
WIDTH = 64
PILOT_SEED = 8241
MATCHED_SEED = 1421
CONDITIONS = ("correct", "wrong", "none", "one-correct")


def support_count(condition):
    return {"correct":2,"wrong":2,"none":0,"one-correct":1}[condition]


def atomic_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def pixels(rgb):
    if rgb.shape[-3:] != (96, 96, 3) or rgb.dtype != np.uint8:
        raise ValueError("Expected raw 96×96 RGB")
    # Fixed area pooling; every pixel location and color channel is treated alike.
    cells = rgb.reshape(*rgb.shape[:-3], 24, 4, 24, 4, 3)
    sums = cells.sum(axis=(-4, -2), dtype=np.uint16)
    return ((sums + 8) // 16).astype(np.uint8).reshape(*rgb.shape[:-3], IMAGE_DIM)


def load_groups(teacher, split, per_quadrant):
    result = []
    for q, j in groups(split):
        if j >= per_quadrant:
            continue
        path = group_path(teacher, split, q, j)
        with np.load(path) as d:
            expected = [episode_seed(split, q, j, n) for n in range(3)]
            np.testing.assert_array_equal(expected, d["seeds"])
            item = dict(q=q, index=j, pix=pixels(d["rgb"]), pro=d["proprio"],
                        a=d["action"], seeds=expected, teacher_digest=str(d["checkpoint_sha256"]))
            # Stored simulator overlap is used only to sample pre-success query times.
            successes = d["overlap"] >= .90
            item["first"] = np.where(successes.any(axis=-1), successes.argmax(axis=-1), 149)
            if item["pix"].shape != (3, 150, IMAGE_DIM) or item["pro"].shape != (3, 150, 16):
                raise ValueError(f"Unexpected sensor shape in {path}")
            if item["a"].shape != (3, 150, 3):
                raise ValueError(f"Unexpected action shape in {path}")
            result.append(item)
    if not result or len({item["teacher_digest"] for item in result}) != 1:
        raise ValueError("Empty cohort or mixed frozen teachers")
    return result


class VisualStudent(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual = nn.Sequential(nn.Linear(IMAGE_DIM, WIDTH), nn.GELU(), nn.Linear(WIDTH, 48))
        self.icl = Learner(48+16, 3, width=WIDTH, layers=2, heads=4)
        for key, width in (("pix", IMAGE_DIM), ("pro", 16)):
            self.register_buffer(key+"_mean", torch.zeros(width))
            self.register_buffer(key+"_scale", torch.ones(width))
        self.register_buffer("center_xy", torch.tensor([.44, 0.]))
        self.register_buffer("half_range", torch.tensor([.30, .40]))

    def fit_normalization(self, training):
        for key in ("pix", "pro"):
            width = training[0][key].shape[-1]
            sums = np.zeros(width)
            squares = np.zeros(width)
            rows = 0
            for group in training:
                v = group[key].reshape(-1, width).astype(np.float32)
                sums += v.sum(axis=0, dtype=np.float64)
                squares += (v*v).sum(axis=0, dtype=np.float64)
                rows += len(v)
            mean = sums/rows
            std = np.sqrt(np.maximum(0., squares/rows-mean*mean))
            getattr(self,key+"_mean").copy_(torch.as_tensor(mean, dtype=torch.float32))
            getattr(self,key+"_scale").copy_(torch.as_tensor(np.maximum(std, 4 if key=="pix" else .02), dtype=torch.float32))

    def encode(self, pix, pro):
        image = self.visual((pix.float()-self.pix_mean)/self.pix_scale)
        return torch.cat([image, (pro-self.pro_mean)/self.pro_scale], dim=-1)

    def xy(self, output, query_pro):
        tip = (query_pro[..., 12:14]-self.center_xy)/self.half_range
        return tip + output[..., :2]

    def action(self, output, query_pro):
        xy = self.xy(output, query_pro).clamp(-1., 1.)
        lift = torch.where(output[..., 2:3]>0., 1., -1.)
        return torch.cat((xy, lift), dim=-1)


def partner(items, group):
    candidates = sorted([x for x in items if x["q"] == group["q"]], key=lambda x:x["index"])
    if len(candidates) < 2:
        raise ValueError("Wrong-goal controls require at least two goals in each quadrant")
    pos = next(i for i,x in enumerate(candidates) if x["index"] == group["index"])
    return candidates[(pos + 1) % len(candidates)]


def support(group, k=2, order=(0,1,2)):
    ids = np.asarray(order[:k],dtype=int)
    return tuple(group[key][ids[:,None],TICKS].reshape(-1,group[key].shape[-1]) for key in ("pix","pro","a"))


def example(query, context, tick, k, order=(0,1,2)):
    pix, pro, action = support(context, k, order)
    query_id = order[2]
    past = np.arange(tick-HISTORY, tick)
    hist = np.maximum(0,past)
    ha = query["a"][query_id,hist].copy()
    ha[past < 0] = 0
    return (np.concatenate((pix,query["pix"][query_id,hist])),
            np.concatenate((pro,query["pro"][query_id,hist])),
            np.concatenate((action,ha)), query["pix"][query_id,tick],query["pro"][query_id,tick],query["a"][query_id,tick])


def draw(items, rng, batch, k):
    ids = rng.integers(len(items),size=batch)
    order = rng.random((batch,3)).argsort(axis=1)
    first = np.array([items[i]["first"][roles[2]] for i,roles in zip(ids,order)])
    ticks = rng.integers(0,150,size=batch)
    ticks = np.where(rng.random(batch)<.65,(rng.random(batch)*(first+1)).astype(int),ticks)
    return [example(items[i],items[i],tick,k,roles) for i,tick,roles in zip(ids,ticks,order)]


def tensors(rows, device):
    return [torch.from_numpy(np.stack(col)).to(device) for col in zip(*rows)]


def forward(student, rows, device):
    pix, pro, action, qpix, qpro, y = tensors(rows, device)
    output = student.icl(student.encode(pix,pro), action, student.encode(qpix,qpro))
    return output, qpro, y


def objective(student, rows, device):
    out, pro, y = forward(student,rows,device)
    return (F.mse_loss(student.xy(out,pro),y[:,:2])
            + .15*F.binary_cross_entropy_with_logits(out[:,2],(y[:,2]>0).float()))


@torch.inference_mode()
def errors(student, items, device):
    totals = {}
    student.eval()
    ticks = tuple(range(0,150,5))
    for condition in CONDITIONS:
        xyerr = 0.
        liftwrong = 0.
        for g in items:
            source = partner(items, g) if condition == "wrong" else g
            for i in range(0,len(ticks),10):
                selected = ticks[i:i+10]
                rows = [example(g,source,t,support_count(condition)) for t in selected]
                output,qpro,y = forward(student,rows,device)
                pred = student.action(output, qpro)
                xyerr += (pred[:, :2]-y[:, :2]).square().sum().item()
                liftwrong += ((pred[:, 2]>0) != (y[:, 2]>0)).sum().item()
        n = len(items)*len(ticks)
        totals[condition] = dict(query_ticks=n, xy_mse=xyerr/(2*n), lift_error=liftwrong/n,
                                 action_mse=(xyerr+4*liftwrong)/(3*n))
    return totals


def train(args):
    assert args.train_per_quadrant >= 1 and args.val_per_quadrant >= 2
    folder = args.output
    folder.mkdir(parents=True, exist_ok=True)
    train_groups = load_groups(args.teacher, "train", args.train_per_quadrant)
    validation = load_groups(args.teacher, "validation", args.val_per_quadrant)
    digest = train_groups[0]["teacher_digest"]
    if any(x["teacher_digest"] != digest for x in validation):
        raise ValueError("Validation teacher mismatch")
    seed = MATCHED_SEED if args.selection == "rollout" else PILOT_SEED
    design = dict(teacher=args.teacher,checkpoint_sha256=digest,seed=seed,
                  train_groups=[[g["q"],g["index"]] for g in train_groups],
                  validation_groups=[[g["q"],g["index"]] for g in validation],
                  support_ticks=TICKS.tolist(), history=HISTORY, steps=args.steps,
                  selection=args.selection,
                  batch=args.batch,student_input=["target-hidden RGB","16 robot proprioceptive channels"],
                  output="normalized absolute XY and lift", width=WIDTH,layers=2,heads=4)
    if args.selection == "rollout":
        design["minibatch_pairing"] = "Same goals, disjoint episode roles, support sizes, ticks, and minibatch order as paired-state matched 2x64"
        design["validation_minibatch_seed"] = 1901
    path = folder/"design.json"
    if path.exists() and json.loads(path.read_text()) != design:
        raise RuntimeError("Output already belongs to another training design")
    atomic_json(path,design)
    if (folder/"trained.json").exists():
        return
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device(args.device)
    model = VisualStudent()
    model.fit_normalization(train_groups)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=.01)
    best = float("inf")
    history = []
    resume = folder/"resume.pt"
    start = 0
    devices = []
    if resume.exists():
        ck = torch.load(resume,map_location=device,weights_only=False)
        if ck["design"] != design:
            raise RuntimeError("Resumable visual optimizer belongs to a different design")
        start = ck["step"]
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        rng.bit_generator.state = ck["numpy_rng"]
        best, history, devices = ck["best"], ck["history"], ck["devices"]
    stop = min(start+args.chunk,args.steps) if args.chunk else args.steps
    interval = max(1, args.steps // 4)
    for step in range(start+1, stop+1):
        model.train()
        k = int(rng.choice([0,1,2],p=[.1,.15,.75]))
        rows = draw(train_groups,rng,args.batch,k)
        loss = objective(model, rows, device)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        if step % interval == 0 or step == args.steps:
            scores = errors(model,validation,device)
            validation_rng=np.random.default_rng(1901)
            with torch.inference_mode():
                val_loss=float(np.mean([objective(model,draw(validation,validation_rng,args.batch,2),device).item()
                                        for _ in range(12)]))
            history.append(dict(step=step, validation=scores,validation_loss=val_loss))
            tmp = folder/"saving.pt"
            torch.save(dict(model=model.state_dict(),step=step,teacher=args.teacher,validation_loss=val_loss,
                            teacher_sha256=digest), tmp)
            if args.selection == "rollout":
                tmp.replace(folder/f"candidate-{step}.pt")
            elif scores["correct"]["action_mse"] < best:
                best = scores["correct"]["action_mse"]
                tmp.replace(folder/"selected.pt")
            else:
                tmp.unlink()
            atomic_json(folder/"validation.json",dict(checkpoints=history))
            print("step",step,"validation",scores,flush=True)
        if step % interval == 0 or step == stop:
            devices.append(dict(through_step=step,device=str(device)))
            temp_resume = folder/"resume-saving.pt"
            torch.save(dict(design=design,step=step,model=model.state_dict(),optimizer=opt.state_dict(),
                            numpy_rng=rng.bit_generator.state,best=best,history=history,devices=devices),temp_resume)
            temp_resume.replace(resume)
    if stop < args.steps:
        return
    if args.selection == "action-error":
        checkpoint_hash = hashlib.sha256((folder/"selected.pt").read_bytes()).hexdigest()
        atomic_json(folder/"complete.json",dict(steps=args.steps,criterion="lowest correct-context validation action MSE",
                                             checkpoint_sha256=checkpoint_hash))
    atomic_json(folder/"trained.json",dict(steps=args.steps,selection=args.selection,optimizer_devices=devices))


def load_student(folder, device="cpu"):
    done = json.loads((folder/"complete.json").read_text())
    path = folder/"selected.pt"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != done["checkpoint_sha256"]:
        raise RuntimeError("Frozen student weight digest changed")
    ck = torch.load(path,map_location=device,weights_only=True)
    model = VisualStudent().to(device).eval()
    model.load_state_dict(ck["model"])
    return model, ck, digest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("teacher",choices=("camera-ppo","camera-bc"))
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--train-per-quadrant",type=int,default=2)
    p.add_argument("--val-per-quadrant",type=int,default=2)
    p.add_argument("--steps",type=int,default=500)
    p.add_argument("--batch",type=int,default=16)
    p.add_argument("--selection",choices=("action-error","rollout"),default="action-error")
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--chunk",type=int,default=0,help="checkpoint and release the compute slot after this many optimizer updates")
    args = p.parse_args()
    if min(args.steps,args.batch)<1: p.error("Training steps and batch must be positive")
    torch.set_num_threads(1)
    train(args)

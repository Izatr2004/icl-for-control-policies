"""Paired development-only swap between stock evaluation and training optics."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from benchmark import write
from motor_bc import BASE, score_checkpoint

OUT = BASE / "camera-optics-development"


def select():
    frozen = OUT/"source.json"
    if frozen.exists():
        return json.loads(frozen.read_text())
    # At least 64 training demonstrations and all twelve closed-loop public results.
    # Prefer the largest completed checkpoint, with the parking-aware policy first.
    candidates=[]
    for k,name in enumerate(("bc-camera-rest","bc-camera","bc-camera-diffusion")):
        for path in (BASE/name).glob("q*/development-*.json"):
            n=int(path.parent.name[1:])
            d=json.loads(path.read_text())
            if d["n"] == 12 and d["finished"] < 9 and n >= 16:
                candidates.append((n,-k,int(path.stem.split("-")[-1]),str(path)))
    if not candidates:
        return None
    _,_,step,path=max(candidates)
    stock=Path(path)
    data=json.loads(stock.read_text())
    result=dict(stock=path, checkpoint=str(stock.parent/f"step-{step}.pt"), sha256=data["sha256"],
                protocol="Same checkpoint, seed, device and dynamics. Change only reflections/shadows/MSAA.")
    write(frozen,result)
    return result


def pending(source):
    rows=json.loads(Path(source["stock"]).read_text())["rows"]
    fast=OUT/"training-optics.json"
    done={r["seed"] for r in json.loads(fast.read_text())["rows"]} if fast.exists() else set()
    return [r for r in rows if r["seed"] not in done]


def score(source,block):
    backend=os.environ["ICL_BC_RENDERER"]
    allowed={r["seed"] for r in pending(source) if r["renderer"]==backend}
    if allowed:
        score_checkpoint(Path(source["checkpoint"]),OUT/"training-optics.json","camera",block=block,
                         fast_optics=True,allowed=allowed)


def summarize(source):
    stock=json.loads(Path(source["stock"]).read_text())
    fast=json.loads((OUT/"training-optics.json").read_text())
    f={r["seed"]:r for r in fast["rows"]}
    if stock["sha256"]!=fast["sha256"] or len(f)!=12:
        raise ValueError("Need both complete matched pilots")
    rows=[]
    for r in stock["rows"]:
        s=f[r["seed"]]
        if r["renderer"]!=s["renderer"]:
            raise ValueError("Device mismatch in paired optics comparison")
        rows.append(dict(seed=r["seed"],renderer=r["renderer"],stock_finished=r["finished"],
                         fast_finished=s["finished"],peak_delta_fast_minus_stock=s["peak"]-r["peak"]))
    write(OUT/"comparison.json",dict(source=source,stock_finishes=stock["finished"],fast_finishes=fast["finished"],
         mean_peak_delta_fast_minus_stock=float(np.mean([r["peak_delta_fast_minus_stock"] for r in rows])),rows=rows))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("next","score","summarize"));p.add_argument("--block",type=int,default=2)
    a=p.parse_args()
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    source=select()
    if a.stage=="next":
        if source is None:
            print("wait")
        else:
            remains=pending(source)
            print(("software" if remains[0]["renderer"]=="Mesa software EGL" else remains[0]["renderer"].split()[-1]) if remains else "done")
    elif a.stage=="score":
        score(source,a.block)
    else:
        summarize(source)

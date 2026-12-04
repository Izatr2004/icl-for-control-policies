"""Supervised short-horizon action chunks with a brief proprioceptive history."""
import argparse
from collections import deque
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader

from demos import ROOT,SPLITS
from env import CENTER, TARGET_YAW
from train import BC

LAGS = np.array([12,4,0])
CHUNK = 8
EXECUTE = 4


def features(proprio, goal, state=None):
    tip = proprio[...,12:15]
    target = CENTER.astype(np.float32)+goal/5
    pieces = [proprio,goal,target-tip[...,:2]]
    if state is not None:
        xy = state[...,14:16]
        w,x,y,z = np.moveaxis(state[...,17:21],-1,0)
        yaw = np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
        theta = TARGET_YAW-yaw
        offset = tip[...,:2]-xy
        c,s = np.cos(yaw),np.sin(yaw)
        local = np.stack((c*offset[...,0]+s*offset[...,1],-s*offset[...,0]+c*offset[...,1]),axis=-1)
        pieces.extend((state,target-xy,offset,local,np.stack((np.sin(theta),np.cos(theta)),axis=-1)))
    return np.concatenate(pieces,axis=-1).astype(np.float32)


class ChunkBC(BC):
    def __init__(self,width,camera):
        super().__init__(width,camera)
        self.actor[-2]=nn.Linear(256,CHUNK*7)
        self.reset()

    def reset(self):
        self.history=deque(maxlen=int(LAGS.max())+1)
        self.remaining=deque()

    @torch.inference_mode()
    def next_action(self,obs,env):
        if isinstance(obs,dict):
            vec=features(obs["proprio"],obs["goal"])
        else:
            vec=features(env.proprio(),obs[-2:],obs[:-2])
        if not self.history:
            self.history.extend([vec]*int(LAGS.max()))
        self.history.append(vec)
        if not self.remaining:
            inputs=np.concatenate([self.history[-1-int(k)] for k in LAGS])
            rgb=obs["rgb"][None] if isinstance(obs,dict) else np.empty((1,0),np.uint8)
            cmds=self(torch.from_numpy(inputs[None]),torch.from_numpy(rgb)).numpy().reshape(CHUNK,7)
            self.remaining.extend(cmds[:EXECUTE])
        return self.remaining.popleft()


def get_data(split,mode):
    x,y,imgs=[],[],[]
    for path in sorted((ROOT/"data"/split).glob("q*-*.npz")):
        with np.load(path) as d:
            idx=d["indices"]
            proprio=d["proprio"]
            goal=np.broadcast_to(d["goal"],(len(proprio),2))
            vec=features(proprio,goal,d["state"] if mode=="state" else None)
            x.append(vec[np.maximum(0,idx[:,None]-LAGS)].reshape(len(idx),-1))
            commands=d["action"]
            y.append(commands[np.minimum(len(commands)-1,idx[:,None]+np.arange(CHUNK))].reshape(len(idx),-1))
            if mode=="camera":
                with np.load(ROOT/"rgb"/split/path.name) as im:
                    np.testing.assert_array_equal(idx,im["indices"])
                    imgs.append(im["rgb"])
    images=np.concatenate(imgs) if imgs else np.empty((sum(map(len,x)),0),np.uint8)
    return TensorDataset(*(torch.from_numpy(v) for v in (np.concatenate(x),images,np.concatenate(y))))


def train(mode):
    out=ROOT/("bc-chunk-"+mode)
    out.mkdir(exist_ok=True)
    if (out/"complete").exists():
        return
    while not (ROOT/"data"/"complete").exists() or (mode=="camera" and any(
        len(list((ROOT/"rgb"/split).glob("q*-*.npz"))) != 4*quota for split,(_,quota) in SPLITS.items()
    )):
        time.sleep(10)
    trainset=get_data("train",mode)
    valset=get_data("validation",mode)
    torch.manual_seed(540001)
    model=ChunkBC(trainset.tensors[0].shape[1], mode=="camera")
    model.mean.copy_(trainset.tensors[0].mean(0))
    model.scale.copy_(trainset.tensors[0].std(0,unbiased=False).clamp_min(.01))
    optim=torch.optim.AdamW(model.parameters(),lr=3e-4)
    loader=DataLoader(trainset,batch_size=128,shuffle=True)
    val=DataLoader(valset,batch_size=256)
    best=float("inf")
    print("training",mode,"samples",len(trainset),len(valset),flush=True)
    for epoch in range(1,31):
        model.train()
        for x,img,y in loader:
            optim.zero_grad()
            loss=nn.functional.mse_loss(model(x,img),y)
            loss.backward()
            optim.step()
        model.eval()
        with torch.inference_mode():
            err=sum(nn.functional.mse_loss(model(x,img),y).item()*len(x) for x,img,y in val)/len(valset)
        weights=dict(modality=mode,model=model.state_dict(),epoch=epoch,validation_mse=err)
        if err<best:
            best=err
            torch.save(weights,out/"full-best.tmp")
            (out/"full-best.tmp").replace(out/"full-best.pt")
        if epoch in (10,20,30):
            torch.save(weights,out/f"epoch-{epoch}.pt")
        print(epoch,"validation_mse",err,flush=True)
    (out/"complete").touch()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["state","camera"])
    train(p.parse_args().mode)

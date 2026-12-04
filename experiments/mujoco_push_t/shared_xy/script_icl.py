"""Original 50 Hz feedback-script ICL: hidden goal, same-goal support and disjoint query."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch
from torch.nn import functional as F
from icl_model import Learner

ROOT = Path('runs/mujoco-pusht/script-icl-15s')
# Every fourth state/action pair, including the last observed state and action.
SUPPORT = np.arange(749, -1, -4)[::-1].copy()


def groups(split, max_per_q=None):
    files=sorted((ROOT/'data'/split).glob('q*-*.npz'))
    if max_per_q:
        files=[p for p in files if int(p.stem.split('-')[1]) < max_per_q]
    if not files:
        raise ValueError(f'No groups in {split}')
    result=[]
    for p in files:
        with np.load(p) as d:
            assert len(set(d['seeds']))==3 and d['state'].shape==(3,750,41)
            result.append(dict(state=d['state'],action=d['action'],seeds=d['seeds'],
                               goal=d['goal_xy'],q=int(d['quadrant']),first=(d['overlap']>=.9).argmax(axis=1)))
    return result


def tensor(array, device):
    return torch.as_tensor(np.asarray(array),dtype=torch.float32,device=device)


def examples(data,rng,n,k,device,condition='correct'):
    states,actions,query,target=[],[],[],[]
    for _ in range(n):
        idx=int(rng.integers(len(data)))
        item=data[idx]
        order=rng.permutation(3)
        i=order[0]
        # Balance approach/manipulation and the often much longer post-success hold.
        first=int(item['first'][i])
        t=int(rng.integers(first+1)) if rng.random()<.75 else int(rng.integers(first,750))
        ctx=data[(idx+1)%len(data)] if condition=='wrong' else item
        ids=order[1:1+k]
        states.append(ctx['state'][ids][:,SUPPORT].reshape(-1,41))
        actions.append(ctx['action'][ids][:,SUPPORT].reshape(-1,7))
        query.append(item['state'][i,t])
        target.append(item['action'][i,t])
    return tuple(tensor(x,device) for x in (states,actions,query,target))


def save(obj,path):
    tmp=path.with_suffix('.tmp')
    torch.save(obj,tmp)
    tmp.replace(path)


def train(pilot):
    torch.manual_seed(72)
    rng=np.random.default_rng(72)
    device='cpu' if pilot else 'cuda'
    folder=ROOT/('pilot' if pilot else 'full')
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/'complete').exists(): return
    data=groups('train',2 if pilot else None)
    validation=groups('validation',2 if pilot else None)
    if not pilot:
        assert len(data)==240 and len(validation)==24
    obs=np.concatenate([d['state'].reshape(-1,41) for d in data])
    mean=tensor(obs.mean(axis=0,dtype=np.float64),device)
    scale=tensor(np.maximum(obs.std(axis=0,dtype=np.float64),.01),device)
    del obs
    model=Learner(41,7).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=1e-4)
    start=0
    best=float('inf')
    latest=folder/'latest.pt'
    if latest.exists():
        ck=torch.load(latest,map_location=device,weights_only=False)
        model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer'])
        start=ck['step'];best=ck['best'];rng.bit_generator.state=ck['rng']
    steps,batch,interval=(12,2,6) if pilot else (10000,8,250)
    print('goals',len(data),'validation',len(validation),'device',device,'max prompt tokens',2*2*len(SUPPORT)+1,flush=True)
    for step in range(start+1,steps+1):
        model.train()
        k=int(rng.choice([0,1,2],p=[.1,.25,.65]))
        x,a,q,y=examples(data,rng,batch,k,device)
        prediction=model((x-mean)/scale,a,(q-mean)/scale)
        loss=F.mse_loss(prediction,y)
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        if step%interval==0:
            model.eval()
            scores={}
            with torch.inference_mode():
                for cond in ('correct','wrong','none'):
                    vrng=np.random.default_rng(9001)
                    mse=[]
                    for _ in range(2 if pilot else 16):
                        x,a,q,y=examples(validation,vrng,batch,0 if cond=='none' else 2,device,cond)
                        mse.append(F.mse_loss(model((x-mean)/scale,a,(q-mean)/scale),y).item())
                    scores[cond]=float(np.mean(mse))
            print('step',step,'validation MSE',scores,flush=True)
            weights=dict(model=model.state_dict(),mean=mean,scale=scale,step=step)
            if scores['correct']<best:
                best=scores['correct'];save(weights,folder/'best.pt')
            save(dict(**weights,optimizer=opt.state_dict(),best=best,rng=rng.bit_generator.state),latest)
    (folder/'complete').touch()


@torch.inference_mode()
def rollout(pilot=False):
    # Use the trainer's torch/transformers and add CPU MuJoCo dependencies.
    sys.path.append(str(Path('.local/mujoco-oc/venv/lib/python3.11/site-packages').resolve()))
    from env import PushT
    device='cuda' if not pilot and torch.cuda.is_available() else 'cpu'
    folder=ROOT/('pilot' if pilot else 'full')
    ck=torch.load(folder/'best.pt',map_location=device,weights_only=True)
    model=Learner(41,7).to(device).eval()
    model.load_state_dict(ck['model'])
    env=PushT(goal_visible=False)
    try:
        for split in (('validation',) if pilot else ('test-in','test-q4')):
            data=groups(split)
            assert len(data)==(24 if pilot else 12)
            dest=folder/f'{split}-rollouts.json'
            rows=json.loads(dest.read_text())['rows'] if dest.exists() else []
            done={(r['group'],r['condition'],r['seed']) for r in rows}
            for j,d in enumerate(data):
                if pilot and any(prev['q']==d['q'] for prev in data[:j]):
                    continue
                env.quadrants=(d['q'],)
                # Wrong goal from the same quadrant, preserving coarse position information.
                wrong=next(g for g in data[j+1:]+data[:j] if g['q']==d['q'] and not np.array_equal(g['goal'],d['goal']))
                for condition in ('correct','wrong','none'):
                    source=wrong if condition=='wrong' else d
                    ctx=tensor(source['state'][:2,SUPPORT].reshape(1,-1,41),device)
                    act=tensor(source['action'][:2,SUPPORT].reshape(1,-1,7),device)
                    cache=None
                    if condition!='none':
                        tokens=torch.stack((model.state_encoder((ctx-ck['mean'])/ck['scale']),model.action_encoder(act)),dim=2).flatten(1,2)
                        cache=model.backbone(inputs_embeds=tokens,use_cache=True).past_key_values
                    for i in range(1 if pilot else 4):
                        seed=61000000 + d['q']*100000 + j*100+i
                        if (j,condition,seed) in done:continue
                        obs,_=env.reset(seed=seed,options={'goal_xy':d['goal']})
                        peak=0.
                        for t in range(750):
                            query=(tensor(obs,device).reshape(1,41)-ck['mean'])/ck['scale']
                            token=model.state_encoder(query).unsqueeze(1)
                            h=model.backbone(inputs_embeds=token,past_key_values=cache,use_cache=False).last_hidden_state
                            action=model.action_head(h[0,-1]).clamp(-1,1).cpu().numpy()
                            obs,_,term,trunc,info=env.step(action)
                            assert bool(term or trunc)==(t==749)
                            peak=max(peak,info['overlap'])
                        rows.append(dict(group=j,quadrant=d['q'],condition=condition,seed=seed,
                                         reached=peak>=.9,finished=bool(info['success']),peak=peak))
                        tmp=dest.with_suffix('.tmp')
                        tmp.write_text(json.dumps(dict(checkpoint_step=ck['step'],rows=rows),indent=2))
                        tmp.replace(dest)
    finally:
        env.close()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=('pilot','full','rollout','pilot-rollout'))
    stage=p.parse_args().stage
    if stage in ('rollout','pilot-rollout'):rollout(stage=='pilot-rollout')
    else:train(stage=='pilot')

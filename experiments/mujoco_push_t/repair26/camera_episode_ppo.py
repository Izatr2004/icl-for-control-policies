"""PPO with episode-level exploration of contact selector weights, using RGB rollouts."""
import json

import numpy as np
import torch
from torch.distributions import Normal

from benchmark import OUT, write
from camera_eval import rollout
from camera_scratch import training_env
from train_strokes import Selector, save

ROOT = OUT/'repair26/camera-episode'
BATCH = 16
DEV_SEED = 66400000


def install(selector, weights):
    with torch.no_grad():
        selector.actor.weight.copy_(weights.unsqueeze(0))


def train():
    ROOT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(6169)
    torch.set_num_threads(1)
    selector = Selector(True)
    dim = selector.actor.weight.shape[1]
    mean = torch.nn.Parameter(torch.zeros(dim))
    logstd = torch.nn.Parameter(torch.zeros(dim))
    optimizer = torch.optim.Adam([mean, logstd], lr=.045)
    env = training_env()
    try:
        for batch in range(4):
            path = ROOT/f'batch-{batch+1}.pt'
            if path.exists():
                d = torch.load(path,map_location='cpu',weights_only=True)
                with torch.no_grad():
                    mean.copy_(d['mean'])
                    logstd.copy_(d['logstd'])
                torch.set_rng_state(d['rng'])
                optimizer.load_state_dict(d['optimizer'])
            else:
                dist = Normal(mean.detach(), logstd.detach().exp())
                # Antithetic samples on matched reset seeds reduce return variance.
                noise = torch.randn(BATCH//2,dim)
                weights = mean.detach() + logstd.detach().exp()*torch.stack((noise,-noise),dim=1).reshape(BATCH,dim)
                old_logp = dist.log_prob(weights).sum(-1)
                scores, rows = [], []
                for i,w in enumerate(weights):
                    q = (i//2)%4+1
                    env.unwrapped.quadrants=(q,)
                    install(selector,w)
                    row, _, _ = rollout(env, 65000000+batch*BATCH+i//2, selector)
                    scores.append(row['end_overlap']+float(row['finished']))
                    rows.append(row)
                    print('episode',batch+1,i+1,row['finished'],flush=True)
                returns = torch.tensor(scores,dtype=torch.float32).reshape(-1,2)
                # Center the batch returns before the clipped policy-gradient update.
                advantages = (returns-returns.mean()).reshape(-1)/(returns.std()+1.e-6)
                for _ in range(6):
                    distribution = Normal(mean,logstd.exp())
                    ratio = (distribution.log_prob(weights).sum(-1)-old_logp).exp()
                    loss = -torch.minimum(ratio*advantages,ratio.clamp(.8,1.2)*advantages).mean()
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_([mean,logstd],1.)
                    optimizer.step()
                save(path,dict(mean=mean.detach(),logstd=logstd.detach(),optimizer=optimizer.state_dict(),
                               rng=torch.get_rng_state()))
                write(ROOT/f'rollouts-{batch+1}.json',dict(rows=rows))
            install(selector, mean.detach())
            save(ROOT/f'policy-{batch+1}.pt',selector.state_dict())
            report = ROOT/f'dev-{batch+1}.json'
            if not report.exists():
                rows = []
                for i in range(8):
                    q=i%4+1
                    env.unwrapped.quadrants=(q,)
                    row,_,_=rollout(env,DEV_SEED+q*10000+i//4,selector)
                    rows.append(row)
                write(report,dict(finished=sum(r['finished'] for r in rows),
                                  mean_end=float(np.mean([r['end_overlap'] for r in rows])),rows=rows))
                print('development',batch+1,sum(r['finished'] for r in rows),flush=True)
        def rank(b):
            r=json.loads((ROOT/f'dev-{b}.json').read_text())
            return r['finished'],r['mean_end']
        chosen=max(range(1,5),key=rank)
        save(ROOT/'selected.pt',torch.load(ROOT/f'policy-{chosen}.pt',map_location='cpu',weights_only=True))
        write(ROOT/'selection.json',dict(batch=chosen))
    finally:
        env.close()


if __name__=='__main__':
    train()

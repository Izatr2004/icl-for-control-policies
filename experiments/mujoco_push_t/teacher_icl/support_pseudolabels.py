"""Offline training-only latent goal targets from this source's own demonstrations."""
import argparse
import hashlib
import numpy as np

from data import ROOT, groups, save_group, stroke_paths
from inverse_support import estimate


def build(source, available_only=False):
    folder=ROOT/'action-token-student'/source/'train-pseudolabels'
    for q,i in groups('train'):
        dest=folder/f'q{q}-{i:03d}.npz'
        if dest.exists():continue
        path,_=stroke_paths(source,'train',q,i)
        if available_only and not path.is_file():
            continue
        with np.load(path) as f:
            # These are the complete estimator inputs. In particular it receives
            # neither the actual goal nor completion labels, overlaps or seeds.
            states,actions=f['state'],f['action']
        digest=hashlib.sha256(states.tobytes()+actions.tobytes()).hexdigest()
        if source=='camera-bc':
            cached=folder.parents[1]/'camera-ppo'/'train-pseudolabels'/dest.name
            if cached.is_file():
                with np.load(cached) as other:
                    if str(other['trajectory_sha256'])==digest:
                        save_group(dest,**dict(other))
                        print(source,q,i,'reused identical observer/action estimate',flush=True)
                        continue
        goal,info=estimate(states,actions)
        save_group(dest,estimated_goal=goal,trajectory_sha256=digest,**info)
        print(source,q,i,'labeled',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',choices=('state-ppo','state-bc','camera-ppo','camera-bc'),nargs='+')
    p.add_argument('--available-only',action='store_true')
    args=p.parse_args()
    for source in args.source:
        build(source,args.available_only)

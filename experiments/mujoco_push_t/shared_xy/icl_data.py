"""Build three independent successful original-script episodes per goal for numerical ICL."""
from pathlib import Path
import numpy as np

from env import CENTER, PushT
from scripted import FeedbackPushT
from demos import ROOT as TEACHERS, save

ROOT = Path('runs/mujoco-pusht/script-icl-15s')
# Source goals are disjoint even between in-distribution validation and test.
SPLITS = {'train': ('train', range(1,4), 0, 80), 'validation': ('validation', range(1,4), 0, 8),
          'test-in': ('validation', range(1,4), 8, 12), 'test-q4': ('validation', [4], 0, 12)}


def collect():
    env = PushT(goal_visible=False)
    try:
        for index in range(80):
            for split_id, (split, (source, quadrants, first, stop)) in enumerate(SPLITS.items()):
                if first + index >= stop:
                    continue
                for q in quadrants:
                    path = ROOT / 'data' / split / f'q{q}-{index:03d}.npz'
                    if path.exists():
                        continue
                    files = sorted((TEACHERS/'data'/source).glob(f'q{q}-*.npz'))
                    with np.load(files[first+index]) as d:
                        goal = CENTER + d['goal'].astype(float)/5
                        states, actions, overlaps, seeds = [d['state']], [d['action']], [d['overlap']], [int(d['seed'])]
                    env.quadrants = (q,)
                    for attempt in range(100):
                        seed = 30000000 + split_id*1000000 + q*100000 + index*100 + attempt
                        obs, info = env.reset(seed=seed, options={'goal_xy':goal})
                        oracle = FeedbackPushT(env, seed+1)
                        st, ac, ov = [], [], []
                        for t in range(750):
                            st.append(obs.copy())
                            action = np.clip(oracle.act(obs, env.get_reset_info()), -1, 1).astype(np.float32)
                            ac.append(action)
                            obs, _, term, trunc, info = env.step(action)
                            assert bool(term or trunc) == (t==749)
                            ov.append(info['overlap'])
                        if info['success']:
                            seeds.append(seed); states.append(st); actions.append(ac); overlaps.append(ov)
                        if len(seeds)==3:
                            break
                    if len(seeds)!=3:
                        raise RuntimeError(f'Insufficient same-goal successes for {path}')
                    save(path, state=np.asarray(states,np.float32), action=np.asarray(actions,np.float32),
                         overlap=np.asarray(overlaps,np.float32), seeds=seeds, goal_xy=goal, quadrant=q)
                    print(split,q,index,seeds,flush=True)
    finally:
        env.close()
    (ROOT/'data'/'complete').touch()


if __name__=='__main__':
    collect()

"""Validate frozen rollouts and release target totals for the paired bootstrap."""
import argparse
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from design_spec import (RUN, SEEDS, SOURCES, SPLITS, TARGETS, QUERIES,
                         conditions, panels, visible, condition)


def require(test, message):
    if not test:
        raise ValueError(message)


def digest(file):
    with file.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def files(root, src, seed, split, archived):
    if not archived:
        base = root / src / f'seed-{seed}'
        return base / 'model', lambda key: base / split / (key+'.npz')
    # Original runs used separate output roots. Never write to them.
    state = src == SOURCES[0]
    added = root/'full-three' if seed == 11 else root/'full-three-all'/f'seed-{seed}'
    model = (root/'full-run-b' if state else added)/'models'
    model = model / {SOURCES[0]:'jimmy-15s-b-full', 'camera':'neil', 'script':'script'}[src]
    def trial(key):
        if key.startswith('matched-'):
            base = added/'nudges'/src
        else:
            base = root/'full-run-b/local' if state else added/'local'/src
        return base/f'seed-{seed}'/split/(key+'.npz')
    return model/f'seed-{seed}', trial


def check_ticks(d, key):
    ticks = d['prompt_ticks']
    if key in ('zero','original') or key.startswith('clock-'):
        k = next(i for i in range(21) if condition('clock', i) == key)
        np.testing.assert_array_equal(ticks, np.tile(visible(k), (len(ticks), 1)))
    else:
        k = int(key[-2:])
        hit = d['first_hit'][d['aligned']]
        if key.startswith('prefix-'):
            expected = hit[:,None]*np.arange(k+1)//20
        else:
            expected = np.rint((hit*k//20)[:,None]*np.linspace(0,1,12)).astype(int)
        np.testing.assert_array_equal(ticks[d['aligned']], expected)


def export(root, dest, stage, archived=False):
    models, records, shared, prompts = {}, [], {}, {}
    for src in SOURCES:
        for seed in SEEDS:
            if stage == 'interim' and src != SOURCES[0] and seed != 11:
                continue
            folder, _ = files(root, src, seed, 'id', archived)
            cfg = json.loads((folder/'config.json').read_text())
            require(cfg['seed']==seed and cfg['updates']==24000 and
                    json.loads((folder/'progress.json').read_text())['step']==24000, folder)
            sha = digest(folder/'best.pt')
            models[f'{src}/{seed}'] = sha
            for split in SPLITS:
                _, path = files(root, src, seed, split, archived)
                n = TARGETS*QUERIES
                with np.load(path('zero')) as zero:
                    assignment = {k:zero[k] for k in ('support_seed','aligned','first_hit')}
                    for k in ('support_seed','goal_index','goal_xy','query_seed','query_state_sha256'):
                        np.testing.assert_array_equal(zero[k],shared.setdefault((split,k),zero[k]))
                    require(len(np.unique(zero['query_seed']))==n, path('zero'))
                    require(not np.intersect1d(zero['query_seed'],zero['support_seed']).size, src)
                    np.testing.assert_array_equal(zero['goal_index'],np.repeat(np.arange(TARGETS),QUERIES))
                    aligned = zero['aligned'].reshape(TARGETS,QUERIES)
                    require((aligned==aligned[:, :1]).all(), split)
                include_nudges = stage=='complete' or seed==11
                for key in conditions(include_nudges):
                    with np.load(path(key)) as d:
                        require(str(d['model_sha256'])==sha, path(key))
                        for k in ('goal_index','goal_xy','query_seed','query_state_sha256'):
                            np.testing.assert_array_equal(d[k],shared[split,k])
                        if key.startswith('matched-'):
                            np.testing.assert_array_equal(d['support_waypoints'],np.arange(int(key[-2:])))
                            np.testing.assert_array_equal(d['support_goal_index'],d['goal_index'])
                        else:
                            for k,v in assignment.items():
                                np.testing.assert_array_equal(d[k],v)
                            check_ticks(d,key)
                            prompt = str(d['prompt_sha256'])
                            require(prompts.setdefault((src,split,key),prompt)==prompt, path(key))
                            if key=='prefix-20':
                                with np.load(path('complete')) as replay:
                                    require(str(replay['prompt_sha256'])==prompt,path(key))
                        reach, finish, gap = d['reached'], d['finished'], d['finish_m']
                        np.testing.assert_array_equal(finish,d['final_overlap']>=.90)
                        require((reach | ~finish).all() and np.isfinite(gap).all(), path(key))
                        np.testing.assert_allclose(gap,np.linalg.norm(d['final_xy']-d['goal_xy'],axis=1),atol=5e-5)
                        totals = [v.reshape(TARGETS,QUERIES).sum(1) for v in (reach,finish,gap.astype(float)*100)]
                        for g in range(TARGETS):
                            records.append((src,seed,split,key,g,int(aligned[g,0]),*(a[g] for a in totals)))
    require(len(set(models.values()))==len(models),'Duplicate model hashes')
    dest.mkdir(exist_ok=True,parents=True)
    buf = io.StringIO()
    writer = csv.writer(buf,lineterminator='\n')
    writer.writerow('student seed region condition target aligned reached finished distance_sum_cm'.split())
    writer.writerows(records)
    data = dest/'targets.csv.gz'
    data.write_bytes(gzip.compress(buf.getvalue().encode(),mtime=0))
    manifest = dict(stage=stage,queries_per_target=QUERIES,sha256=digest(data),
                    model_sha256=models,rows=len(records))
    (dest/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(len(models),'models checked,',len(records),'target summaries')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archived-runs',type=Path,help='Read the original multi-directory study')
    parser.add_argument('--stage',choices=('interim','complete'),default='complete')
    parser.add_argument('--out',type=Path,default=RUN/'release')
    args=parser.parse_args()
    export(args.archived_runs or RUN,args.out,args.stage,args.archived_runs is not None)

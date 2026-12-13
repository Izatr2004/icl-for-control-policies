"""Rebuild standardized Push-T estimates from public target-level data on CPU."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from design_spec import (PUBLISHED, QUERIES, RUN, SEEDS, SOURCES, SPLITS, TARGETS,
                         condition, conditions, panels)

METRICS = ('reach_pct', 'finish_pct', 'distance_cm')
GAINS = ('reach_gain_pp', 'finish_gain_pp', 'distance_reduction_cm')


def load(folder):
    meta = json.loads((folder/'manifest.json').read_text())
    file = folder/'targets.csv.gz'
    if hashlib.sha256(file.read_bytes()).hexdigest() != meta['sha256']:
        raise ValueError('Target summary checksum mismatch')
    expected = set()
    for _, sources, seeds, nudges in panels(meta['stage']):
        expected.update((src,s,split,k) for src in sources for s in seeds
                        for split in SPLITS for k in conditions(nudges))
    models = {f'{src}/{s}' for src,s,_,_ in expected}
    if models != set(meta['model_sha256']) or len(set(meta['model_sha256'].values())) != len(models):
        raise ValueError('Missing or repeated checkpoint')
    if meta['queries_per_target'] != QUERIES or meta['rows'] != TARGETS*len(expected):
        raise ValueError('Incorrect experiment size')
    data, aligned = {}, {}
    with gzip.open(file,'rt') as f:
        for row in csv.DictReader(f):
            src, split = row['student'], row['region']
            seed, goal = int(row['seed']), int(row['target'])
            key = src, seed, split, row['condition']
            if key not in expected or not 0 <= goal < TARGETS:
                raise ValueError(key)
            ok = int(row['aligned'])
            if ok not in (0,1) or aligned.setdefault((src, split, goal), ok) != ok:
                raise ValueError('Eligibility changed within a source')
            reach, finish = int(row['reached']), int(row['finished'])
            gap = float(row['distance_sum_cm'])
            if not (0 <= finish <= reach <= QUERIES and 0 <= gap < np.inf):
                raise ValueError(row)
            if key not in data:
                data[key] = np.full((3, TARGETS), np.nan)
            if np.isfinite(data[key][0,goal]):
                raise ValueError(f'Duplicate {key}, target {goal}')
            data[key][:,goal] = np.array([100*reach,100*finish,gap])/QUERIES
    if set(data) != expected or not all(np.isfinite(x).all() for x in data.values()):
        raise ValueError('Missing target or condition')
    common = {split:np.array([all(aligned[src,split,g] for src in SOURCES)
                              for g in range(TARGETS)]) for split in SPLITS}
    return meta, data, common


def weights(split, keep, nseeds):
    """Same 3,000 stratified, paired draws as approach_report.bootstrap_weights."""
    rng = np.random.default_rng(312550 + SPLITS.index(split))
    goals = np.arange(TARGETS)
    strata = goals%3 if split=='id' else np.zeros_like(goals)
    counts = np.zeros((3000,TARGETS))
    for q in np.unique(strata):
        ix = np.flatnonzero(strata == q)
        counts[:,ix] = rng.multinomial(len(ix),np.full(len(ix),1/len(ix)),size=3000)
    seeds = rng.multinomial(nseeds,np.full(nseeds,1/nseeds),size=3000)
    counts[:,~keep] = 0
    denom = nseeds*counts.sum(1)
    valid = denom > 0
    if not valid.any():
        raise ValueError('Empty matched sample')
    return (seeds[valid,:,None]*counts[valid,None,:]/denom[valid,None,None]).reshape(valid.sum(),-1)


def difference(a, b):
    return (a-b)*np.array([1,1,-1])[None,:,None]


def estimates(x, keep, w, names):
    draws = w @ x.transpose(0,2,1).reshape(-1,3)
    lo,hi = np.percentile(draws,[2.5,97.5],axis=0)
    mean = x[:,:,keep].mean(axis=(0,2))
    return {key+suffix:round(float(v),8) for i,key in enumerate(names)
            for suffix,v in (('',mean[i]),('_lo',lo[i]),('_hi',hi[i]))}


def analyse(folder):
    meta,data,common = load(folder)
    rows,contrasts = [],[]
    for panel,sources,seeds,nudges in panels(meta['stage']):
        for split in SPLITS:
            for sample,keep in [('all',np.ones(TARGETS,bool)), ('aligned',common[split])]:
                w = weights(split,keep,len(seeds))
                schemes = ['clock','prefix','fixed'] if sample=='aligned' else ['clock'] + ['nudges']*nudges
                for src in sources:
                    def values(key):
                        return np.stack([data[src,s,split,key] for s in seeds])
                    baseline = values('zero')
                    trials = int(keep.sum())*QUERIES*len(seeds)
                    for scheme in schemes:
                        for k in range(21):
                            key = condition(scheme,k)
                            x = values(key)
                            info = dict(panel=panel,student=src,region=split,sample=sample,
                                        scheme=scheme,k=k,condition=key,trials=trials)
                            rates = estimates(x,keep,w,METRICS)
                            rows.append(dict(**info, **rates,
                                **estimates(difference(x,baseline),keep,w,GAINS)))
                            if scheme in ('prefix','fixed'):
                                contrast = difference(values(condition('clock',k)), x)
                                contrasts.append(dict(**info, **estimates(contrast,keep,w,GAINS)))
    return rows,contrasts


def write_table(file, rows):
    with file.open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=PUBLISHED)
    parser.add_argument('--out',type=Path,default=RUN/'analysis')
    parser.add_argument('--plots',action='store_true')
    args = parser.parse_args()
    rows, contrasts = analyse(args.data)
    args.out.mkdir(parents=True,exist_ok=True)
    write_table(args.out/'metrics.csv', rows)
    write_table(args.out/'full_minus_approach.csv', contrasts)
    for row in rows:
        if row['scheme']=='clock' and row['sample']=='all' and row['k']==20:
            print(row['panel'],row['student'],row['region'],
                  f"{row['finish_pct']:.2f}% final success ({row['trials']} trials)")
    if args.plots:
        from figures import plot
        plot(rows, args.out)


if __name__=='__main__':
    main()

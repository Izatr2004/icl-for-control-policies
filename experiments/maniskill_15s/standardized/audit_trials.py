"""Check the published CSVs directly from individual evaluation outcomes on CPU."""
import csv
import gzip
import json
from collections import defaultdict
from itertools import groupby
from math import isclose

from analysis import load
from design_spec import PUBLISHED, SEEDS, SOURCES, SPLITS

SUPPLEMENT = PUBLISHED / 'supplement'
METRICS = ('reach_pct', 'finish_pct', 'distance_cm')
GAINS = ('reach_gain_pp', 'finish_gain_pp', 'distance_gain_cm')


def check(ok, key):
    if not ok:
        raise ValueError(f'Inconsistent record: {key}')


def records(name):
    with (SUPPLEMENT / name).open() as f:
        yield from csv.DictReader(f)


def verify_models(meta):
    models = json.loads((SUPPLEMENT / 'models.json').read_text())
    curves = defaultdict(list)
    for row in records('validation.csv'):
        curves[row['student'], row['seed']].append(row)
    for src in SOURCES:
        for seed in map(str, SEEDS):
            rows = curves[src, seed]
            check(models[src][seed]['model_sha256'] == meta['model_sha256'][f'{src}/{seed}'], src)
            check([int(r['update']) for r in rows] == list(range(1000, 24001, 1000)), (src, seed))
            check([r for r in rows if int(r['selected'])] ==
                  [min(rows, key=lambda r: float(r['validation_mse']))], (src, seed))
    parity = set()
    for r in records('inference_parity.csv'):
        key = r['student'], r['seed'], r['region'], r['condition']
        check(int(r['queries']) == 240 and float(r['max_abs_error']) <= 1e-4, key)
        parity.add(key)
    check(len(parity) == 936, 'inference parity')


def collect(meta, targets, common):
    # Keyed by cohort, source, seed, region and unique prompt. Controls are separate.
    pending = set()
    for r in records('trial_manifest.csv'):
        key = tuple(r[k] for k in ('cohort', 'student', 'seed', 'region', 'condition'))
        check(key not in pending and r['model_sha256'] == meta['model_sha256'][f'{key[1]}/{key[2]}'], key)
        pending.add(key)
    check(len(pending) == 3294, 'trial manifest')
    estimates, starts, checked = {}, {}, set()
    total = 0
    for path in sorted(SUPPLEMENT.glob('*.csv.gz')):
        with gzip.open(path, 'rt') as f:
            rows = csv.reader(f)
            check(next(rows)[:5] == ['cohort', 'student', 'seed', 'region', 'condition'], path)
            for key, block in groupby(rows, lambda r: tuple(r[:5])):
                pending.remove(key)
                cohort, src, seed, region, prompt = key
                local = cohort == 'local'
                n, q = (12, 20) if local else (24, 8)
                check(region in SPLITS and path.name == f'{cohort}-{src}.csv.gz', key)
                trials = list(block)
                total += len(trials)
                ids = [(int(r[5]), r[6], r[7], r[8]) for r in trials]
                check(len(set(t[1] for t in ids)) == n*q and len(ids) == n*q, key)
                check(starts.setdefault((cohort, region), ids) == ids, key)
                sums = [0., 0., 0.]
                aligned = [0., 0., 0.]
                count = 0
                condition = (src, int(seed), region, prompt)
                for g in range(n):
                    group = trials[g*q:(g+1)*q]
                    goal = [0., 0., 0.]
                    for r in group:
                        check(int(r[5]) == g, key)
                        if local:
                            check(int(r[10]) == int(common[region][g]), key)
                        values = (100*int(r[11]), 100*int(r[12]), float(r[14]))
                        check(0 <= values[1] <= values[0] <= 100 and values[2] >= 0, key)
                        keep = r[10] == '1'
                        count += keep
                        for i, v in enumerate(values):
                            goal[i] += v
                            sums[i] += v
                            if keep:
                                aligned[i] += v
                    if local and condition in targets:
                        for v, ref in zip(goal, targets[condition][:, g]):
                            check(isclose(v/q, ref, abs_tol=1e-9), (key, g))
                        checked.add(condition)
                for sample, sums_, size in [('all', sums, n*q), ('aligned', aligned, count)]:
                    if size:
                        estimates[key + (sample,)] = (size, [v/size for v in sums_])
    check(not pending and checked == set(targets) and total == 702432, 'trial coverage')
    return estimates


def audit():
    meta, targets, common = load(PUBLISHED)
    verify_models(meta)
    estimates = collect(meta, targets, common)
    seen = set()
    for r in records('per_seed.csv'):
        group = tuple(r[k] for k in ('cohort', 'student', 'seed', 'region'))
        key = group + (r['sample'], r['scheme'], r['k'])
        check(key not in seen, key)
        seen.add(key)
        n, values = estimates[group + (r['condition'], r['sample'])]
        zero = 'none-00' if group[0] == 'counts' else 'zero'
        _, baseline = estimates[group + (zero, r['sample'])]
        check(n == int(r['trials']), key)
        for i, (v, b) in enumerate(zip(values, baseline)):
            check(isclose(float(r[METRICS[i]]), v, abs_tol=1e-9), key)
            check(isclose(float(r[GAINS[i]]), b-v if i == 2 else v-b, abs_tol=1e-9), key)
    check(len(seen) == 4158, 'per-seed coverage')
    print('Verified 702,432 trial records, 4,158 per-seed rows and 15,768 primary target summaries.')


if __name__ == '__main__':
    audit()

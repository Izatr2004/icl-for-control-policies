"""Full-episode training and frozen evaluation using the original Run B workers."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import approach_eval as ae
import clock_eval as clock
import fair_design as fd
import fair_eval
import model_training as mt
from jimmy_15s_teacher import SHARED_SHA256
from protocol import groups, write_json
from design_spec import RUN, SEEDS, SOURCES, SPLITS, TICKS
from export import digest, files

STATE = fd.JIMMY_15S
# The original training class selects its visual encoder using the name neil.
TRAIN_NAMES = {STATE:'jimmy-15s-b-full', 'camera':'neil', 'script':'script'}


def training_file(source, group):
    path = fd.queries(source, group)
    return path if source == STATE else RUN/'inputs'/path


def train(source, seed, folder):
    torch.set_float32_matmul_precision('high')
    hashes = {}
    for g in groups():
        if g.split not in ('train','val'):
            continue
        f = training_file(source,g)
        with np.load(f) as d, np.load(fd.queries(STATE,g)) as reference:
            assert str(reference['teacher_sha256']) == SHARED_SHA256
            np.testing.assert_array_equal(d['seed'], g.seed + np.arange(24))
            assert d['obs'].shape == (24,300,31) and d['action'].shape == (24,300,7)
            assert np.isfinite(d['obs']).all() and np.isfinite(d['action']).all()
            np.testing.assert_allclose(d['obs'][:,0],reference['obs'][:,0],atol=5e-4,rtol=0)
            if source == 'camera':
                assert d['rgb'].shape == (24,300,12288) and d['rgb'].dtype == np.uint8
        hashes[g.key] = digest(f)
    assert len(hashes) == 69
    inputs = dict(seed=seed, source=source, bank=hashes, recipe=digest(Path(mt.__file__)))
    if (folder/'inputs.json').exists():
        assert json.loads((folder/'inputs.json').read_text()) == inputs
    else:
        write_json(folder/'inputs.json', inputs)
    mt.fit_student(TRAIN_NAMES[source], seed)
    best = torch.load(folder/'best.pt',map_location='cpu',weights_only=True)
    assert json.loads((folder/'progress.json').read_text())['step'] == 24000
    write_json(folder/'selected.json',dict(sha256=digest(folder/'best.pt'),
               step=best['step'],validation_mse=best['validation_mse']))


def evaluate(source, seed, folder, split):
    sha = digest(folder/'best.pt')
    assert json.loads((folder/'selected.json').read_text())['sha256'] == sha
    model = mt.load_student(TRAIN_NAMES[source],seed).requires_grad_(False)
    rows, q = clock.design(split)
    demo = clock.matched_demos(source,split)
    ids = q['goal_index']
    specs, hit, valid = clock.prompts(demo)
    for other in SOURCES:
        support = clock.matched_demos(other,split)
        np.testing.assert_array_equal(demo['seed'], support['seed'])
        np.testing.assert_allclose(demo['obs'][:,0], support['obs'][:,0], atol=5e-4,rtol=0)
    path = files(RUN,source,seed,split,False)[1]
    for previous in path('zero').parent.glob('*.npz'):
        with np.load(previous) as d:
            assert str(d['model_sha256']) == sha
            for k,v in q.items():
                np.testing.assert_array_equal(d[k],v)
    inputs = model, sha, demo, ids, rows, q['goal_xy'], ids, q['query_seed']
    ae.evaluate(source,seed,split,inputs=inputs,output=path,include_clock=True)
    for key,ticks in specs.items():
        with np.load(path(key)) as d:
            np.testing.assert_array_equal(d['prompt_ticks'], ticks[ids])
            if not ae.masked_actions(key):
                assert str(d['prompt_sha256']) == clock.digest(demo,ids,ticks)
    # k=0 reuses the empty context already recorded above.
    def output(src, s, region, label, k):
        return files(RUN,src,s,region,False)[1](f'{label}-{k:02d}')
    fair_eval.evaluate_model(source,seed,SPLITS.index(split),len(SPLITS),model,
                             dict(model_sha256=sha),output,[('matched',k) for k in range(1,21)])


def main():
    if not __debug__:
        raise RuntimeError('Validation requires Python assertions')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train','validate','evaluate'))
    parser.add_argument('source', choices=SOURCES)
    parser.add_argument('seed', type=int,choices=SEEDS)
    parser.add_argument('split', nargs='?',choices=SPLITS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    assert tuple(mt.TIMES) == TICKS and tuple(clock.SEEDS) == SEEDS
    src,seed = args.source,args.seed
    folder = files(RUN,src,seed,'id',False)[0]
    # Each worker is a fresh process. Keep the historical model implementation unchanged.
    mt.experiment_dir = lambda name,s: files(RUN,src,s,'id',False)[0]
    mt.group_file = lambda name,g: training_file(src,g)
    if args.stage == 'train':
        train(src,seed,folder)
        return
    if not args.split:
        parser.error('Specify id or q4 for validation and evaluation')
    evidence = folder/'checks'
    record = evidence/f'{args.split}.json'
    sha = digest(folder/'best.pt')
    if args.stage == 'validate':
        evidence.mkdir(parents=True,exist_ok=True)
        clock.parity(args.split,sources=(src,),seeds=(seed,),dest=evidence,
                     loader=lambda name,s:mt.load_student(TRAIN_NAMES[name],s))
        write_json(record,dict(model_sha256=sha))
    else:
        assert json.loads(record.read_text())['model_sha256'] == sha
        evaluate(src,seed,folder,args.split)


if __name__=='__main__':
    main()

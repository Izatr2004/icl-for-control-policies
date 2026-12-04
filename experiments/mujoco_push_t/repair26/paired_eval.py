"""Replay controls and compare the original 100 held-out starts by seed."""
import argparse
import json
import os
from pathlib import Path

from benchmark import OUT, evaluate, write

BASE = 1801000
ROOT = OUT / 'repair26'


def benchmark_seeds(base, per_quadrant=25):
    return {base + q * 10000 + i: q for q in range(1, 5) for i in range(per_quadrant)}


def uniform(base, folder):
    import torch
    from control import SharedXY
    from strokes import Selector
    from train_strokes import run_episode

    folder.mkdir(parents=True, exist_ok=True)
    scratch = folder / 'uniform-test-partial.json'
    rows = json.loads(scratch.read_text())['rows'] if scratch.exists() else []
    completed = {row['seed'] for row in rows}
    torch.manual_seed(21)
    model = Selector()
    env = SharedXY(True, 'state')
    try:
        for seed, q in sorted(benchmark_seeds(base).items(), key=lambda item: (item[0] % 10000, item[1])):
            if seed not in completed:
                row, _ = run_episode(env, model, seed, q, 'uniform')
                rows.append(row)
                write(scratch, {'rows': rows})
    finally:
        env.close()
    totals = {k: sum(row[k] for row in rows) for k in ('reached', 'finished')}
    write(folder / 'uniform-test.json', dict(mode='uniform', episodes=len(rows), **totals, rows=rows))


def without_pose_residual():
    """Ablate the projected terminal pose error at the learned face-ranking layer."""
    import torch
    from control import SharedXY
    from strokes import Selector
    from train_strokes import score

    folder = ROOT / 'state'
    model = Selector()
    model.load_state_dict(torch.load(folder / 'selected.pt', map_location='cpu', weights_only=True))
    with torch.no_grad():
        model.actor.weight[0, 0] = 0.
    env = SharedXY(True, 'state')
    try:
        report = score(env, model, BASE, 100)
        write(folder / 'without-pose-residual.json', dict(**report, ablation='actor_weight[0,0]=0'))
    finally:
        env.close()


def direct():
    from stable_baselines3 import PPO

    folder = ROOT / 'direct'
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / 'validation-selected.zip'
    if not path.exists():
        os.link(OUT / 'state' / 'best.zip', path)
    model = PPO.load(path, device='cpu')
    report = evaluate(True, BASE, 25, model)
    write(folder / 'test.json', dict(**report, checkpoint_steps=model.num_timesteps))


def counts(rows):
    return dict(episodes=len(rows), reached=sum(r['reached'] for r in rows),
                finished=sum(r['finished'] for r in rows))


def summarize(sources, output, base=BASE, per_quadrant=25):
    seeds = benchmark_seeds(base, per_quadrant)
    reports, indexed = {}, {}
    for name, path in sources.items():
        report = json.loads(path.read_text())
        rows = report['rows']
        table = {r['seed']: r for r in rows}
        if len(table) != len(rows) or (table.keys() != seeds.keys() and
                                        table.keys() != benchmark_seeds(base).keys()):
            raise ValueError(f'{path}: expected a completed cohort from the selected base')
        table = {seed: table[seed] for seed in seeds}
        rows = list(table.values())
        for seed, q in seeds.items():
            if table[seed].get('quadrant', q) != q:
                raise ValueError(f'{path}: quadrant differs for seed {seed}')
        reports[name] = dict(source=str(path), overall=counts(rows),
                             quadrants={q: counts([table[s] for s in seeds if seeds[s] == q])
                                        for q in range(1, 5)})
        indexed[name] = table
    paired = {}
    for i, first in enumerate(indexed):
        for second in list(indexed)[i+1:]:
            cells = {'both': 0, 'first_only': 0, 'second_only': 0, 'neither': 0}
            for seed in seeds:
                a, b = (indexed[key][seed]['finished'] for key in (first, second))
                label = ('both' if b else 'first_only') if a else ('second_only' if b else 'neither')
                cells[label] += 1
            paired[f'{first} vs {second}'] = cells
    write(output, dict(base_seed=base, episodes=len(seeds), decisions_per_episode=150,
                       decision_hz=10, policies=reports, paired_finishes=paired))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    uniform_args = sub.add_parser('uniform')
    uniform_args.add_argument('--base', type=int, default=BASE)
    uniform_args.add_argument('--folder', type=Path, default=ROOT/'state')
    script_args = sub.add_parser('script')
    script_args.add_argument('--base', type=int, required=True)
    script_args.add_argument('--output', type=Path, required=True)
    sub.add_parser('direct')
    sub.add_parser('without-pose-residual')
    summary = sub.add_parser('summary')
    summary.add_argument('--per-quadrant', type=int, choices=range(1,26), default=25)
    summary.add_argument('--base', type=int, default=BASE)
    summary.add_argument('--source', action='append', default=[], metavar='NAME=PATH', required=True)
    summary.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.command == 'uniform':
        uniform(args.base, args.folder)
    elif args.command == 'script':
        write(args.output, evaluate(True, args.base, 25))
    elif args.command == 'direct':
        direct()
    elif args.command == 'without-pose-residual':
        without_pose_residual()
    else:
        sources = dict(pair.split('=', 1) for pair in args.source)
        summarize({k: Path(p) for k, p in sources.items()}, args.output, args.base, args.per_quadrant)

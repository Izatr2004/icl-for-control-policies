import argparse
import json
from pathlib import Path
import numpy as np

from control import Script, SharedXY

OUT = Path('runs/mujoco-pusht/shared-xy-15s')


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2) + '\n')
    tmp.replace(path)


def evaluate(lift, base, per_quadrant, policy=None, modality="state", *, make_env=None, action_fn=None):
    env = make_env() if make_env else SharedXY(lift, modality)
    rows = []
    try:
        for q in range(1, 5):
            env.unwrapped.quadrants = (q,)
            for i in range(per_quadrant):
                seed = base + q * 10000 + i
                obs, info = env.reset(seed=seed)
                script = Script(env.unwrapped, seed + 1, lift) if policy is None and action_fn is None else None
                peak = move = 0.
                contact = False
                for step in range(150):
                    if action_fn is not None:
                        action = action_fn(env)
                    elif script is None:
                        action = policy.predict(obs, deterministic=True)[0]
                    else:
                        action = script.command(env.unwrapped.get_reset_info())
                    obs, _, term, trunc, info = env.step(action)
                    assert bool(term or trunc) == (step == 149)
                    peak, move = max(peak, info['peak']), max(move, info['displacement'])
                    contact |= info['contact']
                rows.append(dict(seed=seed, quadrant=q, contact=bool(contact), moved=bool(move > .02),
                                 reached=bool(peak >= .90), finished=bool(info['success']), peak=peak))
                print(q, seed, 'finished', rows[-1]['finished'], flush=True)
    finally:
        env.close()
    return dict(episodes=len(rows), **{k:sum(r[k] for r in rows) for k in ('contact','moved','reached','finished')},
                mean_peak=float(np.mean([r['peak'] for r in rows])), rows=rows)


def benchmark():
    choices = {}
    for name in ('fixed', 'lift'):
        path = OUT / f'validation-{name}.json'
        if not path.exists():
            write(path, evaluate(name == 'lift', 1501000, 5))
        choices[name] = json.loads(path.read_text())
    # Prefer the simpler control for equal finish and reach counts.
    selected = max(choices, key=lambda k:(choices[k]['finished'], choices[k]['reached']))
    write(OUT / 'interface.json', dict(selected=selected, decision_hz=10, horizon=150,
                                        calibration={k:v['finished'] for k,v in choices.items()}))
    print('selected', selected, flush=True)


if __name__ == '__main__':
    args = argparse.ArgumentParser()
    args.add_argument('stage', choices=['select','test'])
    stage = args.parse_args().stage
    if stage == 'select':
        benchmark()
    else:
        selected = json.loads((OUT/'interface.json').read_text())['selected']
        write(OUT/'script-test.json', evaluate(selected == 'lift', 1801000, 25))

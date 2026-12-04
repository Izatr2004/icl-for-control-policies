"""Score the old and new objectives using the same controllers on eight paired starts."""
import json
import os

import numpy as np
from stable_baselines3 import PPO

from benchmark import OUT, write
from control import ProgressXY, Script, SharedXY
from ppo import PROGRESS


def replay(env, policy):
    rows = []
    for quadrant in range(1, 5):
        env.unwrapped.quadrants = (quadrant,)
        for i in range(2):
            seed = 1601000 + quadrant * 10000 + i
            obs, _ = env.reset(seed=seed)
            script = Script(env.unwrapped, seed + 1, env.lift) if policy == 'script' else None
            discounted = 0.
            for step in range(150):
                if script is not None:
                    action = script.command(env.unwrapped.get_reset_info())
                elif policy == 'park':
                    action = np.array([0., 0., 1.])
                else:
                    action = policy.predict(obs, deterministic=True)[0]
                obs, reward, terminated, truncated, info = env.step(action)
                discounted += (.99**2)**step * reward
                if terminated or truncated:
                    break
            if isinstance(env, ProgressXY):
                assert terminated and not truncated and step == 149
            rows.append(dict(seed=seed, decisions=step+1, discounted_return=discounted,
                             success=bool(info['success'])))
    return dict(mean_return=float(np.mean([r['discounted_return'] for r in rows])),
                successes=sum(r['success'] for r in rows), rows=rows)


if __name__ == '__main__':
    PROGRESS.mkdir(exist_ok=True)
    snapshot = PROGRESS/'baseline-probe.zip'
    if not snapshot.exists():
        os.link(OUT/'state/latest.zip', snapshot)
    model = PPO.load(snapshot, device='cpu')
    lift = json.loads((OUT/'interface.json').read_text())['selected'] == 'lift'
    report = {'baseline_checkpoint_steps': model.num_timesteps}
    for variant, env in [('baseline', SharedXY(lift, 'state', training=True)),
                         ('progress', ProgressXY(lift, 'state'))]:
        try:
            results = {}
            for name, policy in [('park', 'park'), ('ppo', model), ('script', 'script')]:
                results[name] = replay(env, policy)
                print(variant, name, results[name]['mean_return'], results[name]['successes'], flush=True)
            report[variant] = results
        finally:
            env.close()
    checked = report['progress']
    report['passed'] = (abs(checked['park']['mean_return']) < .05 and
                        checked['script']['successes'] == 8 and
                        checked['script']['mean_return'] > max(checked[n]['mean_return'] for n in ('ppo', 'park')))
    write(PROGRESS/'reward-check.json', report)
    if not report['passed']:
        raise SystemExit('Reward replay failed')

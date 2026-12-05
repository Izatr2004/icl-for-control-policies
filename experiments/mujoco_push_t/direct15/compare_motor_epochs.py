"""Reproduce the four- versus eight-epoch comparison on the frozen direct state PPO."""
import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import DummyVecEnv

from benchmark import write
from motor_starts import MotorStarts, NATIVE
from train_motor_ppo import MotorTrainingStats, make_env, sha


def check_frozen_likelihood(model, rollout):
    differences = []
    with torch.no_grad():
        for batch in deepcopy(rollout).get(model.batch_size):
            _, current, _ = model.policy.evaluate_actions(batch.observations, batch.actions)
            differences.extend((current - batch.old_log_prob).cpu().numpy())
    delta = np.asarray(differences, dtype=np.float64)
    kl = float(np.mean(np.expm1(delta) - delta))
    if kl > 1e-7:
        raise ValueError("The recorded actions differ from the frozen actor's starting distribution")
    return dict(logprob_max_error=float(np.abs(delta).max()), mean_kl_before_updates=kl,
                num_rows_including_goal_oversamples=len(delta))


def score(model, level, seed_group):
    env = make_env("state", False, reset_task=MotorStarts("state", level, False, fast_ticks=True))
    rows = []
    try:
        for i in range(8):
            q = i % 4 + 1
            seed = 1_351_000_000 + seed_group*1_000_000 + level*100_000 + q*10_000 + i//4
            env.unwrapped.quadrants = (q,)
            obs, _ = env.reset(seed=seed)
            contacted = reached = False
            for tick in range(150):
                action, _ = model.predict(obs, deterministic=True)
                obs, _, end, timeout, info = env.step(action)
                assert (end or timeout) == (tick == 149)
                contacted |= info['contact']
                reached |= info['peak'] >= .9
            rows.append(dict(seed=seed, contact=bool(contacted), reached=bool(reached),
                             finished=bool(info['success']), overlap=float(info['overlap'])))
    finally:
        env.close()
    return dict(rows=rows, finished=sum(r['finished'] for r in rows), reached=sum(r['reached'] for r in rows),
                contact=sum(r['contact'] for r in rows), mean_final=float(np.mean([r['overlap'] for r in rows])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    learning_rate = parser.parse_args().learning_rate
    if not np.isfinite(learning_rate) or learning_rate <= 0:
        parser.error("The learning rate must be positive and finite")
    torch.set_num_threads(1)
    root = Path('runs/mujoco-pusht/direct15/ppo-repair/state-curriculum')
    checkpoint = root / 'candidate-1910400.zip'
    report = dict(checkpoint=checkpoint.name, sha256=sha(checkpoint), batch_size=2400,
                  learning_rate=learning_rate, replicates=[], complete=False,
                design=('Three independently sampled batches from the same frozen state PPO; each branch '
                        'starts from identical actor, critic and Adam moments and uses the same sampled '
                        'batch, permutations, and entropy noise. Standard KL early stop is active. '
                        'Ordinary bidirectional curriculum resets, no reset reservoir in this diagnostic. '
                        'Each pair is scored on eight new full and eight offset starts, across all quadrants.'))
    for replicate in range(3):
        tasks = [MotorStarts('state', 1, True, fast_ticks=True) for _ in range(4)]
        for task in tasks:
            task.vary_push_bearing = True
        env = DummyVecEnv([lambda task=task: make_env('state', True, True, reset_task=task) for task in tasks])
        try:
            base = PPO.load(checkpoint, env=env, device='cpu')
            base.set_random_seed(1_349_000_000 + replicate*100)
            env.env_method('use_settled_reward', True, True)
            env.env_method('use_reference_reward', True)
            stats = MotorTrainingStats(4)
            _, callback = base._setup_learn(2400, callback=stats, reset_num_timesteps=False)
            complete = base.collect_rollouts(base.get_env(), callback, base.rollout_buffer, base.n_steps)
            assert complete and stats.counts['episodes'] == 16
        finally:
            env.close()
        result = {}
        for epochs in (4, 8):
            clone = PPO.load(checkpoint, device='cpu')
            if replicate == 0 and epochs == 4:
                report['initial_likelihood_check'] = check_frozen_likelihood(clone, base.rollout_buffer)
            clone.set_logger(configure(format_strings=[]))
            clone.rollout_buffer = deepcopy(base.rollout_buffer)
            clone.n_epochs = epochs
            clone.lr_schedule = lambda _: learning_rate
            previous_epochs = clone._n_updates
            optimizer = clone.policy.optimizer.state[clone.policy.log_std]
            before = int(optimizer['step'])
            torch.manual_seed(1_350_000_000 + replicate)
            np.random.seed(1_350_000_000 + replicate)
            clone.train()
            row = dict(epochs_entered=clone._n_updates - previous_epochs,
                       optimizer_minibatches=int(optimizer['step']) - before,
                       native=score(clone, NATIVE, replicate), offset=score(clone, 1, replicate))
            print(replicate, epochs, row['optimizer_minibatches'], row['native']['finished'],
                  row['offset']['finished'], flush=True)
            result[str(epochs)] = row
        report['replicates'].append(result)
    report['complete'] = True
    name = 'paired-ppo-epochs' if learning_rate == 3e-4 else f'paired-ppo-epochs-lr-{learning_rate:g}'
    write(root / 'diagnostics' / f'{name}.json', report)


if __name__ == '__main__':
    main()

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


def score(model, level, seed_group, *, task=None):
    from direct_task import placement_errors
    env = make_env("state", False, reset_task=task if task is not None else MotorStarts("state", level, False, fast_ticks=True))
    rows = []
    try:
        for i in range(8):
            q = i % 4 + 1
            seed = 1_351_000_000 + seed_group*1_000_000 + level*100_000 + q*10_000 + i//4
            env.unwrapped.quadrants = (q,)
            obs, _ = env.reset(seed=seed)
            initial = placement_errors(env.unwrapped) if task is not None else None
            contacted = reached = False
            for tick in range(150):
                action, _ = model.predict(obs, deterministic=True)
                obs, _, end, timeout, info = env.step(action)
                assert (end or timeout) == (tick == 149)
                contacted |= info['contact']
                reached |= info['peak'] >= .9
            rows.append(dict(seed=seed, contact=bool(contacted), reached=bool(reached),
                             finished=bool(info['success']), overlap=float(info['overlap'])))
            if initial is not None:
                final = placement_errors(env.unwrapped)
                rows[-1].update(initial_deg=np.rad2deg(initial[1]), final_deg=np.rad2deg(final[1]),
                                yaw_gain_deg=np.rad2deg(initial[1]-final[1]), final_cm=100*final[0])
    finally:
        env.close()
    return dict(rows=rows, finished=sum(r['finished'] for r in rows), reached=sum(r['reached'] for r in rows),
                contact=sum(r['contact'] for r in rows), mean_final=float(np.mean([r['overlap'] for r in rows])))


def compare_rotation(checkpoint):
    from precision_starts import PrecisionStarts, RotationReward
    from train_precision_ppo import ROTATION_SCHEDULE, Stats, cpu_slot
    dest = checkpoint.parent/'diagnostics'/f'paired-epochs-{checkpoint.stem}.json'
    report = dict(checkpoint=checkpoint.name, sha256=sha(checkpoint), replicates=[], complete=False,
                  reset='same two independent training-only rollouts for both epoch counts',
                  evaluation='eight native and eight turn probes per replicate, disjoint from the standard scorecards')
    for rep in range(2):
        with cpu_slot():
            tasks = [PrecisionStarts(ROTATION_SCHEDULE[0][1], small_corrections=True, rotation_practice=True) for _ in range(4)]
            env = DummyVecEnv([lambda t=t: RotationReward(make_env('state', False, reset_task=t, critic_clock=True), t) for t in tasks])
            try:
                base = PPO.load(checkpoint, env=env, device='cpu')
                base.set_random_seed(1_348_200_000 + rep)
                stats = Stats()
                _, cb = base._setup_learn(2400, callback=stats, reset_num_timesteps=False)
                if not base.collect_rollouts(env, cb, base.rollout_buffer, base.n_steps):
                    raise ValueError('Interrupted paired rollout')
                if sum(v['episodes'] for v in stats.by_lesson.values()) != 16:
                    raise ValueError('Expected a complete 2,400-decision rollout')
            finally:
                env.close()
            pair = dict(initial_likelihood=check_frozen_likelihood(base, base.rollout_buffer))
            for epochs in (4, 12):
                clone = PPO.load(checkpoint, device='cpu')
                clone.set_logger(configure(format_strings=[]))
                clone.rollout_buffer = deepcopy(base.rollout_buffer)
                clone.n_epochs = epochs
                torch.manual_seed(1_348_300_000 + rep)
                np.random.seed(1_348_300_000 + rep)
                adam = clone.policy.optimizer.state[clone.policy.mlp_extractor.pose_actor[-1].weight]
                before = int(adam['step'])
                clone.train()
                row = dict(minibatches=int(adam['step'])-before,
                           approx_kl=float(clone.logger.name_to_value['train/approx_kl']),
                           clip_fraction=float(clone.logger.name_to_value['train/clip_fraction']))
                row['native'] = score(clone, NATIVE, 14+rep)
                row['turn'] = score(clone, NATIVE, 16+rep, task=PrecisionStarts([0, 0, 0, 1, 0]))
                pair[str(epochs)] = row
                print(rep, epochs, row['minibatches'], row['approx_kl'], row['native']['finished'], row['turn']['finished'], flush=True)
            report['replicates'].append(pair)
            report['complete'] = len(report['replicates']) == 2
            write(dest, report)


def compare_noise(checkpoint):
    from direct_task import placement_errors
    from precision_starts import PrecisionStarts
    from train_precision_ppo import cpu_slot
    results = {}
    for rho in (0., .85):
        rows = []
        with cpu_slot():
            model = PPO.load(checkpoint, device='cpu')
            env = make_env('state', False, reset_task=PrecisionStarts([0, 0, 0, 1, 0]), critic_clock=True)
            try:
                for i in range(24):
                    q = 1+i%4
                    seed = 1_347_000_000+q*100+i//4
                    rng = np.random.default_rng(seed)
                    shared = rng.normal(size=2)
                    env.unwrapped.quadrants = (q,)
                    obs, _ = env.reset(seed=seed)
                    _, initial = placement_errors(env.unwrapped)
                    minimum = initial
                    peak = env.unwrapped.overlap
                    contacts = 0
                    for tick in range(150):
                        shared = rho*shared + np.sqrt(1-rho**2)*rng.normal(size=2)
                        independent = rng.normal(size=2)
                        with torch.no_grad():
                            state = model.policy.obs_to_tensor(obs)[0]
                            choices = model.policy.get_distribution(state)
                            up = rng.random() < choices.lift.probs.item()
                            xy = (choices.raised_xy if up else choices.xy).distribution
                            # Independent innovation keeps a nonsingular conditional PPO density.
                            noise = .90*shared + np.sqrt(1-.90**2)*independent
                            action = np.r_[np.tanh(xy.mean[0].numpy()+xy.stddev[0].numpy()*noise), 1. if up else -1.]
                        obs, _, term, trunc, info = env.step(action.astype(np.float32))
                        if (term or trunc) != (tick == 149):
                            raise ValueError('Unexpected exploration probe horizon')
                        distance, angle = placement_errors(env.unwrapped)
                        minimum = min(minimum, angle)
                        peak = max(peak, info['peak'])
                        contacts += int(info['contact'])
                    rows.append(dict(seed=seed, contact_ticks=contacts, best_yaw_gain_deg=np.rad2deg(initial-minimum),
                                     final_gain_deg=np.rad2deg(initial-angle), final_center_cm=100*distance,
                                     peak=peak, final=info['overlap'], finished=bool(info['success'])))
            finally:
                env.close()
        results[str(rho)] = rows
        print(rho, sum(r['best_yaw_gain_deg'] >= 8. for r in rows), sum(r['finished'] for r in rows), flush=True)
    write(checkpoint.parent/'diagnostics'/f'paired-noise-{checkpoint.stem}.json',
          dict(checkpoint_sha256=sha(checkpoint), shared_fraction_of_sd=.90, rows_by_correlation=results))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument('--rotation', type=Path)
    parser.add_argument('--noise', type=Path)
    args = parser.parse_args()
    if args.noise:
        torch.set_num_threads(1)
        compare_noise(args.noise)
        return
    if args.rotation:
        torch.set_num_threads(1)
        compare_rotation(args.rotation)
        return
    learning_rate = args.learning_rate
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

"""Test whether reward-only PPO can master a native reset where its exploration sometimes finishes."""
import argparse
import fcntl
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from benchmark import write
from direct_task import placement_errors
from ppo import save
from precision_policy import LiftCalibrationPolicy, LocalRotationPolicy
from precision_starts import PrecisionStarts
from train_motor_ppo import ROOT, evaluate, make_env, sha
from train_precision_ppo import Stats, check_transfer, cpu_slot, read, replicate


PARENT = ROOT/'state-rotation-restarts'/'candidate-96000.zip'
OUTPUT = ROOT/'state-native-revisit'
BLOCK, LIMIT = 4_800, 96_000
SEED = 1_407_000_000


def native_env():
    return make_env('state', False, reset_task=PrecisionStarts([1, 0, 0, 0, 0]), critic_clock=True)


def score_batch(model, envs, starts, action_seed, deterministic=False, sampling=None):
    torch.manual_seed(action_seed)
    observations, rows = [], []
    for env, (quadrant, seed) in zip(envs, starts, strict=True):
        env.unwrapped.quadrants = (quadrant,)
        obs, _ = env.reset(seed=seed)
        distance, angle = placement_errors(env.unwrapped)
        observations.append(obs)
        rows.append(dict(quadrant=quadrant, seed=seed, initial_cm=100*distance, contact_ticks=0, lower_ticks=0,
                         initial_deg=np.rad2deg(angle), initial_overlap=env.unwrapped.overlap))
    for tick in range(150):
        obs = {k:np.stack([v[k] for v in observations]) for k in observations[0]}
        if sampling is None:
            actions, _ = model.predict(obs, deterministic=deterministic)
        else:
            if deterministic or sampling not in ('lift', 'xy'):
                raise ValueError('Choose one stochastic motor component')
            with torch.no_grad():
                distribution = model.policy.get_distribution(model.policy.obs_to_tensor(obs)[0])
                lift = distribution.lift.sample() if sampling == 'lift' else (distribution.lift.logits > 0.).float()
                actions = distribution.actions_for_lift(lift, deterministic=sampling == 'lift').cpu().numpy()
        for i, (env, action) in enumerate(zip(envs, actions, strict=True)):
            observations[i], _, term, trunc, info = env.step(action)
            if (term or trunc) != (tick == 149):
                raise ValueError('Unexpected native deadline')
            rows[i]['contact_ticks'] += int(info['contact'])
            rows[i]['lower_ticks'] += int(action[2] < 0)
            if tick == 149:
                rows[i].update(finished=bool(info['success']), final=float(info['overlap']))
    return rows


def repeats(model, envs, start, count, action_seed, sampling=None):
    rows = []
    for i in range(0, count, len(envs)):
        with cpu_slot():
            rows.extend(score_batch(model, envs, [start]*len(envs), action_seed+i, sampling=sampling))
    return rows


def select_start(model, envs):
    report = dict(screened=[], complete=False)
    for group in range(64):
        starts = [(q, SEED+q*10_000+group) for q in range(1, 5)]
        with cpu_slot():
            rows = score_batch(model, envs, starts, SEED+100_000+group)
        report['screened'].extend(rows)
        for row in rows:
            if not row['finished'] or row['initial_overlap'] > .55 or row['initial_deg'] < 18.:
                continue
            start = (row['quadrant'], row['seed'])
            with cpu_slot():
                row['deterministic'] = score_batch(model, envs[:1], [start], SEED, True)[0]
            if row['deterministic']['finished']:
                continue
            row['repeated'] = repeats(model, envs, start, 8, SEED+200_000+group*16+row['quadrant'])
            if any(s['finished'] for s in row['repeated']):
                report.update(complete=True, selected=start)
                write(OUTPUT/'screen.json', report)
                return
        write(OUTPUT/'screen.json', report)
    write(OUTPUT/'screen.json', {**report, 'complete':True, 'selected':None})


class FixedNative(gym.Wrapper):
    def __init__(self, start):
        super().__init__(native_env())
        self.start = start

    def reset(self, **kwargs):
        quadrant, seed = self.start
        self.unwrapped.quadrants = (quadrant,)
        return self.env.reset(seed=seed)

    def step(self, action):
        obs, _, term, trunc, info = self.env.step(action)
        return obs, 10.*float((term or trunc) and info['success']), term, trunc, info


def train(parent, envs, start, *, lift_only=False):
    folder = OUTPUT/'lift-ppo' if lift_only else OUTPUT
    folder.mkdir(parents=True, exist_ok=True)
    with cpu_slot():
        batch = DummyVecEnv([lambda:FixedNative(start) for _ in envs])
        history = read(folder/'training.json') if (folder/'training.json').exists() else []
        if history:
            model = PPO.load(folder/history[-1]['checkpoint'], env=batch, device='cpu')
        else:
            model = PPO(LiftCalibrationPolicy if lift_only else LocalRotationPolicy, batch, policy_kwargs=parent.policy_kwargs, seed=SEED,
                        n_steps=BLOCK//len(envs), batch_size=400, n_epochs=4, gamma=1., gae_lambda=1.,
                        learning_rate=1.2e-4, target_kl=.025, ent_coef=.001, device='cpu')
            missing, extra = model.policy.load_state_dict(parent.policy.state_dict(), strict=not lift_only)
            if lift_only:
                if set(missing) != {'lift_offset','lift_log_gain'} or extra:
                    raise ValueError('Lift calibration changed an inherited PPO parameter')
                write(folder/'transfer-check.json', check_transfer(parent, model, batch.reset()))
            # A new Monte Carlo critic predicts the binary deadline outcome.
            with torch.no_grad():
                for p in model.policy.value_net.parameters():
                    p.zero_()
                for p in model.policy.mlp_extractor.pose_value[-1].parameters():
                    p.zero_()
        if not lift_only:
            model.policy.requires_grad_(True)
    try:
        while model.num_timesteps < LIMIT and not (history and history[-1].get('passed')):
            with cpu_slot():
                model.set_random_seed(SEED+500_000+model.num_timesteps)
                model.set_env(batch, force_reset=True)
                stats = Stats()
                model.learn(BLOCK, reset_num_timesteps=False, callback=stats, log_interval=None)
                counts = stats.by_lesson['native']
                if counts['episodes'] != BLOCK//150:
                    raise ValueError('Missing fixed-start training episodes')
                checkpoint = folder/f'candidate-{model.num_timesteps}.zip'
                save(model, checkpoint)
                one = score_batch(model, envs[:1], [start], SEED, True)[0]
                row = dict(steps=model.num_timesteps, checkpoint=checkpoint.name, training=counts, deterministic=one)
                if lift_only:
                    gain, offset = model.policy.calibration()
                    row.update(lift_gain=gain.item(), lift_offset=offset.item())
            if one['finished'] and history and history[-1]['deterministic']['finished']:
                trials = repeats(model, envs, start, 32, SEED+600_000+model.num_timesteps)
                row['confirmation'] = trials
                row['passed'] = sum(s['finished'] for s in trials) >= 16
            history.append(row)
            write(folder/'training.json', history)
            print('fixed native', model.num_timesteps, counts['finished'], '/32 training; deterministic', one['final'], flush=True)
        checkpoint = folder/history[-1]['checkpoint']
        with cpu_slot():
            evaluate(folder, 'state', model, checkpoint, 'development', 12, manage_selection=False)
        trials = repeats(model, envs, start, 32, SEED+800_000)
        write(folder/'done.json', dict(steps=model.num_timesteps, training_start=start,
              fixed_start_passed=history[-1].get('passed', False), final_stochastic=trials,
              final_stochastic_finishes=sum(s['finished'] for s in trials),
              native_development=read(folder/f'development-{model.num_timesteps}.json')['finished'],
              qualification_opened=False))
    finally:
        batch.close()


def trace_fixed(model, checkpoint, start):
    env = make_env('state', False, critic_clock=True)
    try:
        quadrant, seed = start
        env.unwrapped.quadrants = (quadrant,)
        obs, _ = env.reset(seed=seed)
        ticks = []
        for tick in range(150):
            with torch.no_grad():
                tensor = model.policy.obs_to_tensor(obs)[0]
                distribution = model.policy.get_distribution(tensor)
                action = distribution.mode()[0].cpu().numpy()
                raised = distribution.lift.probs.item()
            obs, _, term, trunc, info = env.step(action)
            if (term or trunc) != (tick == 149):
                raise ValueError('Unexpected native trace deadline')
            ticks.append(dict(raise_probability=raised, command=action.tolist(), contact=bool(info['contact']),
                              overlap=float(info['overlap']), displacement_cm=100*info['displacement']))
        return dict(checkpoint_sha256=sha(checkpoint), seed=seed, quadrant=quadrant, ticks=ticks,
                    lower_ticks=sum(v['command'][2] < 0 for v in ticks), contact_ticks=sum(v['contact'] for v in ticks),
                    final=ticks[-1]['overlap'])
    finally:
        env.close()


def compare_sampling():
    start = read(OUTPUT/'screen.json')['selected']
    if start is None:
        return
    dest = OUTPUT/'sampling'
    sources = [('parent', PARENT)]
    if (OUTPUT/'done.json').exists():
        step = read(OUTPUT/'done.json')['steps']
        sources.append(('candidate', OUTPUT/f'candidate-{step}.zip'))
    with cpu_slot():
        envs = [native_env() for _ in range(4)]
    try:
        for label, checkpoint in sources:
            with cpu_slot():
                model = PPO.load(checkpoint, device='cpu')
            for component in ('lift', 'xy'):
                result = dest/f'{label}-{component}.json'
                if result.exists() and read(result)['sha256'] == sha(checkpoint):
                    continue
                rows = repeats(model, envs, start, 32, SEED+800_000, sampling=component)
                write(result, dict(sha256=sha(checkpoint), sampled_component=component, seed=start[1], rows=rows,
                                   contacted=sum(v['contact_ticks'] > 0 for v in rows),
                                   finished=sum(v['finished'] for v in rows)))
    finally:
        for env in envs:
            env.close()


def native_transfer():
    folders = [p for p in (OUTPUT, OUTPUT/'lift-ppo') if (p/'protocol.json').exists()]
    for folder in folders:
        registration = folder/'diagnostics'/'final-native-comparison-plan.json'
        plan = dict(checkpoint_from='fixed native reset study stopping rule', parent=str(PARENT), parent_sha256=sha(PARENT),
                    seed_base=1_389_000_000, per_quadrant=12, primary='90% footprint overlap at the 150th decision',
                    selection='Score the stopping checkpoint once, paired with its parent on the same 48 previously used comparison starts. The 40 qualification starts stay reserved.')
        if registration.exists() and read(registration) != plan:
            raise ValueError('Native transfer registration changed')
        if not registration.exists():
            write(registration, plan)
    for folder in folders:
        if (folder/'done.json').exists():
            stop = read(folder/'done.json')
            if stop.get('training_start'):
                replicate(folder/f"candidate-{stop['steps']}.zip")


def nearby_transfer():
    """Select fresh native neighbors by reset geometry before scoring either actor."""
    start = read(OUTPUT/'screen.json')['selected']
    if start is None:
        return
    quadrant, training_seed = start
    dest = OUTPUT/'transfer'
    registry = dest/'neighborhood.json'
    with cpu_slot():
        envs = [native_env() for _ in range(4)]
    try:
        if not registry.exists():
            env = envs[0]
            env.unwrapped.quadrants = (quadrant,)
            def geometry(seed):
                env.reset(seed=seed)
                world = env.unwrapped
                xy, yaw = world.block_pose
                return np.r_[(world.goal_xy-xy)/.10, (world.tip[:2]-xy)/.15, world.tip[2]/.08,
                             np.sin(yaw)/.7, np.cos(yaw)/.7, world.goal_xy/.30]
            with cpu_slot():
                reference = geometry(training_seed)
                distances = [(float(np.linalg.norm(geometry(seed)-reference)), seed)
                             for seed in range(SEED+900_000, SEED+900_512)]
            nearest = sorted(distances)[:16]
            write(registry, dict(training_seed=training_seed, quadrant=quadrant, pool_size=len(distances),
                  scales='10 cm relative goal, 15 cm relative tip XY, 8 cm tip height, 0.7 sine/cosine yaw, 30 cm absolute goal',
                  starts=[dict(seed=s, distance=d) for d,s in nearest]))
        chosen = read(registry)
        if (chosen['quadrant'], chosen['training_seed']) != (quadrant, training_seed):
            raise ValueError('Neighborhood belongs to a different native reset')
        sources = [('parent', PARENT)]
        if (OUTPUT/'done.json').exists():
            step = read(OUTPUT/'done.json')['steps']
            sources.append(('candidate', OUTPUT/f'candidate-{step}.zip'))
        calibrated = OUTPUT/'lift-ppo'
        if (calibrated/'done.json').exists():
            step = read(calibrated/'done.json')['steps']
            sources.append(('learned-lift', calibrated/f'candidate-{step}.zip'))
        for label, checkpoint in sources:
            result = dest/f'{label}.json'
            trace = dest/f'{label}-fixed-trace.json'
            with cpu_slot():
                model = PPO.load(checkpoint, device='cpu')
                if not trace.exists() or read(trace)['checkpoint_sha256'] != sha(checkpoint):
                    write(trace, trace_fixed(model, checkpoint, (quadrant, training_seed)))
            seeds = [v['seed'] for v in chosen['starts']]
            if result.exists():
                prior = read(result)
                if prior['sha256'] != sha(checkpoint) or [v['seed'] for v in prior['rows']] != seeds:
                    raise ValueError('Neighborhood checkpoint or seeds changed')
                continue
            rows = []
            for pos in range(0, len(seeds), len(envs)):
                with cpu_slot():
                    rows.extend(score_batch(model, envs, [(quadrant,s) for s in seeds[pos:pos+len(envs)]], SEED, True))
            write(result,dict(sha256=sha(checkpoint), finished=sum(v['finished'] for v in rows), rows=rows))
    finally:
        for env in envs:
            env.close()


def main(lift_only=False):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    plan = dict(parent=str(PARENT), parent_sha256=sha(PARENT), first_native_seed_base=SEED, max_screened=256,
                choose='First training start with at most 55% initial overlap and at least 18 degrees initial yaw error where stochastic PPO finishes, deterministic PPO fails, and another of eight new stochastic attempts finishes.',
                reward='10 for 90% final overlap at decision 150, zero at every other step. Undiscounted Monte Carlo advantages and standard clipped PPO.',
                budget_decisions=LIMIT, solved='two consecutive deterministic finishes at 4800-decision checks and at least 16/32 fresh stochastic repeats',
                transfer='score the stopping checkpoint once on the standard 12 development starts; no qualification on the basis of this single-start experiment')
    if (OUTPUT/'protocol.json').exists() and read(OUTPUT/'protocol.json') != plan:
        raise ValueError('Existing native reset study has a different registration')
    if not (OUTPUT/'protocol.json').exists():
        write(OUTPUT/'protocol.json', plan)
    folder = OUTPUT/'lift-ppo' if lift_only else OUTPUT
    if lift_only:
        lift_plan = dict(**plan, actor_update='PPO updates two global coefficients on the learned state-dependent lift log odds. The two XY distributions stay fixed. Actor behavior matches the parent at initialization.',
                         coefficients='gain=exp(150*w) capped between exp(-2) and exp(1); offset=150*b; initialized at w=b=0')
        if (folder/'protocol.json').exists() and read(folder/'protocol.json') != lift_plan:
            raise ValueError('Existing lift repair has a different registration')
        if not (folder/'protocol.json').exists():
            write(folder/'protocol.json', lift_plan)
    if (folder/'done.json').exists():
        return
    with cpu_slot():
        parent = PPO.load(PARENT, device='cpu')
        envs = [native_env() for _ in range(4)]
    try:
        screen = OUTPUT/'screen.json'
        if not screen.exists() or not read(screen)['complete']:
            select_start(parent, envs)
        start = read(screen)['selected']
        if start is None:
            write(folder/'done.json', dict(training_start=None, steps=0, qualification_opened=False))
            return
        baseline = OUTPUT/'parent-fixed.json'
        if not baseline.exists():
            rows = repeats(parent, envs, start, 32, SEED+800_000)
            write(baseline, dict(start=start, finished=sum(s['finished'] for s in rows), rows=rows))
        print('native practice seed', start, 'parent stochastic', read(baseline)['finished'], '/32', flush=True)
        train(parent, envs, start, lift_only=lift_only)
    finally:
        for env in envs:
            env.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    diagnostics = parser.add_mutually_exclusive_group()
    diagnostics.add_argument('--nearby-transfer', action='store_true')
    diagnostics.add_argument('--action-sampling', action='store_true')
    diagnostics.add_argument('--native-transfer', action='store_true')
    diagnostics.add_argument('--learn-lift', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.native_transfer:
        native_transfer()
    elif args.action_sampling:
        compare_sampling()
    elif args.nearby_transfer:
        nearby_transfer()
    else:
        with Path('runs/mujoco-pusht/direct15/direct-teachers-v2/state-supervisor.lock').open('a') as supervisor:
            fcntl.flock(supervisor, fcntl.LOCK_EX)
            main(lift_only=args.learn_lift)

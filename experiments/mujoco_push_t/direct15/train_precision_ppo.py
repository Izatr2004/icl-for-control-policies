"""Train and score sim-state PPO on the original 15-second direct motor benchmark."""
import argparse
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.utils import FloatSchedule
from stable_baselines3.common.vec_env import DummyVecEnv

from benchmark import write
from direct_task import placement_errors
from ppo import save
from precision_policy import LocalRotationPolicy, PrecisionPolicy
from precision_starts import LESSONS, PrecisionReward, PrecisionStarts, RotationReward
from train_motor_ppo import ROOT, evaluate, make_env, sha


PARENT = ROOT / "state-curriculum" / "candidate-3638400.zip"
OUTPUT = ROOT / "state-precision"
BLOCK = 4_800
BUDGET = 768_000
CHECKS = (24_000, 48_000, 96_000, 144_000, 192_000, 288_000, 384_000, 480_000, 576_000, 672_000, BUDGET)
SCHEDULE = ((0, (.30, .05, .20, .30, .15)), (96_000, (.40, .05, .15, .25, .15)),
            (288_000, (.65, .04, .10, .13, .08)), (480_000, (1., 0., 0., 0., 0.)))
ROTATION_SCHEDULE = ((0, (.16, .04, .12, .60, .08)), (144_000, (.30, .04, .14, .40, .12)),
                     (288_000, (.60, .04, .12, .16, .08)), (480_000, (1., 0., 0., 0., 0.)))
MOTION_SCHEDULE = ((0, .35, 0.), (96_000, .50, .25), (192_000, .70, .55), (288_000, 1., 1.))
TRAIN_SEED = 841_000_000


def probe_lessons(model, dest, checkpoint):
    """Matched diagnostic seeds are independent of training and the native scorecards."""
    digest = sha(checkpoint)
    if dest.exists():
        if json.loads(dest.read_text())["checkpoint_sha256"] != digest:
            raise ValueError("Lesson scorecard belongs to a different checkpoint")
        return
    reports = {}
    task = PrecisionStarts([1, 0, 0, 0, 0])
    env = make_env("state", False, reset_task=task, critic_clock=True)
    try:
        for k, lesson in enumerate(LESSONS[1:], 1):
            task.set_probabilities(np.eye(len(LESSONS))[k])
            rows = []
            for i in range(8):
                quadrant = i % 4 + 1
                seed = 1_344_000_000 + 10_000 * k + 100 * quadrant + i // 4
                env.unwrapped.quadrants = (quadrant,)
                obs, _ = env.reset(seed=seed)
                initial = placement_errors(env.unwrapped)
                peak = task.initial_overlap
                for tick in range(150):
                    action, _ = model.predict(obs, deterministic=True)
                    obs, _, term, trunc, info = env.step(action)
                    if (term or trunc) != (tick == 149):
                        raise RuntimeError("Unexpected diagnostic horizon")
                    peak = max(peak, info["peak"])
                final = placement_errors(env.unwrapped)
                rows.append(dict(seed=seed, quadrant=quadrant, initial_overlap=task.initial_overlap,
                                 final=info['overlap'], finished=bool(info['success']), peak=peak,
                                 initial_cm=100*initial[0], initial_deg=np.rad2deg(initial[1]),
                                 final_cm=100*final[0], final_deg=np.rad2deg(final[1])))
            reports[lesson] = dict(finished=sum(r['finished'] for r in rows), rows=rows)
            print(f"{lesson} {reports[lesson]['finished']}/8", flush=True)
    finally:
        env.close()
    write(dest, dict(checkpoint_sha256=digest, steps=model.num_timesteps, lessons=reports))


def trace_turns(checkpoint):
    """Distinguish missing contact, ineffective turns, and turns that leave the center displaced."""
    dest = OUTPUT/'turn-traces'/f'{checkpoint.parent.name}-{checkpoint.stem}.json'
    digest = sha(checkpoint)
    if dest.exists() and read(dest)['checkpoint_sha256'] == digest:
        return
    model = PPO.load(checkpoint, device='cpu')
    env = make_env('state', False, reset_task=PrecisionStarts([0, 0, 0, 1, 0]), critic_clock=True)
    rows = []
    try:
        for deterministic in (True, False):
            for i in range(16):
                q = i % 4 + 1
                env.unwrapped.quadrants = (q,)
                seed = 1_345_000_000 + 100*q + i//4
                torch.manual_seed(seed)
                obs, _ = env.reset(seed=seed)
                _, angle = placement_errors(env.unwrapped)
                best_deg = initial_deg = float(np.rad2deg(angle))
                start_xy = env.unwrapped.block_pose[0]
                contact = low = 0
                max_cm = 0.
                min_center_at_yaw = None
                for _ in range(150):
                    action, _ = model.predict(obs, deterministic=deterministic)
                    obs, _, _, _, info = env.step(action)
                    distance, angle = placement_errors(env.unwrapped)
                    degrees = np.rad2deg(angle)
                    best_deg = min(best_deg, degrees)
                    contact += int(info['contact'])
                    low += int(action[2] < 0.)
                    max_cm = max(max_cm, 100*np.linalg.norm(env.unwrapped.block_pose[0]-start_xy))
                    if degrees < 8.:
                        min_center_at_yaw = 100*distance if min_center_at_yaw is None else min(min_center_at_yaw, 100*distance)
                rows.append(dict(deterministic=deterministic, seed=seed, initial_deg=initial_deg, best_deg=best_deg,
                                 final_deg=degrees, contact_ticks=contact, low_ticks=low, max_block_travel_cm=max_cm,
                                 best_center_cm_within_8deg=min_center_at_yaw, finished=bool(info['success'])))
    finally:
        env.close()
    write(dest, dict(checkpoint_sha256=digest, rows=rows))


@contextmanager
def cpu_slot():
    limit = .625 * len(os.sched_getaffinity(0))
    with Path('.local/teacher-numerical-cpu.lock').open('a') as lock:
        while True:
            if os.getloadavg()[0] < limit:
                # A blocking waiter can acquire the next slot between PPO rollouts.
                fcntl.flock(lock, fcntl.LOCK_EX)
                if os.getloadavg()[0] < limit:
                    break
                fcntl.flock(lock, fcntl.LOCK_UN)
            time.sleep(15)
        yield


def check_transfer(parent, model, observations):
    with torch.no_grad():
        tensors = model.policy.obs_to_tensor(observations)[0]
        target = parent.policy.get_distribution(tensors)
        actions = target.sample()
        result = model.policy.get_distribution(tensors)
        torch.testing.assert_close(result.mode(), target.mode(), rtol=0., atol=1e-6)
        torch.testing.assert_close(result.log_prob(actions), target.log_prob(actions), rtol=0., atol=1e-6)
        torch.testing.assert_close(parent.policy.predict_values(tensors), model.policy.predict_values(tensors),
                                   rtol=0., atol=1e-6)
        _, _, sampled_logp = model.policy(tensors)
        if not torch.isfinite(sampled_logp).all():
            raise ValueError('Nonfinite motor log probability')
    return dict(states=len(actions), motor_mode_preserved=True, sampled_log_density_preserved=True,
                critic_preserved=True, tolerance=1e-6)


def check_native(model, task=None):
    standard = make_env('state', False, critic_clock=True)
    native_task = PrecisionStarts([1, 0, 0, 0, 0]) if task is None else task
    fast = make_env('state', False, reset_task=native_task, critic_clock=True)
    max_state_error = 0.
    try:
        for q in (1, 3):
            standard.unwrapped.quadrants = fast.unwrapped.quadrants = (q,)
            obs, _ = standard.reset(seed=1_346_000_000+q)
            other, _ = fast.reset(seed=1_346_000_000+q)
            for tick in range(150):
                for key in obs:
                    np.testing.assert_allclose(obs[key], other[key], atol=1e-5, rtol=0.)
                action, _ = model.predict(obs, deterministic=True)
                obs, _, end, trunc, info = standard.step(action)
                other, _, other_end, other_trunc, alt = fast.step(action)
                max_state_error = max(max_state_error, float(np.abs(obs['state']-other['state']).max()))
                if ((end or trunc) != (tick == 149) or (end, trunc) != (other_end, other_trunc)
                        or info['success'] != alt['success'] or info['contact'] != alt['contact']
                        or abs(info['overlap']-alt['overlap']) > 1e-6):
                    raise ValueError('Native reset, dynamics or success mismatch')
            np.testing.assert_allclose(obs['state'], other['state'], atol=1e-5, rtol=0.)
    finally:
        standard.close()
        fast.close()
    return dict(episodes=2, decisions=300, max_state_error=max_state_error)


class Stats(BaseCallback):
    def __init__(self):
        super().__init__()
        self.by_lesson = {key: dict(episodes=0, finished=0, initially_successful=0, corrected=0) for key in LESSONS}

    def _on_step(self):
        for done, info in zip(self.locals['dones'], self.locals['infos']):
            if done:
                counts = self.by_lesson[info['precision_start']]
                counts['episodes'] += 1
                counts['finished'] += int(info['success'])
                counts['initially_successful'] += int(info['initial_overlap'] >= .9)
                counts['corrected'] += int(info['success'] and info['initial_overlap'] < .9)
                if 'ppo_predecessor_start' in info:
                    counts['restored'] = counts.get('restored', 0) + int(info['ppo_predecessor_start'])
                    counts['restored_finished'] = counts.get('restored_finished', 0) + int(info['ppo_predecessor_start'] and info['success'])
        return True


def read(path):
    return json.loads(path.read_text())


def tune_native_actor(model):
    if type(model.policy) is not LocalRotationPolicy:
        raise ValueError('Native fine-tuning expects the local state PPO')
    model.policy.action_net.requires_grad_(True)
    model.policy.mlp_extractor.policy_net.requires_grad_(True)
    model.policy.log_std.requires_grad_(True)
    model.learning_rate = 5e-5
    model.lr_schedule = FloatSchedule(model.learning_rate)


def replicate(checkpoint):
    plan = read(checkpoint.parent/'protocol.json')
    parent = Path(plan['parent'])
    digest = sha(checkpoint)
    evaluated = read(checkpoint.parent/f'development-{int(checkpoint.stem.removeprefix("candidate-"))}.json')
    if evaluated['checkpoint_sha256'] != digest or evaluated['episodes'] != 12 or sha(parent) != plan['parent_sha256']:
        raise ValueError('Replication source differs from the completed development comparison')
    root = checkpoint.parent/'diagnostics'/f'native-replication-{checkpoint.stem}'
    registry = root/'registration.json'
    cohort = (1_389_000_000, 12)
    design = dict(parent=str(parent), parent_sha256=sha(parent), candidate=str(checkpoint), candidate_sha256=digest,
                  seed_base=cohort[0], per_quadrant=cohort[1], cohort='fresh native starts, paired deterministic actions',
                  primary_metric='>=90% overlap at tick 150', qualification=False)
    final_plan = root.parent/'final-native-comparison-plan.json'
    if final_plan.exists():
        fixed = read(final_plan)
        if fixed.get('checkpoint_from') == 'fixed native reset study stopping rule':
            stop = read(checkpoint.parent/'done.json')
            if stop['qualification_opened'] or not stop['training_start']:
                raise ValueError('Expected a completed fixed-start diagnostic')
            expected_step = stop['steps']
        else:
            expected_step = plan['budget_additional_decisions']
        expected_name = f"candidate-{expected_step}.zip"
        if (checkpoint.name != expected_name or (checkpoint.parent/'selection.json').exists()
                or Path(fixed['parent']).resolve() != parent.resolve() or fixed['parent_sha256'] != design['parent_sha256']
                or (fixed['seed_base'], fixed['per_quadrant']) != cohort):
            raise ValueError('Checkpoint, gate or comparison cohort differs from the registered final comparison')
        design.update(cohort='same native starts previously scored for the parent, paired deterministic actions',
                      comparison_plan_sha256=sha(final_plan))
    if registry.exists() and read(registry) != design:
        raise ValueError('Registered replication comparison changed')
    if not registry.exists():
        write(registry, design)
    for label, source in (('candidate', checkpoint), ('parent', parent)):
        if label == 'parent':
            prior = parent.parent/'diagnostics'/f'native-replication-{parent.stem}'/'candidate'/'replication.json'
            if prior.is_file():
                result = read(prior)
                seeds = [cohort[0]+q*10_000+i for i in range(cohort[1]) for q in range(1,5)]
                if (result['checkpoint_sha256'] == sha(parent) and result['episodes'] == len(seeds)
                        and [x['seed'] for x in result['rows']] == seeds):
                    write(root/label/'replication.json', {**result, 'same_cohort_source':str(prior)})
                    continue
        with cpu_slot():
            actor = PPO.load(source, device='cpu')
        complete = False
        while not complete:
            with cpu_slot():
                complete = evaluate(root/label, 'state', actor, source, 'replication', 8,
                                    manage_selection=False, replication=cohort)
            time.sleep(.25)


def train(folder, rotation=False, restarts_from=None, motion_from=None):
    latest = folder/'latest.zip'
    native_handoff = folder/'native-handoff.json'
    schedule = ROTATION_SCHEDULE if rotation else SCHEDULE
    source = PARENT
    seed = TRAIN_SEED
    budget = BUDGET
    continuation = restarts_from or motion_from
    if continuation:
        source_dir = ROOT/('state-rotation-restarts' if motion_from else 'state-rotation')
        if continuation.parent.resolve() != source_dir.resolve() or not continuation.match('candidate-*.zip'):
            raise ValueError(f'Use a saved candidate from {source_dir}')
        source = source_dir/continuation.name
    if motion_from:
        from achieved_motion_starts import AchievedMotionStarts
        catalog_path = source.parent/'diagnostics'/'achieved-motion'/'motion-catalog.json'
        catalog = read(catalog_path)
        if catalog['source_sha256'] != sha(source):
            raise ValueError('The motion catalog did not come from the selected PPO')
        schedule = tuple((step, (native, 1.-native)) for step, native, _ in MOTION_SCHEDULE)
        budget, seed = 384_000, 852_000_000
    elif restarts_from:
        from turn_restarts import RestartPractice, TurnRestarts
        base_step = int(source.stem.removeprefix('candidate-'))
        active = next(p for s,p in reversed(ROTATION_SCHEDULE) if s <= base_step)
        schedule = ((0, active),) + tuple((s-base_step, p) for s,p in ROTATION_SCHEDULE if s > base_step)
        budget, seed = min(480_000, BUDGET-base_step), 847_000_000
        if base_step >= ROTATION_SCHEDULE[-1][0] or budget <= schedule[-1][0]+24_000:
            raise ValueError('Choose a rotation checkpoint with room for practice and native transfer')
    checks = tuple(sorted({s for s in CHECKS if s <= budget} | {budget}))
    with cpu_slot():
        if (folder/'done.json').exists():
            return
        if motion_from:
            tasks = [AchievedMotionStarts(catalog['entries'], 1.-schedule[0][1][0]) for _ in range(4)]
        elif restarts_from:
            bank = TurnRestarts(seed+1)
            tasks = [RestartPractice(schedule[0][1], bank) for _ in range(4)]
        else:
            tasks = [PrecisionStarts(schedule[0][1], small_corrections=True, rotation_practice=rotation) for _ in range(4)]
        def training_env(task):
            raw = make_env('state', False, reset_task=task, critic_clock=True)
            return RotationReward(raw, task) if rotation and not motion_from else PrecisionReward(raw)
        env = DummyVecEnv([lambda t=t: training_env(t) for t in tasks])
        try:
            protocol = dict(parent=str(source), parent_sha256=sha(source), parent_training_decisions=3_638_400,
                            parent_development='highest finish count, then reach count, then final overlap among prior saved development checks',
                            reset_types=LESSONS, schedule=schedule, budget_additional_decisions=budget,
                            development_checks=checks, training_seed=seed, horizon=150, control_hz=10,
                            development_base=1_320_000_000, qualification_base=1_330_000_000,
                            promotion='9/12 native development finishes; at least 24000 consecutive native training decisions before freeze; one independent 40-seed test; strong >=32/40',
                            demonstrations=0, planner_calls=0, fresh_adam=True, standard_on_policy_ppo=True)
            if rotation:
                protocol.update(actor='frozen native PPO plus learned local direct motor correction from three measured T and target landmarks',
                                training_reward='angular progress tolerates up to 6 cm center drift on turn practice; native success bonus on every reset type',
                                special_starts='turn practice samples both signs, center and pivot displacements, and perimeter positions independent of turn sign',
                                learning_rate=.0004, previous_pilot='state-precision', learning_rule='ordinary clipped PPO; no action targets')
            if continuation:
                parent_step = int(source.stem.removeprefix('candidate-'))
                score = read(source.parent/f'development-{parent_step}.json')
                if score['episodes'] != 12 or score['checkpoint_sha256'] != sha(source):
                    raise ValueError('Continuation needs a verified development checkpoint')
                parent_plan = read(source.parent/'protocol.json')
                protocol.update(parent_training_decisions=parent_plan['parent_training_decisions']+parent_step,
                                parent_development=f'fixed {source.parent.name} checkpoint after {parent_step} decisions',
                                fresh_adam=False, previous_pilot=source.parent.name)
                if restarts_from:
                    # Preserve the registered description when resuming this experiment.
                    protocol.update(parent_development=f'fixed rotation checkpoint after {parent_step} decisions',
                                    restart_practice='Half of eligible practice starts can restore an unsolved state from this run’s own previously collected rollout before a success or a close angular correction. No stored actions. Native training and all scored cohorts use zero restorations.')
                else:
                    protocol.update(schedule=MOTION_SCHEDULE, reset_types=['native','achieved motion'],
                                    schedule_columns=['additional decisions','native probability','random arm probability on practice starts'],
                                    catalog_sha256=sha(catalog_path), source_collection_episodes=catalog['collection_episodes'],
                                    training_reward='joint center and orientation progress plus true native success at the deadline for every start',
                                    native_actor_tuning='only after 100% original resets, enable all PPO motor weights at learning rate 0.00005',
                                    special_starts='Goal and target yaw are native. Practice starts reconstruct the relative displacement and rotation of an actual prior PPO movement. Block velocity starts at zero. Stored measurements contain no actions. All new actions are sampled on-policy.')
            registered = folder/'protocol.json'
            if registered.exists() and read(registered) != json.loads(json.dumps(protocol)):
                raise ValueError('Existing study registration differs')
            if not registered.exists():
                write(registered, protocol)
            if latest.exists():
                model = PPO.load(latest, env=env, device='cpu')
                if restarts_from:
                    for task in tasks:
                        task.bank = model.turn_bank
            else:
                parent = PPO.load(source, device='cpu')
                if continuation:
                    if type(parent.policy) is not LocalRotationPolicy:
                        raise ValueError('Expected the frozen-base rotation PPO')
                    model = PPO.load(source, env=env, device='cpu')
                    model.num_timesteps = 0
                    if restarts_from:
                        model.turn_bank = bank
                else:
                    model = PPO(LocalRotationPolicy if rotation else PrecisionPolicy, env, device='cpu', seed=seed, n_steps=600, batch_size=200,
                                n_epochs=4, learning_rate=4e-4 if rotation else 1.5e-4, gamma=.995, gae_lambda=.96, clip_range=.18,
                                target_kl=.025, ent_coef=.003, policy_kwargs=parent.policy_kwargs)
                    model.policy.start_from_ppo(parent.policy)
                reset = env.reset()
                transfer = check_transfer(parent, model, reset)
                native_task = AchievedMotionStarts(catalog['entries'], practice_fraction=0.) if motion_from else None
                native_check = check_native(model, native_task)
                save(model, latest)
                reloaded = PPO.load(latest, device='cpu')
                check_transfer(parent, reloaded, reset)
                write(folder/'checks.json', dict(transfer=transfer, save_load=True, native=native_check))
                print(f'Validated PPO transfer and native dynamics: {native_check}', flush=True)
        except BaseException:
            env.close()
            raise

    try:
        while True:
            step = model.num_timesteps
            selected = folder/'selection.json'
            if selected.exists():
                with cpu_slot():
                    checkpoint = folder/read(selected)['checkpoint']
                    frozen = PPO.load(checkpoint, device='cpu')
                    evaluate(folder, 'state', frozen, checkpoint, 'qualification', 40)
                break
            handoff = read(native_handoff)['additional_decisions'] if native_handoff.exists() else schedule[-1][0]
            if step in checks or step == handoff + 24_000:
                candidate = folder/f'candidate-{step}.zip'
                if not candidate.exists():
                    if restarts_from:
                        save(model, candidate, exclude=['turn_bank'])
                    else:
                        shutil.copyfile(latest, candidate.with_suffix('.tmp'))
                        candidate.with_suffix('.tmp').replace(candidate)
                with cpu_slot():
                    evaluate(folder, 'state', model, candidate, 'development', 12, manage_selection=False)
                    result = read(folder/f'development-{step}.json')
                    if result['finished'] >= 9:
                        if step >= handoff + 24_000:
                            write(selected, dict(steps=step, checkpoint=candidate.name, sha256=sha(candidate),
                                                 development_finishes=result['finished']))
                            continue
                        if step < handoff:
                            handoff = step
                            write(native_handoff, dict(additional_decisions=step, development_finishes=result['finished']))
                    if step in (24_000, 96_000, 288_000, 480_000, budget):
                        probe_lessons(model, folder/f'lessons-{step}.json', candidate)
            if step >= budget:
                write(folder/'done.json', dict(steps=step, qualified=False, status='budget exhausted', qualification_opened=False))
                break
            if (folder/'handoff.json').exists():
                print(f'Preserved checkpoint at {step:,} decisions for experiment handoff', flush=True)
                break
            probabilities = schedule[-1][1] if step >= handoff else next(p for s, p in reversed(schedule) if s <= step)
            with cpu_slot():
                if motion_from and step >= handoff and not model.policy.log_std.requires_grad:
                    tune_native_actor(model)
                    if not (folder/'native-actor-tuning.json').exists():
                        write(folder/'native-actor-tuning.json', dict(additional_decisions=step, native_probability=1., learning_rate=model.learning_rate))
                for task in tasks:
                    if motion_from:
                        task.practice_fraction = 0. if step >= handoff else 1.-probabilities[0]
                        task.random_arm_fraction = next(frac for start, _, frac in reversed(MOTION_SCHEDULE) if start <= step)
                    else:
                        task.set_probabilities(probabilities)
                        if restarts_from:
                            task.collect = step < handoff
                model.set_random_seed(seed + step)
                model.set_env(env, force_reset=True)
                stats = Stats()
                start = time.monotonic()
                model.learn(BLOCK, reset_num_timesteps=False, callback=stats, log_interval=None)
                seconds = time.monotonic() - start
                if sum(row['episodes'] for row in stats.by_lesson.values()) != BLOCK//150:
                    raise ValueError('Missing full-horizon training episodes')
                if step >= handoff and (stats.by_lesson['native']['episodes'] != BLOCK//150 or
                                         any(row.get('restored', 0) for row in stats.by_lesson.values())):
                    raise ValueError('Native-only phase used a practice reset')
                metrics = {k:float(v) for k,v in model.logger.name_to_value.items() if k.startswith('train/') and np.isscalar(v)}
                if not all(np.isfinite(list(metrics.values()))):
                    raise ValueError('Nonfinite PPO optimization metrics')
                save(model, latest)
                update = dict(additional_decisions=model.num_timesteps, seconds=seconds, by_lesson=stats.by_lesson, metrics=metrics)
                if restarts_from:
                    update['stored_by_quadrant_sign_event'] = {str(k):len(v) for k,v in model.turn_bank.buckets.items()}
                write(folder/'updates'/f'{model.num_timesteps:09d}.json', update)
                print(f"{model.num_timesteps:,} decisions in new run; training finishes by reset type "
                      f"{[(k, v['finished'], v['episodes']) for k, v in stats.by_lesson.items()]}", flush=True)
            # Let another numerical job waiting on Clifford acquire the shared slot.
            time.sleep(.25)
    finally:
        env.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent-probe', action='store_true')
    parser.add_argument('--trace-turns', type=Path)
    parser.add_argument('--rotation', action='store_true')
    parser.add_argument('--restarts-from', type=Path)
    parser.add_argument('--motion-from', type=Path)
    parser.add_argument('--skip-if-parent-qualified', action='store_true')
    parser.add_argument('--replicate', type=Path)
    args = parser.parse_args()
    folder = OUTPUT
    if args.motion_from:
        folder = ROOT/'state-achieved-motion'
    elif args.restarts_from:
        folder = ROOT/'state-rotation-restarts'
    elif args.rotation:
        folder = ROOT/'state-rotation'
    folder.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    if args.trace_turns:
        with cpu_slot():
            trace_turns(args.trace_turns)
        raise SystemExit(0)
    if args.replicate:
        replicate(args.replicate)
        raise SystemExit(0)
    with (ROOT.parent/'direct-teachers-v2'/'state-supervisor.lock').open('a') as supervisor:
        fcntl.flock(supervisor, fcntl.LOCK_EX)
        if args.skip_if_parent_qualified:
            if not args.motion_from:
                parser.error('--skip-if-parent-qualified needs a motion-practice continuation')
            previous = args.motion_from.parent/'done.json'
            if previous.exists() and read(previous).get('qualified') is True:
                print('The preceding sim-state PPO passed qualification.', flush=True)
                raise SystemExit(0)
        if args.parent_probe:
            with cpu_slot():
                probe_lessons(PPO.load(PARENT, device='cpu'), OUTPUT/'parent-lessons.json', PARENT)
        else:
            train(folder, args.rotation or bool(args.restarts_from or args.motion_from), args.restarts_from, args.motion_from)

"""Practice predecessors of real turns encountered in the PPO teacher's own training episodes."""
from collections import deque

import mujoco
import numpy as np

from env import TARGET_YAW, footprint
from motor_arrivals import STATE, quadrant
from precision_starts import PrecisionStarts


def signed_error(world):
    delta = world.block_pose[1] - TARGET_YAW
    return float(np.arctan2(np.sin(delta), np.cos(delta)))


def restore_entry(task, entry):
    world = task.unwrapped
    goal, source_angle, source_overlap, state = entry
    world.goal_xy = goal.copy()
    world.goal_shape = footprint(goal, TARGET_YAW)
    mujoco.mj_setState(world.model, world.data, state, STATE)
    world.data.time = 0.
    mujoco.mj_forward(world.model, world.data)
    world._elapsed_steps = 0
    world.pre_step()
    world.post_step()
    task.start = world.block_pose[0].copy()
    task.initial_overlap = float(world.overlap)
    if (abs(task.initial_overlap-source_overlap) > 1e-5 or abs(signed_error(world)-source_angle) > 1e-5
            or task.initial_overlap >= .90):
        raise ValueError('Restored state differs from its unsolved PPO predecessor')
    return task.observe(world.compute_observation()), world.get_reset_info()


class TurnRestarts:
    def __init__(self, seed, capacity=40):
        self.rng = np.random.default_rng(seed)
        self.capacity = capacity
        self.buckets = {}
        self.counts = {}

    def record(self, goal, event, tier, sample):
        _, angle, overlap, _, state = sample
        key = (quadrant(goal), int(angle >= 0), event, tier)
        bucket = self.buckets.setdefault(key, [])
        count = self.counts.get(key, 0) + 1
        self.counts[key] = count
        slot = len(bucket) if len(bucket) < self.capacity else int(self.rng.integers(count))
        entry = (goal.copy(), angle, overlap, state)
        if slot == len(bucket) and slot < self.capacity:
            bucket.append(entry)
        elif slot < self.capacity:
            bucket[slot] = entry

    def draw(self, rng, q, event):
        keys = [k for k in self.buckets if k[0] == q and k[2] == event]
        if not keys:
            return None
        tiers = sorted({k[3] for k in keys})
        weights = np.asarray([(.65, .25, .10)[t] for t in tiers])
        tier = rng.choice(tiers, p=weights/weights.sum())
        keys = [k for k in keys if k[3] == tier]
        bucket = self.buckets[keys[rng.integers(len(keys))]]
        return bucket[rng.integers(len(bucket))]


class RestartPractice(PrecisionStarts):
    def __init__(self, probabilities, bank):
        super().__init__(probabilities, small_corrections=True, rotation_practice=True)
        self.bank = bank
        self.allow_restarts = True
        self.collect = True
        self.trail = deque(maxlen=19)

    def capture(self):
        world = self.unwrapped
        state = np.empty(mujoco.mj_stateSize(world.model, STATE))
        mujoco.mj_getState(world.model, world.data, state, STATE)
        distance = np.linalg.norm(world.block_pose[0] - world.goal_xy)
        self.trail.append((self.tick, signed_error(world), float(world.overlap), distance, state))

    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        world = self.unwrapped
        self.restarted = False
        if self.allow_restarts and self.lesson in ('turn', 'combined', 'translate') and world.np_random.random() < .5:
            event = 'rotation' if self.lesson == 'turn' and world.np_random.random() < .30 else 'placement'
            entry = self.bank.draw(world.np_random, quadrant(world.goal_xy), event)
            if entry is None and self.lesson == 'turn':
                other = 'placement' if event == 'rotation' else 'rotation'
                entry = self.bank.draw(world.np_random, quadrant(world.goal_xy), other)
            if entry is not None:
                self.restarted = True
                obs, info = restore_entry(self, entry)
        self.tick = 0
        self.events = set()
        self.trail.clear()
        if not self.restarted and self.collect:
            self.capture()
        return obs, info

    def predecessors(self, event, angle):
        if event in self.events:
            return
        # Keep one unsolved predecessor per difficulty from the last 35 decisions.
        # The easiest band gives PPO a chance to experience a genuine task finish.
        recorded = False
        for tier, (low, high) in enumerate(((.82, .90), (.65, .82), (.40, .65))):
            eligible = [s for s in self.trail if 1 <= self.tick-s[0] <= 35 and low <= s[2] < high and s[3] < .075
                        and (event == 'placement' or abs(s[1])-angle >= np.deg2rad(5.))]
            if eligible:
                sample = eligible[self.unwrapped.np_random.integers(len(eligible))]
                self.bank.record(self.unwrapped.goal_xy, event, tier, sample)
                recorded = True
        if recorded:
            self.events.add(event)

    def step(self, action):
        obs, reward, end, trunc, info = super().step(action)
        self.tick += 1
        world = self.unwrapped
        if not self.restarted and self.collect:
            angle = abs(signed_error(world))
            if (self.initial_overlap < .90 and angle < np.deg2rad(8.) and
                    np.linalg.norm(world.block_pose[0]-world.goal_xy) <= .035):
                self.predecessors('rotation', angle)
            if info['success'] and self.initial_overlap < .90:
                self.predecessors('placement', angle)
            if self.tick % 2 == 0:
                self.capture()
        info['ppo_predecessor_start'] = self.restarted
        return obs, reward, end, trunc, info


def probe(checkpoint):
    import torch
    from stable_baselines3 import PPO
    from benchmark import write
    from train_motor_ppo import make_env, sha
    from train_precision_ppo import cpu_slot

    bank = TurnRestarts(1_343_100_000)
    rows = []
    with cpu_slot():
        model = PPO.load(checkpoint, device='cpu')
        task = RestartPractice([.125, 0, .125, .625, .125], bank)
        env = make_env('state', False, reset_task=task, critic_clock=True)
        try:
            for i in range(64):
                task.allow_restarts = i >= 32
                q = 1+i%4
                env.unwrapped.quadrants = (q,)
                seed = 1_343_000_000+100*q+i//4
                torch.manual_seed(seed)
                obs, _ = env.reset(seed=seed)
                for tick in range(150):
                    action, _ = model.predict(obs, deterministic=False)
                    obs, _, end, trunc, info = env.step(action)
                    if (end or trunc) != (tick == 149):
                        raise ValueError('Unexpected restored episode horizon')
                rows.append(dict(seed=seed, source=task.lesson, restored=task.restarted,
                                 initial_overlap=task.initial_overlap, finished=bool(info['success'])))
        finally:
            env.close()
    buckets = {str(k): len(v) for k, v in bank.buckets.items()}
    restored = [r for r in rows if r['restored']]
    write(checkpoint.parent/'diagnostics'/'tiered-predecessor-probe.json',
          dict(checkpoint_sha256=sha(checkpoint), stored=sum(buckets.values()), by_quadrant_sign_event=buckets,
               restored=len(restored), rows=rows))
    print(f"Stored {sum(buckets.values())} starts; restored {len(restored)}; "
          f"{sum(r['finished'] for r in restored)} restored starts finished", flush=True)


def audit_control(checkpoint):
    import io
    import json
    from pathlib import Path
    from stable_baselines3 import PPO
    from benchmark import write
    from train_motor_ppo import make_env, sha
    from train_precision_ppo import cpu_slot

    class FixedStart(PrecisionStarts):
        def reset(self, **kwargs):
            super().reset(**kwargs)
            return restore_entry(self, self.entry)

    with cpu_slot():
        raw = checkpoint.read_bytes()
        model = PPO.load(io.BytesIO(raw), device='cpu')
        diagnostics = checkpoint.parent if checkpoint.parent.name == 'diagnostics' else checkpoint.parent/'diagnostics'
        diagnostics.mkdir(exist_ok=True)
        plan = json.loads((diagnostics.parent/'protocol.json').read_text())
        parent_path = Path(plan['parent'])
        if sha(parent_path) != plan['parent_sha256']:
            raise ValueError('Control-audit parent differs from the run registration')
        parent = PPO.load(parent_path, device='cpu')
        saved = diagnostics/f'bank-source-{model.num_timesteps}.zip'
        if not saved.exists():
            saved.write_bytes(raw)
        elif saved.read_bytes() != raw:
            raise ValueError('The frozen control-audit source differs')
        report = diagnostics/f'paired-retract-{model.num_timesteps}.json'
        previous = json.loads(report.read_text()) if report.exists() else {}
        if previous and previous['sha256'] != sha(saved):
            raise ValueError('The existing control audit used a different checkpoint')
        rng = np.random.default_rng(1_343_200_000)
        buckets = {k:list(rng.permutation(len(v))) for k,v in model.turn_bank.buckets.items()}
        entries = []
        while len(entries) < 32 and any(buckets.values()):
            for key in sorted(buckets):
                if buckets[key] and len(entries) < 32:
                    idx = int(buckets[key].pop())
                    entries.append((key, idx, model.turn_bank.buckets[key][idx]))
        task = FixedStart([1, 0, 0, 0, 0])
        env = make_env('state', False, reset_task=task, critic_clock=True)
        rows = []
        try:
            for i, (key, index, entry) in enumerate(entries):
                task.entry = entry
                row = previous['rows'][i] if previous else dict(bucket=list(key), index=index, initial_overlap=entry[2])
                if row['bucket'] != list(key) or row['index'] != index:
                    raise ValueError('Paired restored-start cohort changed')
                for mode in ('retract', 'parent', 'ppo'):
                    if mode in row:
                        continue
                    obs, _ = env.reset(seed=1_343_300_000+i)
                    qvel = env.unwrapped.data.joint('push_t_joint').qvel
                    row['initial_speed_cm_s'] = 100*np.linalg.norm(qvel[:2])
                    row['initial_angular_speed_deg_s'] = abs(np.rad2deg(qvel[5]))
                    peak = env.unwrapped.overlap
                    for tick in range(150):
                        if mode == 'retract':
                            a = np.array([0., 0., 1.], np.float32)
                        else:
                            actor = parent if mode == 'parent' else model
                            a = actor.predict(obs, deterministic=True)[0]
                        obs, _, term, trunc, info = env.step(a)
                        if (term or trunc) != (tick == 149):
                            raise ValueError('Unexpected predecessor-control horizon')
                        peak = max(peak, info['peak'])
                    row[mode] = dict(final=float(info['overlap']), finished=bool(info['success']), peak=peak)
                rows.append(row)
        finally:
            env.close()
        write(report, dict(checkpoint=saved.name, sha256=sha(saved), parent_sha256=sha(parent_path), rows=rows))
        print({k:sum(r[k]['finished'] for r in rows) for k in ('ppo', 'parent', 'retract')}, len(rows), flush=True)


if __name__ == '__main__':
    import argparse
    from pathlib import Path
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--audit-control', action='store_true')
    args = parser.parse_args()
    if args.audit_control:
        audit_control(args.checkpoint)
    else:
        probe(args.checkpoint)

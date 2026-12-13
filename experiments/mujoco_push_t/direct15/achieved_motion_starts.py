"""Build reset poses from object motions the sim-state PPO actually produced. No actions are stored."""
import argparse
from collections import deque
import json
from pathlib import Path

import numpy as np
from shapely.geometry import Point
import torch
from stable_baselines3 import PPO

from benchmark import write
from direct_task import rotated
from env import SHAPE, TARGET_YAW, footprint
from precision_starts import PrecisionStarts, place_tip_at_reset
from train_motor_ppo import make_env, sha


def collect(checkpoint, path):
    from train_precision_ppo import cpu_slot
    digest = sha(checkpoint)
    if path.exists():
        if json.loads(path.read_text())['source_sha256'] != digest:
            raise ValueError('Motion catalog source changed')
        return
    entries, counts = {}, {}
    rng = np.random.default_rng(1_391_100_000)
    with cpu_slot():
        model = PPO.load(checkpoint, device='cpu')
        env = make_env('state', False, reset_task=PrecisionStarts([1, 0, 0, 0, 0]), critic_clock=True)
        try:
            for episode in range(64):
                q = episode%4+1
                seed = 1_391_000_000 + 100*q + episode//4
                torch.manual_seed(seed)
                env.unwrapped.quadrants = (q,)
                obs, _ = env.reset(seed=seed)
                world = env.unwrapped
                starts = deque(maxlen=8)
                for tick in range(150):
                    xy, yaw = world.block_pose
                    if tick%6 == 0:
                        velocity = world.data.joint('push_t_joint').qvel
                        tip = world.tip
                        local = rotated(tip[:2]-xy, -yaw)
                        if (np.linalg.norm(velocity[:2]) < .035 and abs(velocity[5]) < .30 and
                                np.linalg.norm(local) < .18 and .012 < tip[2] < .095 and
                                (tip[2] >= .048 or SHAPE.distance(Point(local)) >= .006)):
                            starts.append((tick, xy, yaw, local, tip[2]))
                    action, _ = model.predict(obs, deterministic=False)
                    obs, _, end, trunc, _ = env.step(action)
                    if (end or trunc) != (tick == 149):
                        raise ValueError('Unexpected motion-collection horizon')
                    after, heading = world.block_pose
                    for begin, origin, orientation, tip_xy, height in starts:
                        if tick+1-begin not in (4, 10, 22, 40):
                            continue
                        delta = rotated(after-origin, -orientation)
                        turn = np.arctan2(np.sin(heading-orientation), np.cos(heading-orientation))
                        degrees = abs(np.rad2deg(turn))
                        distance = np.linalg.norm(delta)
                        if distance > .16 or (degrees < 6. and distance < .010):
                            continue
                        scale = 'small' if degrees < 20. else 'medium' if degrees < 55. else 'large'
                        key = 'translation' if degrees < 6. else f'{scale}-{"positive" if turn > 0. else "negative"}'
                        count = counts.get(key, 0)+1
                        counts[key] = count
                        bucket = entries.setdefault(key, [])
                        slot = len(bucket) if len(bucket)<160 else int(rng.integers(count))
                        row = [*delta, turn, *tip_xy, height]
                        if slot == len(bucket) and slot < 160:
                            bucket.append(row)
                        elif slot < 160:
                            bucket[slot] = row
        finally:
            env.close()
    if not entries:
        raise ValueError('No physical object motions observed')
    write(path, dict(source=str(checkpoint), source_sha256=digest, collection_episodes=64,
                     fields=['body_dx_m', 'body_dy_m', 'yaw_change_rad', 'start_tip_body_x_m', 'start_tip_body_y_m', 'start_tip_z_m'],
                     observed=counts, entries=entries))
    print('Observed robot-generated motions', counts, flush=True)


class AchievedMotionStarts(PrecisionStarts):
    def __init__(self, catalog, practice_fraction=1., random_arm_fraction=0.):
        super().__init__([1, 0, 0, 0, 0])
        self.catalog = catalog
        self.practice_fraction = practice_fraction
        self.random_arm_fraction = random_arm_fraction

    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        world = self.unwrapped
        rng = world.np_random
        self.motion_kind = None
        if self.practice_fraction == 0 or rng.random() >= self.practice_fraction:
            return obs, info
        names = sorted(self.catalog)
        for _ in range(32):
            name = names[rng.integers(len(names))]
            data = self.catalog[name]
            row = np.asarray(data[rng.integers(len(data))])
            yaw = TARGET_YAW-row[2]
            start = world.goal_xy - rotated(row[:2], yaw)
            tip = np.r_[start+rotated(row[3:5], yaw), row[5]]
            if np.any(start < [.28, -.24]) or np.any(start > [.60, .24]):
                continue
            if np.any(tip < world._workspace_bounds[0]) or np.any(tip > world._workspace_bounds[1]):
                continue
            if world.goal_shape.intersection(footprint(start, yaw)).area / SHAPE.area >= .90:
                continue
            self.install_start(start, yaw)
            if rng.random() >= self.random_arm_fraction and not place_tip_at_reset(world, tip):
                continue
            self.lesson = 'translate' if name == 'translation' else 'turn' if name.startswith('small') else 'combined'
            self.motion_kind = name
            self.initial_overlap = float(world.overlap)
            return self.observe(world.compute_observation()), world.get_reset_info()
        # Resample the original environment after an unsuccessful synthetic placement.
        return super().reset()

    def step(self, action):
        obs, reward, end, trunc, info = super().step(action)
        info['achieved_motion'] = self.motion_kind
        return obs, reward, end, trunc, info


def audit(checkpoint, folder):
    from train_precision_ppo import cpu_slot
    catalog_path = folder/'motion-catalog.json'
    collect(checkpoint, catalog_path)
    catalog = json.loads(catalog_path.read_text())['entries']
    dest = folder/'probe.json'
    source_hash, catalog_hash = sha(checkpoint), sha(catalog_path)
    previous = json.loads(dest.read_text()) if dest.exists() else {}
    if previous and (source_hash != previous['source_sha256'] or catalog_hash != previous['catalog_sha256']):
        raise ValueError('Practice probe source or geometry changed')
    results = previous.get('rows', {})
    for mode in ('retract', 'deterministic', 'stochastic'):
        rows = results.setdefault(mode, [])
        if len(rows) == 32:
            continue
        with cpu_slot():
            model = PPO.load(checkpoint, device='cpu')
            task = AchievedMotionStarts(catalog)
            env = make_env('state', False, reset_task=task, critic_clock=True)
            try:
                for i in range(len(rows), 32):
                    q = i%4+1
                    env.unwrapped.quadrants = (q,)
                    seed = 1_392_000_000+100*q+i//4
                    torch.manual_seed(seed)
                    obs, _ = env.reset(seed=seed)
                    if task.motion_kind is None or task.initial_overlap >= .90:
                        raise ValueError('Expected a physically unsolved motion-practice start')
                    peak = task.initial_overlap
                    for tick in range(150):
                        action = (np.array([0., 0., 1.], np.float32) if mode == 'retract' else
                                  model.predict(obs, deterministic=mode == 'deterministic')[0])
                        obs, _, end, trunc, info = env.step(action)
                        if (end or trunc) != (tick == 149):
                            raise ValueError('Unexpected practice horizon')
                        peak = max(peak, info['peak'])
                    rows.append(dict(seed=seed, kind=task.motion_kind, initial_overlap=task.initial_overlap,
                                     finished=bool(info['success']), final=info['overlap'], peak=peak))
                    write(dest, dict(source_sha256=source_hash, catalog_sha256=catalog_hash, rows=results))
            finally:
                env.close()
        print(mode, sum(r['finished'] for r in rows), len(rows), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    args = parser.parse_args()
    audit(args.checkpoint, args.checkpoint.parent/'diagnostics'/'achieved-motion')

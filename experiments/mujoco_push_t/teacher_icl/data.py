"""Matched hidden-goal trajectory groups for students of frozen MuJoCo teachers."""
import argparse
import fcntl
import hashlib
import os
from pathlib import Path

import numpy as np


ROOT = Path('runs/mujoco-pusht/teacher-icl')
DATA = ROOT / 'data'
EVENTS = ROOT / 'events'
REPAIR = Path('runs/mujoco-pusht/shared-xy-15s/repair26')
STATE_CHECKPOINTS = {
    'state-ppo': REPAIR / 'state-metric/selected.pt',
    'state-bc': REPAIR / 'matched-bc/state/selected.pt',
}
SPLITS = {
    'train': (0, (1, 2, 3), 24),
    'validation': (1, (1, 2, 3), 4),
    'test-in': (2, (1, 2, 3), 4),
    'test-q4': (3, (4,), 12),
}
EPISODES = 3
HORIZON = 150
STATE_DIM = 9
ACTION_DIM = 3


def coordinate(split, q, index):
    split_id, quadrants, count = SPLITS[split]
    if q not in quadrants or not 0 <= index < count:
        raise ValueError(f'Invalid target {split}/{q}/{index}')
    return split_id * 10_000_000 + q * 100_000 + index * 100


def goal_for(split, q, index):
    # Same workspace bounds and quadrant convention as PushT.initialize_episode.
    from env import CENTER, SIGNS
    rng = np.random.default_rng(410_000_000 + coordinate(split, q, index))
    return CENTER + SIGNS[q-1] * rng.uniform([.025, .035], [.095, .17])


def episode_seed(split, q, index, slot):
    if not 0 <= slot < 100:
        raise ValueError('Reserve slots 0 and 1 for support, 2 for the supervised query, and 3–99 for fresh rollouts')
    return 510_000_000 + coordinate(split, q, index) + slot


def groups(split):
    _, quadrants, count = SPLITS[split]
    return ((q, index) for index in range(count) for q in quadrants)


def group_path(teacher, split, q, index):
    coordinate(split, q, index)
    return DATA / teacher / split / f'q{q}-{index:03d}.npz'


def stroke_paths(teacher, split, q, index):
    """Numerical students use true physical sensors; camera students use blind observer estimates."""
    original = group_path(teacher, split, q, index)
    relative = original.relative_to(DATA)
    if teacher.startswith('camera-'):
        return ROOT / 'stroke-data' / relative, ROOT / 'stroke-events' / relative
    return original, ROOT / 'events' / relative


def event_path(teacher, split, q, index):
    if split not in ('train','validation'):
        raise ValueError('Event labels are collected only for development and training')
    return EVENTS / group_path(teacher, split, q, index).relative_to(DATA)


def save_group(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    with tmp.open('wb') as writer:
        np.savez_compressed(writer, **arrays)
    os.replace(tmp, path)


def student_state(sim):
    """Only physical robot and movable-T quantities; teacher goal stored separately."""
    from env import CENTER
    tip = sim.tip
    xy, yaw = sim.block_pose
    return np.asarray([*(tip[:2]-CENTER), tip[2], *(xy-CENTER),
                       np.sin(yaw), np.cos(yaw), *(tip[:2]-xy)], dtype=np.float32)


def state_group(env, model, teacher, digest, split, q, index, event_rows=None):
    from strokes import StrokeActor
    sim = env.unwrapped
    sim.quadrants = (q,)
    target = goal_for(split, q, index)
    seeds = np.array([episode_seed(split, q, index, i) for i in range(EPISODES)])
    states = np.empty((EPISODES, HORIZON, STATE_DIM), np.float32)
    actions = np.empty((EPISODES, HORIZON, ACTION_DIM), np.float32)
    overlaps = np.empty((EPISODES, HORIZON), np.float32)
    final = np.zeros(EPISODES, bool)
    reached = np.zeros(EPISODES, bool)
    for i, seed in enumerate(seeds):
        env.reset(seed=int(seed), options={'goal_xy': target})
        if not np.array_equal(sim.goal_xy, target):
            raise RuntimeError('Reset did not preserve the requested shared target')
        actor = StrokeActor(model, *sim.block_pose, sim.tip, sim.goal_xy, seed=int(seed)+1)
        for tick in range(HORIZON):
            states[i,tick] = student_state(sim)
            action = actor.act(*sim.block_pose, sim.tip, sim.goal_xy)
            actions[i,tick] = action
            _, _, term, trunc, info = env.step(action)
            overlaps[i,tick] = info['overlap']
            reached[i] |= info['peak'] >= .90
            if (term or trunc) != (tick == HORIZON-1):
                raise RuntimeError('Incorrect MuJoCo episode duration')
        final[i] = info['success']
        if event_rows is not None:
            event_rows.extend((i, tick, options, face) for tick, options, face, _, _ in actor.events)
    return dict(state=states, action=actions, overlap=overlaps, seeds=seeds, goal_xy=target,
                quadrant=q, index=index, split=split, reached=reached, finished=final,
                teacher=teacher, checkpoint_sha256=digest)


def write_events(dest, row, records):
    episodes,ticks,options,faces=zip(*records)
    save_group(dest,episode=np.asarray(episodes,np.int8),tick=np.asarray(ticks,np.int16),
               options=np.stack(options).astype(np.float32),selected_face=np.asarray(faces,np.int8),
               **{k:row[k] for k in ('seeds','goal_xy','quadrant','index','split','teacher','checkpoint_sha256')})


def collect(teacher, events_only=False):
    from control import SharedXY
    from strokes import Selector
    import torch
    path = STATE_CHECKPOINTS[teacher]
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    model = Selector(use_metric=True)
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    model.eval()
    base = DATA / teacher
    base.mkdir(parents=True, exist_ok=True)
    with (base / 'collect.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        env = SharedXY(True, 'state')
        try:
            for index in range(max(s[2] for s in SPLITS.values())):
                for split, (_, quadrants, count) in SPLITS.items():
                    capture_events=split in ('train','validation')
                    if index >= count or (events_only and not capture_events):
                        continue
                    for q in quadrants:
                        dest = group_path(teacher, split, q, index)
                        labels = event_path(teacher, split, q, index) if capture_events else None
                        if dest.exists():
                            with np.load(dest) as previous:
                                if str(previous['checkpoint_sha256']) != digest:
                                    raise RuntimeError(f'Checkpoint mismatch for {dest}')
                            if labels is None or labels.exists():
                                continue
                        elif events_only:
                            raise FileNotFoundError(dest)
                        records=[] if capture_events else None
                        row = state_group(env, model, teacher, digest, split, q, index, records)
                        if dest.exists():
                            with np.load(dest) as previous:
                                for key in ('state','action','overlap','seeds','finished','reached','goal_xy'):
                                    if not np.array_equal(previous[key],row[key]):
                                        raise RuntimeError(f'Replay mismatch in {key} for {dest}')
                        else:
                            save_group(dest, **row)
                        if labels is not None:
                            write_events(labels,row,records)
                        print(teacher, split, q, index, 'saved', flush=True)
        finally:
            env.close()
        (EVENTS / teacher / 'complete').touch()
        if not events_only:
            (base / 'complete').touch()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('teacher', choices=tuple(STATE_CHECKPOINTS))
    p.add_argument('--events-only',action='store_true',help='Replay and verify existing training/development data')
    args=p.parse_args()
    collect(args.teacher,args.events_only)

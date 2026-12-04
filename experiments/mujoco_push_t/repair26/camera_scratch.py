"""Train an independent camera PPO without using a state checkpoint or target-pose labels."""
import argparse
import fcntl
import json
import os
import time

import mujoco
import torch

from benchmark import OUT, write
from camera_train import collect
from camera_eval import CameraActor, rollout
from control import SharedXY
from train_strokes import Selector, save, update

METRIC = os.environ.get('ICL_CAMERA_METRIC') == '1'
ROOT = OUT/'repair26'/('camera-metric' if METRIC else 'camera-scratch')
BATCHES = 4 if METRIC else 8
BATCH_SIZE = 16 if METRIC else 8
DEV_BATCHES = (2,4) if METRIC else (2,4,8)
TEST_BASE = 22_200_000 if METRIC else 1_801_000
TEST_EPISODES = 40


def training_env():
    env = SharedXY(True, 'camera')
    e = env.unwrapped
    e.model.vis.quality.offsamples = 0
    def flags(scene):
        scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
    e.camera = lambda: e.render(camera='overhead', scene_option=e._camera_option, scene_callback=flags)
    return env



def heldout_episode(model, *, root=ROOT, base=TEST_BASE, episodes=TEST_EPISODES, actor_class=CameraActor):
    # Existing slots may help on disjoint seeds when the host is quiet.
    # Under contention keep a single software-rendered final evaluation active.
    busy = os.getloadavg()[0] > .75 * len(os.sched_getaffinity(0))
    if busy and os.environ.get('LIBGL_ALWAYS_SOFTWARE') == '1':
        if root.name != 'camera-final':
            time.sleep(20)
            return
        with (root/'busy-host.lock').open('a') as slot:
            try:
                fcntl.flock(slot, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                time.sleep(20)
                return
            return _heldout_episode(model, root, base, episodes, actor_class)
    return _heldout_episode(model, root, base, episodes, actor_class)


def _heldout_episode(model, root, base, episodes, actor_class):
    directory = root/'heldout-rows'
    directory.mkdir(exist_ok=True)
    for i in range(episodes):
        path = directory/f'{i:03}.json'
        if path.exists():
            continue
        with path.with_suffix('.lock').open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if path.exists():
                continue
            q = i % 4 + 1
            env = SharedXY(True, 'camera')
            try:
                env.unwrapped.quadrants = (q,)
                row, actor, _ = rollout(env, base + q*10000 + i//4, model, actor_class=actor_class)
                if hasattr(actor, 'close'):
                    actor.close()
            finally:
                env.close()
            row['quadrant'] = q
            row['renderer'] = 'software EGL' if os.getenv('LIBGL_ALWAYS_SOFTWARE') == '1' else 'hardware EGL'
            write(path, row)
            break
    with (root/'report.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        rows = [json.loads(p.read_text()) for p in sorted(directory.glob('*.json'))]
        write(root/'test.json', dict(episodes=len(rows), reached=sum(r['reached'] for r in rows),
                                     finished=sum(r['finished'] for r in rows), rows=rows))
        if len(rows) == episodes:
            write(root/'complete.json', {'episodes': len(rows), **json.loads((root/'selection.json').read_text())})


def evaluate_frozen():
    # Give the final blind comparison the existing candidate-evaluation slots.
    # Each trial has its own seed locks and results; resume candidate tests afterwards.
    final = OUT/'repair26'/'camera-final'
    if (final/'prioritize').exists() and (final/'selection.json').is_file() and not (final/'complete.json').is_file():
        from camera_final import main as evaluate_final
        evaluate_final(test_only=True)
        return
    model = Selector(METRIC)
    model.load_state_dict(torch.load(ROOT/'selected.pt', map_location='cpu', weights_only=True))
    model.eval()
    heldout_episode(model)

def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.manual_seed(89213)
    model = Selector(METRIC)
    opt = torch.optim.Adam([{'params': model.actor.parameters(), 'lr': .05},
                            {'params': model.value.parameters(), 'lr': .012}])
    for b in range(1, BATCHES+1):
        path = ROOT/f'batch-{b}.pt'
        if path.exists():
            d = torch.load(path, map_location='cpu', weights_only=True)
            model.load_state_dict(d['model'])
            opt.load_state_dict(d['optimizer'])
            torch.set_rng_state(d['rng'])
        else:
            env = training_env()
            try:
                rows, events = [], []
                for i in range(BATCH_SIZE):
                    row, trace = collect(env, model, (87000000 if METRIC else 85000000) + b*BATCH_SIZE + i, i%4+1)
                    events.extend(trace)
                    rows.append(row)
                    print('training', b, i, row['finished'], flush=True)
                update(model, opt, events)
                write(ROOT/f'training-{b}.json', dict(rows=rows, decisions=len(events)))
                save(path, dict(model=model.state_dict(), optimizer=opt.state_dict(), rng=torch.get_rng_state()))
            finally:
                env.close()
            return
        # Choose the checkpoint on separate development starts, using the training renderer.
        valpath = ROOT/f'dev-{b}.json'
        if b in DEV_BATCHES and not valpath.exists():
            env = training_env()
            try:
                rows = []
                for i in range(12):
                    q = i%4+1
                    env.unwrapped.quadrants=(q,)
                    row, _, _ = rollout(env, 83000000 + 10000*q + i//4, model)
                    rows.append(row)
                write(valpath, dict(rows=rows, finished=sum(r['finished'] for r in rows),
                                    reached=sum(r['reached'] for r in rows)))
            finally:
                env.close()
            return
    dev = [(b,json.loads((ROOT/f'dev-{b}.json').read_text())) for b in DEV_BATCHES]
    best, _ = max(dev, key=lambda t:(t[1]['finished'], t[1]['reached']))
    model.load_state_dict(torch.load(ROOT/f'batch-{best}.pt',map_location='cpu',weights_only=True)['model'])
    if not (ROOT/'selected.pt').exists():
        write(ROOT/'selection.json', {'selected_batch': best})
        save(ROOT/'selected.pt',model.state_dict())
    evaluate_frozen()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--heldout-only', action='store_true')
    if parser.parse_args().heldout_only:
        torch.set_num_threads(1)
        evaluate_frozen()
    else:
        main()

"""State-only PPO curriculum. All actions after reset come from the policy."""
import argparse
import fcntl
import json

import mujoco
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from benchmark import OUT, evaluate, write
from control import CENTER_XY, HALF_RANGE, ProgressXY, TARGET_YAW
from ppo import new_model, save

ROOT = OUT / 'one-push-ppo'
STAGES = ('aligned', 'random-pusher', 'random-yaw', 'random-direction', 'full')
DIRECTION = np.array([-np.sin(TARGET_YAW), np.cos(TARGET_YAW)])
BLOCK = 80_000


class Curriculum(ProgressXY):
    def __init__(self, stage, modality='state'):
        super().__init__(True, modality)
        self.stage = stage

    def reset(self, **kwargs):
        original = super().reset(**kwargs)
        if self.stage == 'full':
            return original
        e = self.unwrapped
        xy, yaw = e.block_pose
        direction = DIRECTION
        if self.stage == 'random-direction':
            delta = e.goal_xy - xy
            direction = delta / np.linalg.norm(delta)
        start = e.goal_xy - e.np_random.uniform(.04, .05) * direction
        if self.stage in ('aligned', 'random-pusher'):
            yaw = TARGET_YAW
        behind = start - .077 * direction if self.stage == 'aligned' else None
        return self.install_start(start, yaw, behind)

    def install_start(self, start, yaw, behind=None, height=.022):
        """Prepare a reset before the first scored motor command."""
        e = self.unwrapped
        if behind is not None:
            # Position the arm during reset, before installing the scored block pose.
            for z in (.09, height):
                tip = np.r_[behind, z]
                for _ in range(65):
                    e.step(e.joint_position_action(tip, 0., .8))
        else:
            for _ in range(32):
                if np.linalg.norm(e.tip[:2] - start) >= .12:
                    break
                e.initialize_arm()
            else:
                raise RuntimeError('Could not sample a clear pusher start')
        joint = e.data.joint('push_t_joint')
        joint.qpos[:] = [*start, .021, np.cos(yaw/2), 0., 0., np.sin(yaw/2)]
        joint.qvel[:] = 0.
        e.data.time = 0.
        mujoco.mj_forward(e.model, e.data)
        e._elapsed_steps = 0
        e.pre_step()
        e.post_step()
        self.start = start.copy()
        return self.observe(e.compute_observation()), e.get_reset_info()


def straight_push(env):
    e = env.unwrapped
    # Keep the same line of travel and stop behind the block at the goal.
    target = e.goal_xy - .069 * DIRECTION
    return np.r_[np.clip((target-CENTER_XY)/HALF_RANGE, -1., 1.), -1.]


def score(stage, base, model=None, action_fn=None):
    return evaluate(True, base, 10, model, make_env=lambda: Curriculum(stage), action_fn=action_fn)


def report(path, stage, seeds, model=None, action_fn=None):
    if not path.exists():
        write(path, score(stage, seeds, model, action_fn))
    return json.loads(path.read_text())


def train(stage_budget):
    reference = report(ROOT/'straight.json', 'aligned', 1601000, action_fn=straight_push)
    if reference['finished'] < 32:
        raise RuntimeError('Inspect straight-push calibration before starting PPO')
    previous = None
    for index, stage in enumerate(STAGES):
        folder = ROOT/stage
        folder.mkdir(exist_ok=True)
        if (folder/'passed.json').exists():
            previous = folder/'passed.zip'
            continue
        env = DummyVecEnv([lambda: Curriculum(stage) for _ in range(16)])
        try:
            latest = folder/'latest.zip'
            source = latest if latest.exists() else previous
            model = PPO.load(source, env=env, device='cpu') if source else new_model('state', env)
            if source:
                model.set_random_seed(21 + model.num_timesteps)
            start_path = folder/'start.json'
            if not start_path.exists():
                write(start_path, {'training_steps': model.num_timesteps})
            start_step = json.loads(start_path.read_text())['training_steps']
            while True:
                step = model.num_timesteps
                elapsed = step - start_step
                if elapsed:
                    trial = report(folder/f'stage-{step}.json', stage, 1601000, model)
                    transfer = trial if stage == 'full' else report(folder/f'full-{step}.json', 'full', 1601000, model)
                    print(stage, step, 'stage reached/finished', trial['reached'], trial['finished'],
                          'full reached/finished', transfer['reached'], transfer['finished'], flush=True)
                    if trial['finished'] >= 32:
                        fresh_base = 20_000_000 + index*10_000_000 + elapsed//BLOCK*100_000
                        fresh = report(folder/f'fresh-{step}.json', stage, fresh_base, model)
                        if fresh['finished'] >= 32:
                            previous = folder/'passed.zip'
                            save(model, previous)
                            write(folder/'passed.json', {'steps': step, 'fresh_base': fresh_base,
                                                        'fresh_finishes': fresh['finished']})
                            break
                if elapsed >= stage_budget:
                    print(stage, 'budget reached', flush=True)
                    return
                model.learn(min(BLOCK, stage_budget-elapsed), reset_num_timesteps=False)
                save(model, latest)
                print(stage, 'saved', model.num_timesteps, flush=True)
        finally:
            env.close()
    if not (ROOT/'heldout.json').exists():
        final = PPO.load(ROOT/'full/passed.zip', device='cpu')
        write(ROOT/'heldout.json', evaluate(True, 1801000, 25, final))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--blocks-per-stage', type=int, default=5)
    args = parser.parse_args()
    if args.blocks_per_stage < 1:
        parser.error('--blocks-per-stage must be positive')
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT/'writer.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train(args.blocks_per_stage * BLOCK)

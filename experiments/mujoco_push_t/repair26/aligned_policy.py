"""One-stroke PPO positive control. Evaluate using the ordinary 150-decision environment."""
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
from stable_baselines3 import PPO

from benchmark import write
from control import CENTER_XY, HALF_RANGE, LIFT_Z, PUSH_Z
from one_push import Curriculum, score
from ppo import save

OUT = Path('runs/mujoco-pusht/repair26/aligned')
FORWARD = np.linspace(0., 2., 21)
SIDE = np.linspace(-.4, .4, 9)


def command(e, indices):
    delta = e.goal_xy - e.block_pose[0]
    side = np.array([-delta[1], delta[0]])
    target = e.tip[:2] + FORWARD[indices[0]] * delta + SIDE[indices[1]] * side
    return np.r_[np.clip((target - CENTER_XY) / HALF_RANGE, -1., 1.), 2*indices[2]-1.]


class Stroke(gym.Env):
    def __init__(self):
        self.world = Curriculum('aligned')
        self.observation_space = gym.spaces.Box(0., 1., (1,), np.float32)
        self.action_space = gym.spaces.MultiDiscrete([len(FORWARD), len(SIDE), 2])

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.world.reset(seed=seed)
        return np.ones(1, np.float32), {}

    def step(self, indices):
        e = self.world.unwrapped
        a = command(e, indices)
        target = np.r_[CENTER_XY + HALF_RANGE * a[:2], LIFT_Z if a[2] > 0 else PUSH_Z]
        # Match the 750 control ticks; compute the terminal-only reward once.
        for _ in range(750):
            e.set_control(e.joint_position_action(target, 0., .8))
            mujoco.mj_step(e.model, e.data, nstep=e._n_steps)
        e.post_step()
        reward = e.overlap + float(e._success)
        return np.ones(1, np.float32), reward, True, False, {}


def evaluate(model, base):
    choice = model.predict(np.ones(1, np.float32), deterministic=True)[0]
    action = None
    def decide(env):
        nonlocal action
        if env.unwrapped._elapsed_steps == 1:
            action = command(env.unwrapped, choice)
        return action
    return score('aligned', base, action_fn=decide)


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    world = Stroke()
    # A constant context learns a stroke distribution across randomized goals.
    model = PPO('MlpPolicy', world, n_steps=48, batch_size=24, n_epochs=8,
                learning_rate=.035, gamma=1., ent_coef=.004, clip_range=.2,
                policy_kwargs=dict(net_arch=[]), seed=371, device='cpu')
    try:
        for i in range(1,25):
            model.learn(48, reset_num_timesteps=False)
            save(model, OUT/'latest.zip')
            indices = model.predict(np.ones(1,np.float32), deterministic=True)[0]
            print('episodes',i*48,'stroke indices', indices, flush=True)
            if i % 4 == 0:
                report = evaluate(model, 4501000)
                write(OUT/f'validation-{i*48}.json', report)
                print('validation',report['finished'],flush=True)
                if report['finished'] >= 32:
                    write(OUT/'fresh.json', evaluate(model, 5101000))
                    break
    finally:
        world.world.close()

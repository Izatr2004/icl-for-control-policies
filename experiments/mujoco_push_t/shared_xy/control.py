"""Both teachers issue one absolute workspace target per 100 ms."""
import gymnasium as gym
import mujoco
import numpy as np

from env import PushT, TARGET_YAW
from scripted import FeedbackPushT

CENTER_XY = np.array([.44, 0.])
HALF_RANGE = np.array([.30, .40])
PUSH_Z, LIFT_Z = .018, .080


class Script(FeedbackPushT):
    def __init__(self, env, seed, lift):
        super().__init__(env, seed)
        self.lift = lift
        self.height = PUSH_Z
        self.wrist_yaw = 0.

    def _choose_plan(self, *args):
        super()._choose_plan(*args)
        if not self.lift:
            self.stage = "travel"

    def _approach(self, target, info):
        # At 10 Hz the joint controller tracks an absolute target for five ticks.
        return target

    def command(self, info):
        target = self.waypoint(info)
        xy = (target[:2] - CENTER_XY) / HALF_RANGE
        if self.lift:
            xy = np.r_[xy, 1. if target[2] > .045 else -1.]
        return np.clip(xy, -1., 1.).astype(np.float32)


class SharedXY(gym.Wrapper):
    def __init__(self, lift=False, modality="state", training=False):
        # Render the policy observation once per decision, after the low-level ticks.
        super().__init__(PushT(modality="state"))
        self.modality = modality
        self.lift = lift
        self.training = training
        self.action_space = gym.spaces.Box(-1., 1., (2 + int(lift),), np.float32)
        self.stick_id = None
        if modality == "state":
            self.observation_space = gym.spaces.Box(-np.inf, np.inf,
                    (self.env.observation_space.shape[0] + 7,), np.float32)
        elif modality == "camera":
            self.observation_space = self.env.camera_observation_space()
        else:
            raise ValueError(f"Unknown modality: {modality}")

    def observe(self, obs):
        if self.modality == "camera":
            return self.env.camera_observation()
        e = self.unwrapped
        xy, yaw = e.block_pose
        return np.r_[obs, 5*(e.tip[:2]-xy), 10*e.tip[2], 5*(e.goal_xy-xy),
                     np.sin(yaw), np.cos(yaw)].astype(np.float32)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        e = self.unwrapped
        self.start = e.block_pose[0].copy()
        if self.stick_id is None:
            self.stick_id = next(i for i in range(e.model.ngeom) if e.model.geom(i).name.endswith('push_t_stick'))
            self.block_ids = {e.model.geom(f't_part_{i}').id for i in range(2)}
        return self.observe(obs), info

    def step(self, action):
        a = np.clip(action, -1., 1.)
        target = np.r_[CENTER_XY + HALF_RANGE * a[:2], LIFT_Z if self.lift and a[2] > 0 else PUSH_Z]
        peak = reward = displacement = 0.
        touched = False
        for substeps in range(1, 6):
            cmd = self.unwrapped.joint_position_action(target, 0., .8)
            obs, _, term, trunc, info = self.env.step(cmd)
            e = self.unwrapped
            xy, yaw = e.block_pose
            rotation = .5*((1+np.cos(yaw-TARGET_YAW))/2)**2
            translation = .5*(1-np.tanh(5*np.linalg.norm(xy-e.goal_xy)))**2
            reach = np.linalg.norm(e.tip-e.data.joint("push_t_joint").qpos[:3])
            reward += 1. if info['success'] else (rotation+translation+.05*np.sqrt(1-np.tanh(5*reach)))/3
            peak = max(peak, info['overlap'])
            displacement = max(displacement, np.linalg.norm(self.unwrapped.block_pose[0] - self.start))
            touched |= any((i == self.stick_id and j in self.block_ids) or
                           (j == self.stick_id and i in self.block_ids)
                           for i, j in self.unwrapped.data.contact.geom)
            if term or trunc or (self.training and info['success']):
                break
        info.update(contact=touched, displacement=float(displacement), peak=peak)
        return self.observe(obs), reward / substeps, bool(term or (self.training and info['success'])), trunc, info


class ProgressXY(SharedXY):
    """Reward changes in block pose, staying on goal, and finishing on goal."""

    def __init__(self, lift, modality):
        super().__init__(lift, modality, training=False)

    def potential(self):
        e = self.unwrapped
        xy, yaw = e.block_pose
        distance = np.linalg.norm(xy - e.goal_xy)
        return float(-6. * distance + .5 * np.cos(yaw - TARGET_YAW) + 2. * e.overlap)

    def step(self, action):
        before = self.potential()
        obs, _, terminated, deadline, info = super().step(action)
        reward = self.potential() - before
        if info['success']:
            reward += .25
            if deadline:
                reward += 5.
        # This is a finite-horizon objective. PPO must not bootstrap past the deadline.
        return obs, reward, terminated or deadline, False, info


class ApproachXY(ProgressXY):
    """Add approach credit only for new minimum distances before first contact."""

    def clearance(self):
        e = self.unwrapped
        distance = min(mujoco.mj_geomDistance(e.model, e.data, self.stick_id, geom, 2., None)
                       for geom in self.block_ids)
        return max(0., distance)

    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        self.closest = self.clearance()
        self.contacted = False
        return obs, info

    def step(self, action):
        obs, placement, terminated, truncated, info = super().step(action)
        approach = 0.
        if not self.contacted:
            self.contacted = info['contact']
            distance = 0. if self.contacted else self.clearance()
            if distance < self.closest:
                approach = 8. * (self.closest - distance)
                self.closest = distance
        info['approach_reward'] = approach
        return obs, placement + approach, terminated, truncated, info

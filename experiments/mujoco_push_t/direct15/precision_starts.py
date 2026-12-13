"""Training starts for learning small Push-T pose corrections on the direct interface."""
import gymnasium as gym
import mujoco
import numpy as np
from ocbench import lie
from shapely.geometry import Point

from direct_task import LANDMARKS, placement_errors, rotated
from env import SHAPE, TARGET_YAW
from motor_ppo import EDGES, EDGE_LENGTH, INWARD, OUTLINE
from motor_starts import MotorStarts, NATIVE


LESSONS = ("native", "hold", "translate", "turn", "combined")
# Metres and degrees. Both turn signs and all translation bearings are sampled.
POSE_RANGES = {
    "hold": ((0., .0015), (0., 1.)),
    "translate": ((.016, .038), (0., 3.)),
    "turn": ((0., .006), (14., 38.)),
    "combined": ((.025, .085), (18., 95.)),
}


def place_tip_at_reset(world, target):
    if np.any(target < world._workspace_bounds[0]) or np.any(target > world._workspace_bounds[1]):
        return False
    transform = lie.SE3.from_rotation_and_translation(world._effector_down_rotation, target) @ world._T_pa
    arm = world.data.qpos[world._arm_joint_ids].copy()
    world.data.qpos[world._arm_joint_ids] = world._ik.solve(
        pos=transform.translation(), quat=transform.rotation().wxyz, curr_qpos=arm)
    mujoco.mj_forward(world.model, world.data)
    if np.linalg.norm(world.tip - target) < .004:
        world.set_control(np.zeros(7))
        return True
    world.data.qpos[world._arm_joint_ids] = arm
    mujoco.mj_forward(world.model, world.data)
    return False


class PrecisionStarts(MotorStarts):
    def __init__(self, probabilities, *, small_corrections=False, rotation_practice=False):
        super().__init__("state", NATIVE, False, fast_ticks=True)
        self.small_corrections = small_corrections
        self.rotation_practice = rotation_practice
        self.set_probabilities(probabilities)

    def set_probabilities(self, probabilities):
        self.probabilities = np.asarray(probabilities, dtype=float)
        if (self.probabilities.shape != (len(LESSONS),) or (self.probabilities < 0).any()
                or not np.isclose(self.probabilities.sum(), 1.)):
            raise ValueError("Expected one probability for each reset type")

    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        world = self.unwrapped
        rng = world.np_random
        self.lesson = str(rng.choice(LESSONS, p=self.probabilities))
        if self.lesson != "native":
            distances, angles = POSE_RANGES[self.lesson]
            if self.small_corrections and self.lesson in ('translate', 'turn') and rng.random() < .5:
                if self.lesson == 'translate':
                    distances = (.008, .018)
                else:
                    angles = (6., 17.)
            heading = rng.uniform(-np.pi, np.pi)
            start = world.goal_xy + rng.uniform(*distances) * np.array([np.cos(heading), np.sin(heading)])
            yaw = TARGET_YAW + rng.choice([-1, 1]) * np.deg2rad(rng.uniform(*angles))
            rotation = self.rotation_practice and self.lesson == 'turn'
            if rotation and rng.random() < .5:
                # A random corresponding landmark already coincides. This covers turns
                # that naturally translate the center, as well as near-in-place turns.
                pivot = LANDMARKS[rng.integers(len(LANDMARKS))]
                start = world.goal_xy + rotated(pivot, TARGET_YAW) - rotated(pivot, yaw)
            obs, info = self.install_start(start, yaw)
            if rng.random() < (.92 if rotation else .70):
                # Uniform physical perimeter, independent of the goal or desired turn.
                # Reject the inside of the re-entrant corners and unreachable arm placements.
                for _ in range(12):
                    i = rng.choice(len(EDGES), p=EDGE_LENGTH / EDGE_LENGTH.sum())
                    along = rng.uniform(.05, .95)
                    gap = rng.uniform(.014, .035)
                    if rotation:
                        along = rng.uniform(.05, .25)
                        along = along if rng.random() < .5 else 1.-along
                        gap = rng.uniform(.012, .024)
                    point = OUTLINE[i] + along * EDGES[i] - gap * INWARD[i]
                    if SHAPE.distance(Point(point)) < .011:
                        continue
                    height = (.023 if rng.random() < .85 else .065) if rotation else rng.choice([.024, .065])
                    target = np.r_[start + rotated(point, yaw), height]
                    if place_tip_at_reset(world, target):
                        obs, info = self.observe(world.compute_observation()), world.get_reset_info()
                        break
        self.initial_overlap = float(world.overlap)
        return obs, info

    def step(self, action):
        obs, reward, term, trunc, info = super().step(action)
        info.update(precision_start=self.lesson, initial_overlap=self.initial_overlap)
        return obs, reward, term, trunc, info


class PrecisionReward(gym.Wrapper):
    """Grade joint position and orientation at several scales; actual success is the terminal objective."""
    def scores(self):
        world = self.unwrapped
        distance, angle = placement_errors(world)
        # A centered T with incorrect yaw can have substantial overlap. At each
        # scale it must improve the worse error to earn the full joint-pose score.
        joint = np.exp(-np.maximum(distance / np.array([.12, .045, .014]),
                                   angle / np.deg2rad([70., 28., 9.]))).mean()
        quality = .40*(1.-angle/np.pi) + .15*np.exp(-distance/.10) + .45*joint
        overlap = float(world.overlap)
        clearance = min(np.linalg.norm(world.tip[:2] - world.block_pose[0])/.20, 1.5)
        potential = 13.*quality + 2.*overlap - .7*clearance*(1.-min(overlap/.90, 1.)**4)
        return float(quality), float(potential)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        _, self.previous = self.scores()
        return obs, info

    def step(self, action):
        obs, _, term, trunc, info = self.env.step(action)
        quality, potential = self.scores()
        success = float(info['success'])
        reward = potential - self.previous + .025*quality + .12*success
        if term or trunc:
            reward += 2.*quality + 14.*success
        self.previous = potential
        return obs, float(reward), term, trunc, info


class RotationReward(PrecisionReward):
    """Training-only angular practice tolerates temporary center motion during contact."""
    def __init__(self, env, task):
        super().__init__(env)
        self.task = task

    def scores(self):
        if self.task.lesson != 'turn':
            return super().scores()
        distance, angle = placement_errors(self.unwrapped)
        angular_quality = 1. - angle/np.pi
        center = np.exp(-max(0., distance-.06)/.08)
        quality = .65*angular_quality + .25*np.exp(-angle/.23) + .10*center
        self.aligned = angle < np.deg2rad(8.) and distance <= .075
        return float(quality), float(24.*angular_quality + 4.*np.exp(-angle/.23) + 2.*center + self.unwrapped.overlap)

    def step(self, action):
        obs, reward, term, trunc, info = super().step(action)
        if self.task.lesson == 'turn' and self.aligned:
            reward += .06 + (5. if term or trunc else 0.)
        return obs, reward, term, trunc, info

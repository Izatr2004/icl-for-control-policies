"""Reward shaping for state and camera PPO on the original randomized DeltaXY task."""
import mujoco
import numpy as np

from delta_control import DeltaXY
from env import TARGET_YAW


# Fixed body landmarks measure translation and rotation in the same unit.
LANDMARKS = np.array([[-.075, -.0375], [.075, -.0375], [0., .11]])


def rotated(points, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return points @ np.array([[c, s], [-s, c]])


GOAL_LANDMARKS = rotated(LANDMARKS, TARGET_YAW)


def placement_errors(world):
    xy, yaw = world.block_pose
    angle = yaw - TARGET_YAW
    return np.array([np.linalg.norm(xy - world.goal_xy), abs(np.arctan2(np.sin(angle),np.cos(angle)))])


class DirectTeacherEnv(DeltaXY):
    """Policy observations and actions are unchanged. Only the training reward changes."""

    def __init__(self, modality, reward_version="progress"):
        if reward_version not in ("progress","sustained","directional"):
            raise ValueError(f"Unknown PPO training reward {reward_version}")
        self.reward_version = reward_version
        super().__init__(modality, "full")

    def potentials(self):
        world = self.unwrapped
        xy, yaw = world.block_pose
        delta = ((xy - world.goal_xy) + rotated(LANDMARKS, yaw) - GOAL_LANDMARKS)
        error = np.linalg.norm(delta, axis=1).mean()
        surface_gap = max(0., min(
            mujoco.mj_geomDistance(world.model, world.data, self.env.stick_id, geom, 1., None)
            for geom in self.env.block_ids))
        # Signed changes penalize undoing progress. Mere contact never pays per tick.
        approach = -3. * np.tanh(surface_gap / .20)
        pose = (5. * np.exp(-error / .15) + 3. * np.exp(-error / .04)
                + 2. * np.exp(-error / .012) + 3. * world.overlap)
        return float(approach), float(pose), float(surface_gap), float(error)

    def reset(self, **kwargs):
        observation, info = super().reset(**kwargs)
        self.previous = self.potentials()
        self.initial_placement = self.previous[1]
        if self.reward_version == "directional":
            self.last_scores = self.directional_scores()
            self.best_scores = self.last_scores.copy()
        self.has_contact = False
        return observation, info

    def directional_scores(self):
        distance, angle = placement_errors(self.unwrapped)
        return np.array([1.-min(distance/.30, 2.), 1.-angle/np.pi])

    def step(self, action):
        observation, _, term, trunc, info = super().step(action)
        current = self.potentials()
        first_contact = bool(info["contact"]) and not self.has_contact
        approach = current[0] - self.previous[0] if not self.has_contact else 0.
        self.has_contact |= bool(info["contact"])
        pose = current[1] - self.previous[1]
        reward = approach + pose + .20 * first_contact
        if self.reward_version == "sustained":
            # Reward only actual body placement. A stationary object at its
            # initial pose earns zero at every tick, including near the target.
            reward += .075 * (current[1] - self.initial_placement)
        elif self.reward_version == "directional":
            scores = self.directional_scores()
            # Reaching the object only earns small approach credit. Once it has
            # actually been touched, use separate realized translation and yaw
            # changes, including motion that continues after release. An increase
            # in the episode maximum pays once; reversing motion costs the signed
            # component, so oscillating cannot repeatedly collect the maximum.
            reward = .20 * approach + .35 * pose + .025 * (current[1]-self.initial_placement)
            if self.has_contact:
                signed = scores - self.last_scores
                best_gain = np.maximum(scores-self.best_scores, 0.)
                reward += 6.*signed[0] + 4.*signed[1] + 8.*best_gain[0] + 6.*best_gain[1]
                self.best_scores = np.maximum(self.best_scores,scores)
            self.last_scores = scores
        if info["success"]:
            reward += .25 + (5. if term or trunc else 0.)
        self.previous = current
        info.update(approach_progress=approach, pose_progress=pose,
                    surface_gap=current[2], landmark_error=current[3])
        return observation, float(reward), term, trunc, info

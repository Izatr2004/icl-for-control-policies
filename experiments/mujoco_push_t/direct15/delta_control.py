"""Shared 10 Hz Cartesian displacement action for direct PPO and scripted-data BC."""
import gymnasium as gym
import numpy as np

from control import CENTER_XY, HALF_RANGE, ProgressXY


DELTA_XY_METERS = .02


class DeltaXY(gym.Wrapper):
    """A clipped tip-relative translation and a binary lift issued at each decision."""

    def __init__(self, modality="state", stage="full", *, reset_task=None):
        if reset_task is not None:
            if stage != "full" or reset_task.modality != modality:
                raise ValueError("Reset task and motor observation modality must match")
            world = reset_task
        elif stage == "full":
            world = ProgressXY(True, modality)
        elif modality == "state":
            from one_push import Curriculum, STAGES
            if stage not in STAGES:
                raise ValueError(f"Unknown reset stage: {stage}")
            world = Curriculum(stage)
        else:
            raise ValueError("The reset diagnostic uses simulator-state observations")
        super().__init__(world)

    def action_from_absolute(self, action):
        """Encode a normalized SharedXY target issued at the current decision."""
        action = np.asarray(action, dtype=np.float32)
        target = CENTER_XY + HALF_RANGE * np.clip(action[:2], -1., 1.)
        delta = np.clip((target - self.unwrapped.tip[:2]) / DELTA_XY_METERS, -1., 1.)
        return np.asarray([*delta, 1. if action[2] > 0. else -1.], dtype=np.float32)

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=np.float32), -1., 1.)
        if a.shape != (3,) or not np.isfinite(a).all():
            raise ValueError("Expected three finite normalized control values")
        target = self.unwrapped.tip[:2] + DELTA_XY_METERS * a[:2]
        xy = np.clip((target - CENTER_XY) / HALF_RANGE, -1., 1.)
        return self.env.step(np.asarray([*xy, a[2]], dtype=np.float32))

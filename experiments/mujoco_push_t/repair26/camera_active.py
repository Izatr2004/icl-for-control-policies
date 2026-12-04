"""Active RGB observation when the robot occludes the T. Separate deployment variant."""
import numpy as np

from camera_eval import CameraActor
from camera_pose import CameraPose


class ActiveCameraActor(CameraActor):
    def __init__(self, model, seed=21, mode='greedy'):
        super().__init__(model,seed,mode)
        self.moves = 0
        self.blind = 0
        self.withdraw = 0
        self.cooldown = 0
        self.side = 1.

    def step(self, obs):
        rgb = obs['rgb'].astype(float)
        foreground = (rgb[...,0] - rgb[...,1] > 45)
        count = np.count_nonzero(foreground)
        self.blind = self.blind+1 if count < 95 else 0
        self.cooldown = max(0, self.cooldown-1)
        if not self.withdraw and self.moves < 3 and not self.cooldown:
            first_view = self.actor is None and count < 180
            if first_view or self.blind >= 3:
                rows = np.nonzero(foreground)[0]
                self.side = 1. if not len(rows) or rows.mean()>47.5 else -1.
                self.withdraw = 10
                self.moves += 1
        if self.withdraw:
            # Pull to the left of the T and away from its occupied image half.
            # This clears the line of sight; it never commands a push.
            self.withdraw -= 1
            if (count >= 240 and self.withdraw < 7) or not self.withdraw:
                self.tracker = CameraPose()
                self.actor = None
                self.withdraw = 0
                self.cooldown = 15
                self.blind = 0
            else:
                xy,yaw = self.tracker.estimate(obs['rgb'])
                return np.array([-.85, .65*self.side, 1.]), xy, yaw
        return super().step(obs)

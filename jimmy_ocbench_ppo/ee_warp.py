"""Batched gripper-space ("ee") actions for OCBench MuJoCo Warp envs (block-lite).

Same convention as Nathan's ee_actions.py (CPU, used for the demos and BC):
  a_ee = [dx, dy, dz, dyaw, dgripper] / env._ee_action_delta, in [-1, 1]
Each step the target pinch pose = current pose + delta (yaw about z, lite mode has no tilt),
clipped to the workspace like CPU joint_position_action, then converted to the native 7-D joint
action by OCBench's own batched GPU IK (ee_targets_to_joint_actions), solved from the current joints.
"""
import numpy as np
from ocbench import lie


class EEConverter:
    def __init__(self, env):
        cpu = env._cpu_env
        self.env = env
        self.scale = cpu._ee_action_delta.astype(np.float64)            # (5,)
        self.D = lie.SO3(np.asarray([0.0, 1.0, 0.0, 0.0])).as_matrix()  # effector_down_rotation
        self.lo, self.hi = (np.asarray(b, np.float64) for b in cpu._workspace_bounds)

    def current(self, info):
        pos = np.asarray(info['proprio/effector_pos'], np.float64)
        R = np.asarray(info['proprio/effector_xmat'], np.float64).reshape(-1, 3, 3) @ self.D.T
        yaw = np.arctan2(R[:, 1, 0], R[:, 0, 0])
        grip = np.asarray(info['proprio/gripper_opening'], np.float64).reshape(-1)
        return pos, yaw, grip

    def to_joint(self, a_ee, info):
        d = np.clip(np.asarray(a_ee, np.float64), -1, 1) * self.scale
        pos, yaw, grip = self.current(info)
        tpos = np.clip(pos + d[:, :3], self.lo, self.hi)
        y = yaw + d[:, 3]; c, s = np.cos(y), np.sin(y)
        Rz = np.zeros((len(y), 3, 3)); Rz[:, 0, 0] = c; Rz[:, 0, 1] = -s; Rz[:, 1, 0] = s; Rz[:, 1, 1] = c; Rz[:, 2, 2] = 1
        txmat = Rz @ self.D
        tgrip = np.clip(grip + d[:, 4], 0.0, 1.0)
        return np.clip(self.env.ee_targets_to_joint_actions(tpos, txmat, tgrip), -1, 1)

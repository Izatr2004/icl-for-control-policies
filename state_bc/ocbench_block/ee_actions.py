"""Gripper-space ("end-effector") actions for OCBench block-lite, matching how the scripted expert acts.

The expert (ocbench.oracles CubePrimitive) plans gripper poses and every step calls
env.joint_position_action(target position, yaw / rotation, target gripper opening), which solves IK
from the arm's *current* joints. An ee action here is that call expressed relative to the current
state, normalized by the env's ee delta limits (lite: 0.25 m, 0.25 m, 0.25 m, 1.5 rad, 0.6):
    [dx, dy, dz, dyaw, dgripper] / EE_SCALE
ee_to_joint() turns it back into the env's native 7-D joint action with the same IK call, so a
policy that outputs ee actions is executed exactly like the expert. Lite mode has no tilt, so
target rotations are pure yaw.
"""
import numpy as np

from ocbench import lie


def ee_scale(env):
    return env.unwrapped._ee_action_delta.copy()


def _current(env):
    e = env.unwrapped
    pos = e._data.site_xpos[e._pinch_site_id].copy()
    rot = lie.SO3.from_matrix(e._data.site_xmat[e._pinch_site_id].copy().reshape(3, 3)) @ e._effector_down_rotation.inverse()
    grip = e._data.qpos[e._gripper_opening_joint_id] / 0.8
    return pos, rot.compute_yaw_radians(), grip


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def ee_to_joint(env, ee_norm):
    """Normalized ee action -> native normalized joint action (IK from the current joints)."""
    d = np.clip(np.asarray(ee_norm, np.float64), -1, 1) * ee_scale(env)
    pos, yaw, grip = _current(env)
    return env.unwrapped.joint_position_action(pos + d[:3], None, grip + d[4],
                                               effector_rotation=lie.SO3.from_z_radians(yaw + d[3]))


class Recorder:
    """Wraps env.unwrapped.joint_position_action and records each call as a normalized ee action."""

    def __init__(self, env):
        self.env, self.last = env, None
        e = env.unwrapped
        self._orig = e.joint_position_action

        def hook(effector_pos, effector_yaw, gripper_opening, effector_rotation=None):
            pos, yaw, grip = _current(env)
            rot = effector_rotation if effector_rotation is not None else lie.SO3.from_z_radians(effector_yaw)
            d = np.r_[np.asarray(effector_pos) - pos, wrap(rot.compute_yaw_radians() - yaw),
                      float(np.clip(gripper_opening, 0.0, 1.0)) - grip]
            self.last = (d / ee_scale(env)).astype(np.float32)
            return self._orig(effector_pos, effector_yaw, gripper_opening, effector_rotation=effector_rotation)

        e.joint_position_action = hook

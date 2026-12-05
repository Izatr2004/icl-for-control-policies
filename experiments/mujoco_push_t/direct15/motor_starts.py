"""Training reset distribution for direct, goal-conditioned MuJoCo PPO."""
import mujoco
import numpy as np
from ocbench import lie

from control import CENTER_XY, HALF_RANGE, LIFT_Z, PUSH_Z
from env import TARGET_YAW
from one_push import Curriculum, DIRECTION


# Fractions of the native pusher displacement, direction, yaw and distance.
# The last level calls the original reset without modifying any pose.
LEVELS = (
    ("aligned",             0.,   0.,   0.,   0.),
    ("offset-pusher",       .20,  0.,   0.,   0.),
    ("approach",            .60,  .10,  .07,  .12),
    ("random-pusher",      1.,    .30,  .20,  .35),
    ("turn-and-push",      1.,    .70,  .60,  .75),
    ("native",             1.,   1.,   1.,   1.),
)
NATIVE = len(LEVELS) - 1


class MotorStarts(Curriculum):
    def __init__(self, modality, level, mix, *, fast_ticks=False):
        super().__init__("full", modality)
        self.fast_ticks = fast_ticks
        self.arrivals = None
        self.practice_arrivals = False
        self.vary_push_bearing = False
        self.set_level(level, mix)

    def set_level(self, level, mix):
        if level not in range(len(LEVELS)):
            raise ValueError(f"Unknown motor reset level {level}")
        self.level, self.mix = level, mix

    def reset(self, **kwargs):
        native = super().reset(**kwargs)
        world = self.unwrapped
        rng = world.np_random
        level = self.level
        if self.mix and level < NATIVE:
            level = int(rng.choice([level, max(0, level-1), level+1, NATIVE],
                                   p=[.65, .10, .10, .15]))
        self.episode_level = level
        self.arrival_band = None
        self.reference_bearing = None
        self.seen_bands = set()
        if level == NATIVE:
            return native
        if self.practice_arrivals and self.mix and self.arrivals is not None and rng.random()<.20:
            self.arrival_band = self.arrivals.restore(self)
            if self.arrival_band:
                return self.observe(world.compute_observation()), world.get_reset_info()

        _, arm, direction, angle, distance = LEVELS[level]
        original, yaw = world.block_pose
        native_delta = world.goal_xy - original
        native_distance = np.linalg.norm(native_delta)
        native_bearing = np.arctan2(native_delta[1], native_delta[0])
        reverse = self.mix and self.vary_push_bearing and rng.random() < .5
        axis = -DIRECTION if reverse else DIRECTION
        self.reference_bearing = "toward-crossbar" if reverse else "toward-stem"
        # Both axial pushes start the tip 14.5 mm behind the physical face.
        staging_distance = .1375 + .0145 if reverse else .077
        bearing = np.arctan2(axis[1], axis[0])
        difference = native_bearing - bearing
        bearing += direction * np.arctan2(np.sin(difference), np.cos(difference))
        heading = np.array([np.cos(bearing), np.sin(bearing)])
        start = world.goal_xy - ((1-distance)*rng.uniform(.04,.05) + distance*native_distance)*heading
        yaw_error = yaw - TARGET_YAW
        yaw = TARGET_YAW + angle * np.arctan2(np.sin(yaw_error), np.cos(yaw_error))
        tip = world.tip
        behind = None
        if arm < 1.:
            # Draw an arc around the object rather than interpolating through it.
            staging = -axis
            offset = tip[:2] - start
            target_bearing = np.arctan2(offset[1], offset[0])
            base = np.arctan2(staging[1], staging[0])
            diff = target_bearing-base
            phi = base + arm*np.arctan2(np.sin(diff),np.cos(diff))
            radius = (1.-arm)*staging_distance + arm*max(.12,np.linalg.norm(offset))
            behind = start + radius*np.array([np.cos(phi),np.sin(phi)])
        return self.install_start(start, yaw, behind, .022 + arm*(tip[2]-.022))

    def step(self, action):
        if self.fast_ticks:
            obs, reward, terminated, truncated, info = self.motor_ticks(action)
        else:
            obs, reward, terminated, truncated, info = super().step(action)
        info["reset_level"] = self.episode_level
        info["arrival_start"] = self.arrival_band
        info["reference_bearing"] = self.reference_bearing
        if self.mix and self.level < NATIVE and self.arrivals is not None and not self.arrival_band:
            band = "on-goal" if info["success"] else ("near-goal" if info["overlap"]>=.75 else None)
            if band and band not in self.seen_bands:
                self.arrivals.record(self.unwrapped,band)
                self.seen_bands.add(band)
        return obs, reward, terminated, truncated, info

    def motor_ticks(self, action):
        """Execute the same five native control ticks, observing once per policy decision."""
        world = self.unwrapped
        a = np.clip(action, -1., 1.)
        target = np.r_[CENTER_XY+HALF_RANGE*a[:2], LIFT_Z if a[2]>0. else PUSH_Z]
        target = np.clip(target, *world._workspace_bounds)
        rotation = lie.SO3.from_z_radians(0.) @ world._effector_down_rotation
        attachment = lie.SE3.from_rotation_and_translation(rotation, target) @ world._T_pa
        pos, quat = attachment.translation(), attachment.rotation().wxyz
        before = self.potential()
        peak = displacement = 0.
        touched = False
        for _ in range(5):
            arm = world.data.qpos[world._arm_joint_ids]
            joints = world._ik.solve(pos=pos, quat=quat, curr_qpos=arm)
            opening = world.data.qpos[world._gripper_opening_joint_id] / .8
            cmd = world.normalize_action(np.r_[joints-arm, .8-opening])
            world.set_control(cmd)
            mujoco.mj_step(world.model, world.data, nstep=world._n_steps)
            mujoco.mj_rnePostConstraint(world.model, world.data)
            world.post_step()
            peak = max(peak, world.overlap)
            displacement = max(displacement, np.linalg.norm(world.block_pose[0]-self.start))
            touched |= any((i==self.stick_id and j in self.block_ids) or
                           (j==self.stick_id and i in self.block_ids) for i,j in world.data.contact.geom)
            deadline = world.truncate_episode()
            ended = world.terminate_episode() or deadline
            if ended:
                break
        info = world.get_step_info()
        info.update(contact=touched, displacement=float(displacement), peak=peak,
                    failure=world._failure, healthy=world._healthy)
        reward = self.potential()-before
        if info["success"]:
            reward += .25 + (5. if deadline else 0.)
        return self.observe(world.compute_observation()), reward, ended, False, info

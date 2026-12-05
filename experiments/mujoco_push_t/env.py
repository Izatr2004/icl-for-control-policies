"""Variable-goal Push-T on OCBench's MuJoCo arm and joint-delta controller."""
import math

import gymnasium as gym
import mujoco
import numpy as np
from ocbench.envs.manipulation_env import ManipulationEnv
from shapely import polygons
from shapely.geometry import box

CENTER = np.array([.44, 0.])
SIGNS = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]])
TARGET_YAW = -np.pi / 3
EPISODE_SECONDS = 15
CONTROL_HZ = 50
HORIZON = EPISODE_SECONDS * CONTROL_HZ
T_PARTS = (((0, -.0375), (.10, .025)), ((0, .0625), (.025, .075)))
SHAPE = box(-.10, -.0625, .10, -.0125).union(box(-.025, -.0125, .025, .1375))
OUTLINE_X, OUTLINE_Y = np.asarray(SHAPE.exterior.coords).T


def footprint(xy, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    # Match Shapely's rotation at exact multiples of a quarter turn.
    if abs(c) < 2.5e-16:
        c = 0.
    if abs(s) < 2.5e-16:
        s = 0.
    coordinates = np.column_stack((c*OUTLINE_X - s*OUTLINE_Y + xy[0],
                                   s*OUTLINE_X + c*OUTLINE_Y + xy[1]))
    return polygons(coordinates)


def maniskill_pose_reward(world):
    """Normalized PushT-v1 reward used by the variable-goal ManiSkill PPO reference."""
    if world._success:
        return 1.
    xy, yaw = world.block_pose
    distance = np.linalg.norm(xy-world.goal_xy)
    reach = np.linalg.norm(world.tip-world.data.joint("push_t_joint").qpos[:3])
    rotation = .5*((1+np.cos(yaw-TARGET_YAW))/2)**2
    translation = .5*(1-np.tanh(5*distance))**2
    return float((rotation+translation+np.sqrt(1-np.tanh(5*reach))/20)/3)


class PushT(ManipulationEnv):
    def __init__(self, modality="state", goal_visible=True, image_size=96,
                 quadrants=(1, 2, 3, 4), horizon=HORIZON):
        if modality not in {"state", "camera"}:
            raise ValueError("modality must be state or camera")
        if not quadrants or any(q not in (1, 2, 3, 4) for q in quadrants):
            raise ValueError("Choose goal quadrants from 1 to 4")
        self.modality = modality
        self.goal_visible = goal_visible
        self.quadrants = tuple(quadrants)
        self.horizon = horizon
        self.goal_xy = CENTER.copy()
        self._explicit_goal = None
        self._camera_option = mujoco.MjvOption()
        self._camera_option.geomgroup[3] = 0
        self.image_size = image_size
        super().__init__(control_timestep=1 / CONTROL_HZ, physics_timestep=.002, terminate_at_success=False,
                         visualize_info=False, width=image_size, height=image_size)
        self._arm_sampling_bounds = np.array([[.28, -.23, .065], [.59, .23, .13]])
        self._workspace_bounds[0, 2] = .009

    def set_tasks(self):
        self.task_infos = [{"task_name": "push_t"}]

    def build_mjcf_model(self):
        root = super().build_mjcf_model()
        pinch = next(s for s in root.find_all("site") if s.name == "pinch")
        base = np.asarray(pinch.pos).copy()
        tip = base + [0, 0, .065]
        pinch.parent.add("geom", name="push_t_stick", type="capsule", fromto=(*base, *tip),
                         size=(.008,), rgba=(.15, .15, .16, 1), mass=.02, friction=(.8, .005, .0001))
        pinch.pos = tip
        return root

    def add_objects(self, arena):
        block = arena.worldbody.add("body", name="push_t_block", pos=(.44, 0, .021))
        block.add("freejoint", name="push_t_joint")
        goal = arena.worldbody.add("body", name="push_t_goal", mocap=True, pos=(.44, 0, .001))
        for i, ((x, y), (hx, hy)) in enumerate(T_PARTS):
            block.add("geom", name=f"t_part_{i}", type="box", pos=(x, y, 0), size=(hx, hy, .02),
                      mass=.12 if i == 0 else .09, rgba=(.87, .19, .18, 1), friction=(.45, .004, .0001))
            goal.add("geom", name=f"t_goal_{i}", type="box", pos=(x, y, 0), size=(hx, hy, .001),
                     group=3, contype=0, conaffinity=0, rgba=(.2, .65, .28, .65))
        arena.worldbody.add("camera", name="front", pos=(.96, -.65, .70),
                            xyaxes=(.78, .62, 0, -.37, .47, .80))
        arena.worldbody.add("camera", name="overhead", pos=(.46, 0, .86),
                            xyaxes=(1, 0, 0, 0, 1, 0), fovy=49)

    def post_compilation_objects(self):
        self.goal_mocap = int(self.model.body("push_t_goal").mocapid[0])

    def reset(self, *, seed=None, options=None):
        self._explicit_goal = (options or {}).get("goal_xy")
        return super().reset(seed=seed, options=options)

    def initialize_episode(self):
        self._elapsed_steps = 0
        q = self.np_random.choice(self.quadrants)
        self.goal_xy = (CENTER + SIGNS[q - 1] * self.np_random.uniform([.025, .035], [.095, .17])
                        if self._explicit_goal is None else np.asarray(self._explicit_goal, dtype=float))
        if self.goal_xy.shape != (2,) or not np.isfinite(self.goal_xy).all():
            raise ValueError("goal_xy must contain two finite coordinates")
        self.goal_shape = footprint(self.goal_xy, TARGET_YAW)
        starts = self.np_random.uniform([.28, -.24], [.60, .24], size=(128, 2))
        distances = np.linalg.norm(starts - self.goal_xy, axis=1)
        valid = starts[(distances >= .08) & (distances <= .30)]
        if not len(valid):
            raise ValueError("No valid block start for sampled goal")
        xy = valid[0]
        heading = self.np_random.uniform(-np.pi, np.pi)
        self.data.joint("push_t_joint").qpos[:] = [*xy, .021, np.cos(heading/2), 0, 0, np.sin(heading/2)]
        self.data.mocap_pos[self.goal_mocap] = [*self.goal_xy, .001]
        self.data.mocap_quat[self.goal_mocap] = [np.cos(TARGET_YAW/2), 0, 0, np.sin(TARGET_YAW/2)]
        self.data.qpos[self._arm_joint_ids] = self._home_qpos
        mujoco.mj_forward(self.model, self.data)
        for _ in range(16):
            self.initialize_arm()
            if np.linalg.norm(self.tip[:2] - xy) >= .12:
                break
        else:
            raise RuntimeError("Could not sample a stick start clear of the block")
        self.set_control(np.zeros(7))
        self.pre_step()
        self.post_step()

    @property
    def tip(self):
        return self.data.site_xpos[self._pinch_site_id].copy()

    @property
    def block_pose(self):
        q = self.data.joint("push_t_joint").qpos
        w, x, y, z = q[3:]
        return q[:2].copy(), np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z))

    def post_step(self):
        self._elapsed_steps += 1
        xy, yaw = self.block_pose
        self.overlap = self.goal_shape.intersection(footprint(xy, yaw)).area / SHAPE.area
        self._success = bool(self.overlap >= .90)

    def truncate_episode(self):
        return self._elapsed_steps > self.horizon

    def compute_reward(self):
        xy, yaw = self.block_pose
        distance = np.linalg.norm(xy - self.goal_xy)
        tip_distance = np.linalg.norm(self.tip[:2] - xy)
        return float(3*self.overlap + 2*self._success - 2*distance
                     - .2 * (1-np.cos(yaw-TARGET_YAW)) - .2*tip_distance)

    def state(self):
        return np.concatenate((self.data.qpos, self.data.qvel, self.data.act)).astype(np.float32)

    def proprio(self):
        return np.concatenate((self.data.qpos[self._arm_joint_ids], self.data.qvel[self._arm_joint_ids],
                               self.tip, self.data.qpos[[self._gripper_opening_joint_id]])).astype(np.float32)

    def goal_obs(self):
        return (self.goal_xy - CENTER).astype(np.float32)*5

    def camera(self):
        return self.render(camera="overhead", scene_option=self._camera_option)

    def compute_observation(self):
        if self.modality == "state":
            state = self.state()
            return np.concatenate((state, self.goal_obs())) if self.goal_visible else state
        return self.camera_observation()

    def camera_observation(self):
        obs = {"rgb": self.camera(), "proprio": self.proprio()}
        if self.goal_visible:
            obs["goal"] = self.goal_obs()
        return obs

    @property
    def observation_space(self):
        if self._model is None:
            self.reset()
        if self.modality == "state":
            return gym.spaces.Box(-np.inf, np.inf, (self.state().size + 2 * self.goal_visible,), np.float32)
        return self.camera_observation_space()

    def camera_observation_space(self):
        if self._model is None:
            self.reset()
        spaces = {"rgb": gym.spaces.Box(0, 255, (self.image_size, self.image_size, 3), np.uint8),
                  "proprio": gym.spaces.Box(-np.inf, np.inf, (self.proprio().size,), np.float32)}
        if self.goal_visible:
            spaces["goal"] = gym.spaces.Box(-np.inf, np.inf, (2,), np.float32)
        return gym.spaces.Dict(spaces)

    def get_step_info(self):
        return {"success": self._success, "overlap": self.overlap, "goal_xy": self.goal_xy.copy()}

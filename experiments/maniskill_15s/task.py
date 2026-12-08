"""Goal-conditioned ManiSkill Push-T for the 15-second teacher experiments."""
import sapien
from mani_skill.utils.registration import register_env
from pusht_vargoal import EPISODE_STEPS, PushTVarGoalEnv

ENV_ID = "PushTVarGoal15s-v1"
STEPS = EPISODE_STEPS
BRANCH_ENV_ID = "PushTVarGoalBranch5s-v1"
NEIL_15S_ENV_ID = "PushTVarGoalNeil15s-v1"


@register_env(BRANCH_ENV_ID, max_episode_steps=100)
class PushTBranchGoal(PushTVarGoalEnv):
    """Jimmy's resets and state, with Neil's RGB camera and explicit goal position."""

    def _get_obs_extra(self, info):
        extra = super()._get_obs_extra(info)
        if self.obs_mode == "rgb":
            extra["goal_pos"] = self.goal_tee.pose.p
        return extra


@register_env(NEIL_15S_ENV_ID, max_episode_steps=STEPS)
class PushTNeil15s(PushTBranchGoal):
    """Neil's goal-visible 128px camera and randomized starts, with a 15-second deadline."""


@register_env(ENV_ID, max_episode_steps=STEPS)
class PushTVarGoal15s(PushTVarGoalEnv):
    def _load_scene(self, options):
        super()._load_scene(options)
        if self.obs_mode == "rgb":
            # Keep the kinematic target pose for rewards and the teacher's goal input.
            # Remove only its display geometry before the cameras are initialized.
            for entity in self.goal_tee._objs:
                body = entity.find_component_by_type(sapien.render.RenderBodyComponent)
                entity.remove_component(body)

    def _get_obs_extra(self, info):
        extra = super()._get_obs_extra(info)
        if self.obs_mode == "rgb":
            extra["goal_xy"] = self.goal_tee.pose.p[:, :2]
        return extra

    @property
    def _default_sensor_configs(self):
        cameras = super()._default_sensor_configs
        for camera in cameras:
            camera.width = camera.height = 64
        return cameras

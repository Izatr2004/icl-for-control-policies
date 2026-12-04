"""Run the pinned ManiSkill PPO baseline with privileged simulator state."""
import runpy
import sys
from pathlib import Path

from mani_skill.envs.tasks.tabletop.push_t import PushTEnv
from mani_skill.utils.registration import register_env

from common import CONTROLLER, HORIZON


@register_env("PushTFullState-v1", max_episode_steps=HORIZON)
class PushTFullStateEnv(PushTEnv):
    def _get_obs_extra(self, info):
        obs = super()._get_obs_extra(info)
        if self.obs_mode_struct.use_state:
            obs["sim_state"] = self.get_state()
        return obs


if __name__ == "__main__":
    upstream = Path(__file__).resolve().parents[1] / ".local/ManiSkill"
    script = upstream / "examples/baselines/ppo/ppo.py"
    sys.argv[1:1] = [
        "--env-id", "PushTFullState-v1", "--control-mode", CONTROLLER,
        "--num-envs", "1024", "--num-steps", "100", "--num-eval-steps", str(HORIZON),
        "--num-minibatches", "32", "--update-epochs", "8", "--num-eval-envs", "16",
        "--gamma", "0.99", "--total-timesteps", "25000000", "--no-capture-video", "--no-partial-reset",
    ]
    runpy.run_path(str(script), run_name="__main__")

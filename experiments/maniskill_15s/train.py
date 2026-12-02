"""Register the 15-second task and dispatch to the installed ManiSkill PPO runner."""
import runpy
import sys
from pathlib import Path

import task

if __name__ == "__main__":
    mode = sys.argv.pop(1)
    baseline = {"state": "ppo.py", "camera": "ppo_rgb.py"}[mode]
    root = Path(__file__).resolve().parents[2]
    script = root / ".local/ManiSkill/examples/baselines/ppo" / baseline
    # The project's wrapper saves Adam alongside the weights for continuation.
    wrapper = root / ".local/vargoal/state_rl/run_ppo.py"
    sys.argv = [str(wrapper), str(script), "--env-id", task.ENV_ID, *sys.argv[1:]]
    runpy.run_path(str(wrapper), run_name="__main__")

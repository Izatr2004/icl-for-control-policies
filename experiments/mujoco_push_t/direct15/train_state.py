"""Train direct Cartesian state PPO from scratch, then freeze before paired testing."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from benchmark import evaluate, write
from delta_control import DELTA_XY_METERS, DeltaXY
from ppo import save


ROOT = Path("runs/mujoco-pusht/direct15")
CONDITIONS = {
    "full": dict(training=311_100_000, development=314_000_000, test=315_000_000),
    "aligned": dict(training=316_100_000, development=316_300_000, test=316_500_000),
}
CHECKPOINT_EPISODES = (16, 32, 64)


def evaluate_state(model, stage, base, per_quadrant):
    return evaluate(True, base, per_quadrant, model, make_env=lambda: DeltaXY("state", stage))


def rank(report):
    return report["finished"], report["reached"], report["mean_peak"]


def train(stage):
    seeds = CONDITIONS[stage]
    folder = ROOT / f"ppo-state-{stage}"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (folder / "test.json").exists() or (folder / "pilot-only.json").exists():
            return
        design = dict(stage=stage, seeds=seeds, candidate_episodes=CHECKPOINT_EPISODES,
                      development_per_quadrant=3, test_per_quadrant=10, minimum_dev_finishes_for_test=6,
                      maximum_episode_decisions=150, decision_hz=10,
                      delta_xy_per_axis_meters=DELTA_XY_METERS, observation="shared-xy state (50 values)",
                      reward="ProgressXY, including the 15-second finish bonus",
                      policy="64-64 tanh Gaussian PPO with gSDE resampled every 12 decisions",
                      initialization="random; independently initialized for each reset condition")
        write(folder / "protocol.json", design)
        if not (folder / "selection.json").exists():
            env = DummyVecEnv([lambda: DeltaXY("state", stage) for _ in range(2)])
            try:
                latest = folder / "latest.zip"
                if latest.exists():
                    model = PPO.load(latest, env=env, device="cpu")
                    model.set_random_seed(seeds["training"] + model.num_timesteps)
                else:
                    model = PPO(
                        "MlpPolicy", env, n_steps=150, batch_size=60, n_epochs=6,
                        gamma=.99, gae_lambda=.95, learning_rate=.0006,
                        use_sde=True, sde_sample_freq=12, target_kl=.035,
                        policy_kwargs=dict(net_arch=dict(pi=[64, 64], vf=[64, 64]),
                                           activation_fn=torch.nn.Tanh, log_std_init=-1.35),
                        seed=seeds["training"], device="cpu",
                    )
                for count in CHECKPOINT_EPISODES:
                    checkpoint = folder / f"episode-{count}.zip"
                    if not checkpoint.exists():
                        steps = count * 150 - model.num_timesteps
                        if steps < 0:
                            raise RuntimeError(f"Missing historical checkpoint {checkpoint}")
                        if steps:
                            model.learn(steps, reset_num_timesteps=False)
                        save(model, checkpoint)
                        save(model, latest)
                    dev = folder / f"development-{count}.json"
                    if not dev.exists():
                        candidate = PPO.load(checkpoint, device="cpu")
                        result = evaluate_state(candidate, stage, seeds["development"], 3)
                        write(dev, result)
                        print("development", stage, count, rank(result), flush=True)
                reports = {n: json.loads((folder / f"development-{n}.json").read_text())
                           for n in CHECKPOINT_EPISODES}
                best = max(CHECKPOINT_EPISODES, key=lambda n: rank(reports[n]))
                source = folder / f"episode-{best}.zip"
                if reports[best]["finished"] < 6:
                    write(folder / "pilot-only.json", dict(episodes=best, checkpoint=source.name,
                          development_rank=rank(reports[best]), heldout_opened=False))
                    print("Pilot below development gate; preserving untouched test", flush=True)
                    return
                write(folder / "selection.json", dict(episodes=best, checkpoint=source.name,
                      sha256=hashlib.sha256(source.read_bytes()).hexdigest(), development_rank=rank(reports[best])))
            finally:
                env.close()
        selected = json.loads((folder / "selection.json").read_text())
        checkpoint = folder / selected["checkpoint"]
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != selected["sha256"]:
            raise RuntimeError("Selected policy changed after it was frozen")
        frozen = PPO.load(checkpoint, device="cpu")
        result = evaluate_state(frozen, stage, seeds["test"], 10)
        write(folder / "test.json", result)
        print("test", stage, result["finished"], result["episodes"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=tuple(CONDITIONS), default="full")
    options = parser.parse_args()
    torch.set_num_threads(1)
    train(options.stage)

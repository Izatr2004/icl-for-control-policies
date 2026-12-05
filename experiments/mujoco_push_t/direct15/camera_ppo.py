"""Reward-only PPO from overhead RGB, robot proprioception and the teacher's goal."""
import argparse
import hashlib
import json
import os
import shutil
import time

import mujoco
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

from benchmark import write
from camera_branch import ORIGINAL, SPATIAL, TRIGGER
from camera_spatial import VisibleColorMoments, transfer
from delta_control import DeltaXY
from direct_task import DirectTeacherEnv
from ppo import save
from vision_policy import VisualFeatures


ROOT = ORIGINAL
TRAIN_SEED = 1_310_030_000
DEV_SEED = 1_320_000_000
ROLLOUT = 300  # Two complete, independently reset physical episodes.
DEV_STEPS = (2_400, 9_600, 38_400, 76_800, 153_600, 307_200, 614_400, 1_228_800)
# 96k is reserved for a separately labelled state/camera reward comparison.
ARCHIVE_STEPS = {*DEV_STEPS, 96_000}
DESIGN = dict(
    training_seed=TRAIN_SEED, development_seed=DEV_SEED, heldout_seed=1_330_000_000,
    development_candidates=list(DEV_STEPS), development_per_quadrant=3, heldout_per_quadrant=10,
    minimum_development_finishes=9, strong_heldout_finishes=32, rollout_length=ROLLOUT,
    observation=["96x96 target-hidden overhead RGB", "16 robot proprioceptive scalars", "teacher goal XY"],
    action="2 cm tip-relative XY per axis and signed lift, at 10 Hz for 150 decisions",
    initialization="random CNN and actor/critic", demonstration_count=0, curriculum="natural resets throughout",
    reward="DirectTeacherEnv signed approach/footprint progress, contact and on-goal/deadline bonuses",
    renderer="stock camera geometry for all runs; shadows, reflections and MSAA disabled only in training",
    exploration="generalized state-dependent exploration, resampled every 10 decisions",
)


def verify_observation(env):
    sizes = {k: s.shape for k, s in env.observation_space.spaces.items()}
    if sizes != {"rgb": (96, 96, 3), "proprio": (16,), "goal": (2,)}:
        raise RuntimeError(f"Unexpected policy observation contract: {sizes}")
    e = env.unwrapped
    if any(e._camera_option.geomgroup[e.model.geom_group[e.model.geom(f"t_goal_{i}").id]] for i in (0, 1)):
        raise RuntimeError("Goal marker is visible in the overhead camera")


def make_training_env():
    env = DirectTeacherEnv("camera")
    verify_observation(env)
    e = env.unwrapped
    e.model.vis.quality.offsamples = 0

    def lighting(scene):
        scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0

    e.camera = lambda: e.render(camera="overhead", scene_option=e._camera_option, scene_callback=lighting)
    return env


def new_policy(env, spatial=False):
    features = VisibleColorMoments if spatial else VisualFeatures
    return PPO("MultiInputPolicy", env, seed=TRAIN_SEED, device="cpu", n_steps=ROLLOUT,
               batch_size=60, n_epochs=6, learning_rate=3e-4, gamma=.995, gae_lambda=.95,
               clip_range=.2, target_kl=.035, ent_coef=.001, use_sde=True, sde_sample_freq=10,
               policy_kwargs=dict(features_extractor_class=features, activation_fn=torch.nn.Tanh,
                                  net_arch=dict(pi=[128, 128], vf=[128, 128]), log_std_init=-1.65))


class TrainingBehaviour(BaseCallback):
    def __init__(self):
        super().__init__()
        self.episodes = []
        self.reset_stats()

    def reset_stats(self):
        self.contact = self.moved = False
        self.peak = self.reward = 0.
        self.ticks = self.low = 0

    def _on_step(self):
        info = self.locals["infos"][0]
        self.contact |= bool(info["contact"])
        self.moved |= info["displacement"] > .02
        self.peak = max(self.peak, float(info["peak"]))
        self.reward += float(self.locals["rewards"][0])
        self.low += int(self.locals["actions"][0, 2] <= 0.)
        self.ticks += 1
        if self.locals["dones"][0]:
            if self.ticks != 150:
                raise RuntimeError(f"Natural task lasted {self.ticks} instead of 150 decisions")
            self.episodes.append(dict(contact=bool(self.contact), moved=bool(self.moved), reached=self.peak >= .9,
                                      finished=bool(info["success"]), peak=self.peak, return_sum=self.reward,
                                      low_decisions=self.low, final=float(info["overlap"])))
            self.reset_stats()
        return True


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def copy_checkpoint(source, destination):
    tmp = destination.with_suffix(".partial")
    shutil.copyfile(source, tmp)
    tmp.replace(destination)


def archive(latest, steps):
    candidate = ROOT / f"step-{steps:09d}.zip"
    if latest.is_file() and steps in ARCHIVE_STEPS and not candidate.exists():
        copy_checkpoint(latest, candidate)


def save_probe_frames(model):
    """Reuse the existing PPO observations for the bounded, episode-disjoint readout test."""
    if ROOT != ORIGINAL:
        return
    directory = ROOT / "probe-frames"
    directory.mkdir(exist_ok=True)
    if len(list(directory.glob("*.npz"))) >= 64:
        return
    obs = model.rollout_buffer.observations
    rgb = obs["rgb"].reshape(ROLLOUT, 3, 96, 96)
    proprio = obs["proprio"].reshape(ROLLOUT, 16)
    goal = obs["goal"].reshape(ROLLOUT, 2)
    ticks = np.arange(0, 150, 15)
    for slot in (0,1):
        episode = model.num_timesteps // 150 - 2 + slot
        sample = 150*slot + ticks
        dest = directory / f"episode-{episode:07}.npz"
        tmp = dest.with_suffix(".tmp")
        with tmp.open("wb") as out:
            np.savez_compressed(out, rgb=rgb[sample].astype(np.uint8).transpose(0,2,3,1),
                                proprio=proprio[sample], goal=goal[sample], episode=episode, ticks=ticks)
        tmp.replace(dest)


def current_step():
    p = ROOT / "progress.json"
    return json.loads(p.read_text())["steps"] if p.is_file() else (TRIGGER if ROOT == SPATIAL else 0)


def candidate_steps():
    return [s for s in DEV_STEPS if ROOT == ORIGINAL or s > TRIGGER]


def verified_parent():
    source = ORIGINAL / f"step-{TRIGGER:09d}.zip"
    decision = json.loads((SPATIAL / "decision.json").read_text())
    if not decision["activated"] or decision["sha256"] != checksum(source):
        raise RuntimeError("Unregistered or changed spatial continuation checkpoint")
    return source


def train_block(updates, software):
    latest = ROOT / "latest.zip"
    env = make_training_env()
    try:
        if latest.exists():
            model = PPO.load(latest, env=env, device="cpu")
        elif ROOT == SPATIAL:
            original = PPO.load(verified_parent(), device="cpu")
            model = transfer(original, new_policy(env, spatial=True))
        else:
            model = new_policy(env)
        if not (ROOT / "initial.zip").exists():
            save(model, ROOT / "initial.zip")
        steps = model.num_timesteps
        archive(latest, steps)
        if steps % ROLLOUT:
            raise ValueError("Training must resume on a complete PPO update")
        if steps in candidate_steps() and not (ROOT / f"dev-{steps}-complete.json").exists():
            # Recover a candidate whose model was committed immediately before interruption.
            write(ROOT / "progress.json", dict(steps=steps, update=steps//ROLLOUT))
            return
        target = next(s for s in candidate_steps() if s > steps)
        updates = min(updates, (target-steps)//ROLLOUT)
        block_started = time.monotonic()
        for update in range(updates):
            # A change of renderer or block length must not change the next
            # physical reset seed or the sampled exploration noise.
            model.set_random_seed(TRAIN_SEED + model.num_timesteps)
            model.set_env(model.get_env(), force_reset=True)
            behaviour = TrainingBehaviour()
            started = time.monotonic()
            model.learn(ROLLOUT, reset_num_timesteps=False, callback=behaviour, log_interval=None)
            save_probe_frames(model)
            if len(behaviour.episodes) != 2 or behaviour.ticks:
                raise RuntimeError("A complete PPO update must contain two full episodes")
            steps = model.num_timesteps
            save(model, latest)
            archive(latest, steps)
            report = dict(steps=steps, update=steps//ROLLOUT, rollout_seconds=time.monotonic()-started,
                          renderer="software EGL" if software else "hardware EGL", episodes=behaviour.episodes,
                          losses={k: float(v) for k,v in model.logger.name_to_value.items()
                                  if k.startswith("train/") and np.isscalar(v)})
            write(ROOT / "updates" / f"{steps:09d}.json", report)
            write(ROOT / "progress.json", dict(steps=steps, update=steps//ROLLOUT))
            print(f"PPO {steps:,} decisions; finishes {sum(e['finished'] for e in behaviour.episodes)}/2; "
                  f"max overlap {max(e['peak'] for e in behaviour.episodes):.3f}; "
                  f"{report['rollout_seconds']:.1f} s/update", flush=True)
            # One nice CPU thread is used throughout. Bound hardware occupancy
            # by elapsed time, accounting for slow frames on a busy host.
            if update+1 < updates and time.monotonic()-block_started+report["rollout_seconds"] > 36.:
                break
    finally:
        env.close()


def evaluate(steps, episodes, heldout=False):
    if heldout and os.getenv("LIBGL_ALWAYS_SOFTWARE") != "1":
        raise RuntimeError("Camera PPO and BC use matching stock software EGL for every held-out query")
    env = DeltaXY("camera")
    verify_observation(env)
    path = ROOT / ("test.json" if heldout else f"dev-{steps}.json")
    checkpoint = ROOT / ("selected.zip" if heldout else "latest.zip")
    digest = checksum(checkpoint)
    total = 40 if heldout else 12
    base = DESIGN["heldout_seed"] if heldout else DEV_SEED
    if heldout and digest != json.loads((ROOT / "selection.json").read_text())["checkpoint_sha256"]:
        raise RuntimeError("The selected checkpoint changed after development")
    rows = []
    if path.exists():
        prior = json.loads(path.read_text())
        if prior["checkpoint_sha256"] != digest:
            raise RuntimeError("Evaluation checkpoint changed on resumption")
        rows = prior["rows"]
        expected_seeds = [base + 10_000*(n % 4 + 1) + n//4 for n in range(total)]
        if [r["seed"] for r in rows] != expected_seeds[:len(rows)]:
            raise RuntimeError("Saved evaluation rows do not match the registered reset order")
        if heldout and any(r["stock_renderer"] != "software" for r in rows):
            raise RuntimeError("The held-out camera comparison requires a single common renderer")
    try:
        actor = PPO.load(checkpoint, device="cpu")
        for n in range(len(rows), min(total, len(rows)+episodes)):
            q, i = n%4 + 1, n//4
            seed = base + 10_000*q + i
            env.unwrapped.quadrants = (q,)
            obs, _ = env.reset(seed=seed)
            peak = 0.
            contact = moved = False
            low_commands = 0
            xy_motion = 0.
            start_tip = env.unwrapped.tip[:2].copy()
            max_tip_travel = 0.
            min_tip_to_block = float("inf")
            for tick in range(150):
                action, _ = actor.predict(obs, deterministic=True)
                obs, _, t, u, info = env.step(action)
                if bool(t or u) != (tick == 149):
                    raise RuntimeError("Unexpected development horizon")
                peak = max(peak, float(info["peak"]))
                contact |= bool(info["contact"])
                moved |= info["displacement"] > .02
                low_commands += int(action[2] <= 0.)
                xy_motion += float(np.linalg.norm(action[:2]))*.02
                tip = env.unwrapped.tip[:2]
                max_tip_travel = max(max_tip_travel, float(np.linalg.norm(tip - start_tip)))
                min_tip_to_block = min(min_tip_to_block, float(np.linalg.norm(tip - env.unwrapped.block_pose[0])))
            backend = os.getenv("ICL_RENDERER_BUS", "software" if os.getenv("LIBGL_ALWAYS_SOFTWARE") == "1" else "hardware")
            rows.append(dict(seed=seed, quadrant=q, reached=peak>=.9, finished=bool(info["success"]),
                             peak=peak, final=float(info["overlap"]), contact=bool(contact), moved=bool(moved),
                             stock_renderer=backend, low_commands=low_commands, mean_xy_delta_m=xy_motion/150.,
                             max_tip_travel_m=max_tip_travel, min_tip_to_block_center_m=min_tip_to_block))
            report = dict(steps=steps, checkpoint_sha256=digest, episodes=len(rows),
                          reached=sum(r["reached"] for r in rows), finished=sum(r["finished"] for r in rows),
                          mean_peak=float(np.mean([r["peak"] for r in rows])), rows=rows)
            write(path, report)
        if len(rows) == total:
            report = json.loads(path.read_text())
            if heldout:
                write(ROOT / "test-complete.json", dict(episodes=total, finished=report["finished"],
                      meets_qualification=report["finished"] >= DESIGN["strong_heldout_finishes"],
                      checkpoint_sha256=digest))
                return
            if report["finished"] >= DESIGN["minimum_development_finishes"]:
                copy_checkpoint(checkpoint, ROOT / "selected.zip")
                write(ROOT / "selection.json", dict(steps=steps, checkpoint_sha256=digest,
                                                    development_finishes=report["finished"], development=path.name))
            elif steps == DEV_STEPS[-1]:
                write(ROOT / "budget-complete.json", dict(steps=steps, development_finishes=report["finished"]))
            write(ROOT / f"dev-{steps}-complete.json", dict(steps=steps, checkpoint_sha256=digest))
            print(f"Stock-camera development at {steps:,}: {report['finished']}/12 finishes", flush=True)
    finally:
        env.close()


def main():
    global ROOT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("original", "spatial"), default="original")
    parser.add_argument("--updates", type=int, default=1)
    parser.add_argument("--eval-episodes", type=int, default=1)
    args = parser.parse_args()
    if args.updates < 1 or args.eval_episodes < 1:
        parser.error("Positive block sizes are required")
    ROOT = ORIGINAL if args.arm == "original" else SPATIAL
    ROOT.mkdir(parents=True, exist_ok=True)
    design = ROOT / "protocol.json"
    protocol = DESIGN.copy()
    if ROOT == SPATIAL:
        protocol.update(
            development_candidates=candidate_steps(),
            initialization=f"Step {TRIGGER} original CNN and optimizer, zero initial image-moment projection",
            parent_sha256=checksum(verified_parent()),
            image_features="11 red-silhouette statistics computed solely from each current RGB frame",
            qualification="First 9/12 nominee across both registered branches opens the common sealed starts",
        )
    if design.exists() and json.loads(design.read_text()) != protocol:
        raise RuntimeError("Run directory contains a different design")
    if not design.exists():
        write(design, protocol)
    if (ROOT / "test-complete.json").exists() or (ROOT / "budget-complete.json").exists():
        return
    torch.set_num_threads(1)
    steps = current_step()
    if (ROOT / "selection.json").exists():
        evaluate(steps, args.eval_episodes, heldout=True)
    elif steps in candidate_steps() and not (ROOT / f"dev-{steps}-complete.json").exists():
        evaluate(steps, args.eval_episodes)
    else:
        train_block(args.updates, os.getenv("LIBGL_ALWAYS_SOFTWARE")=="1")


if __name__ == "__main__":
    main()

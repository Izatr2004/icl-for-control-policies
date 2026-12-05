"""Train a goal-conditioned, reward-only PPO that emits a motor action at every tick."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv

from benchmark import write
from direct_task import DirectTeacherEnv
from ppo import save
from state_features import PhysicalState, enable_all_measurements
from state_exploration import change_scale
from train_state import evaluate_state, rank


ROOT = Path("runs/mujoco-pusht/direct15/direct-teachers-v2/ppo-state")
ORIGINAL = ROOT
CONTINUATION_STEP = 96_000
FULL_INPUT_STEP = 144_000
TRAIN_SEED = 1_310_010_000
DEV_BASE = 1_320_000_000
TEST_BASE = 1_330_000_000
ROLL_OUT = 300 * 2
STEPS = (2_400, 9_600, 24_000, 48_000, 96_000, 192_000, 384_000,
         600_000, 900_000, 1_200_000, 1_800_000, 2_400_000)
SAVE_INTERVAL = 4_800


class TrainingSummary(BaseCallback):
    def __init__(self, env_count):
        super().__init__()
        self.contact = np.zeros(env_count, dtype=bool)
        self.moved = np.zeros(env_count, dtype=bool)
        self.reached = np.zeros(env_count, dtype=bool)
        self.counts = dict(episodes=0, contact=0, moved=0, reached=0, finished=0)

    def _on_step(self):
        for j, info in enumerate(self.locals["infos"]):
            self.contact[j] |= info["contact"]
            self.moved[j] |= info["displacement"] > .02
            self.reached[j] |= info["peak"] >= .90
            if self.locals["dones"][j]:
                self.counts["episodes"] += 1
                self.counts["contact"] += int(self.contact[j])
                self.counts["moved"] += int(self.moved[j])
                self.counts["reached"] += int(self.reached[j])
                self.counts["finished"] += int(info["success"])
                self.contact[j] = self.moved[j] = self.reached[j] = False
        return True


def new_model(env):
    return PPO("MlpPolicy", env, device="cpu", seed=TRAIN_SEED,
               n_steps=300, batch_size=100, n_epochs=7, gamma=.99, gae_lambda=.96,
               learning_rate=3e-4, clip_range=.2, ent_coef=.001, target_kl=.045,
               use_sde=True, sde_sample_freq=8,
               policy_kwargs=dict(features_extractor_class=PhysicalState,
                                  net_arch=dict(pi=[128,128], vf=[128,128]),
                                  activation_fn=torch.nn.Tanh, log_std_init=-1.05))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def train(version, all_measurements, stop_after=None, direction_step=None, exploration_step=None):
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / "writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        handoff = ROOT/"natural-reset-handoff.json"
        if handoff.exists():
            candidate = ROOT/json.loads(handoff.read_text())["checkpoint"]
        else:
            candidate = with_guard(version, all_measurements, stop_after, direction_step, exploration_step)
    if candidate is not None:
        from state_natural_curriculum import run
        run(candidate)


def with_guard(version, all_measurements, stop_after, direction_step, exploration_step):
    frozen = ROOT / "frozen.json"
    if (ROOT / "qualification.json").is_file() or (ROOT / "budget.json").is_file():
        return
    design = dict(policy="independent stable-baselines3 PPO, MLP 128x128, gSDE/8",
                  reset="natural randomized arm, movable T pose and goal for every episode",
                  horizon=150, action="tip-relative 2 cm per axis plus signed lift at 10 Hz",
                  observation="measured joint state, tip/T/goal offsets, yaw, block velocity",
                  training_reward="direct_task.DirectTeacherEnv; goal and contact geometry used only in scalar reward",
                  train_seed=TRAIN_SEED, development_base=DEV_BASE, qualification_base=TEST_BASE,
                  development_goals_per_quadrant=3, qualification_goals_per_quadrant=10,
                  development_steps=list(STEPS), checkpoint_interval=SAVE_INTERVAL,
                  freeze="first scheduled deterministic natural-reset development check with >=9/12 finishes",
                  qualification="evaluate the frozen digest once on 40 matched natural resets")
    checkpoints = STEPS
    start_from = None
    if version == "sustained":
        start_from = ORIGINAL / f"candidate-{CONTINUATION_STEP}.zip"
        prior = json.loads((ORIGINAL / f"development-{CONTINUATION_STEP}.json").read_text())
        if prior["finished"] != 0 or prior["mean_peak"] >= .35:
            raise ValueError("The original training run did not meet the registered plateau criterion")
        checkpoints = (108_000,120_000,144_000,*(s for s in STEPS if s > CONTINUATION_STEP))
        design.update(training_reward="direct_task.DirectTeacherEnv(sustained), 0.075 per tick times realized pose potential improvement over reset",
                      development_steps=list(checkpoints), parent_checkpoint=str(start_from),
                      parent_sha256=digest(start_from), parent_step=CONTINUATION_STEP,
                      trigger="at 96000 development has zero finishes and mean peak overlap below 0.35")
    if all_measurements:
        start_from = ORIGINAL.parent / "ppo-state-sustained" / f"candidate-{FULL_INPUT_STEP}.zip"
        checkpoints = (156_000, 168_000, *(s for s in STEPS if s > FULL_INPUT_STEP))
        design.update(observation="All 50 simulator/goal measurements via trainable projection, plus physical offsets",
                      encoder_history="First 144000 reward-only decisions used 28 physical features; full projection starts at zero",
                      parent_step=FULL_INPUT_STEP, parent_checkpoint=str(start_from),
                      parent_sha256=digest(start_from), development_steps=list(checkpoints))
    if version == "directional":
        full_source = ORIGINAL.parent / "ppo-state-full-sustained"
        decision = json.loads((full_source / f"decision-{direction_step}.json").read_text())
        if not decision["switch"]:
            raise ValueError("The full-state run does not satisfy the registered trigger")
        start_from = full_source / f"candidate-{direction_step}.zip"
        checkpoints = (direction_step+12_000, direction_step+24_000, direction_step+48_000,
                       *(s for s in STEPS if s > direction_step+48_000))
        design.update(training_reward="direct_task.DirectTeacherEnv(directional); after actual contact, separate bounded translation/yaw scores, signed progress and once-only new maxima",
                      parent_step=direction_step,parent_checkpoint=str(start_from),parent_sha256=digest(start_from),
                      trigger=decision["rule"],development_steps=list(checkpoints))
    if exploration_step is not None:
        directional = ORIGINAL.parent / f"ppo-state-full-directional-{direction_step}"
        decision = json.loads((directional/f"exploration-decision-{exploration_step}.json").read_text())
        if not decision["switch"]:
            raise ValueError("Directional PPO did not meet the preregistered exploration criterion")
        start_from = directional / f"candidate-{exploration_step}.zip"
        if digest(start_from) != decision["checkpoint_sha256"]:
            raise ValueError("Exploration gate checkpoint changed")
        checkpoints = (exploration_step+12_000, exploration_step+24_000, exploration_step+48_000,
                       *(s for s in STEPS if s > exploration_step+48_000))
        design.update(parent_step=exploration_step,parent_checkpoint=str(start_from),
                      parent_sha256=digest(start_from),trigger=decision["rule"],
                      exploration_intervention="Scale only the learned XY gSDE standard deviations by 0.5 once; all parameters, including exploration, keep training",
                      development_steps=list(checkpoints))
    if version=="directional":
        from state_natural_curriculum import consider, register
        register(ROOT)
    protocol = ROOT / "protocol.json"
    if protocol.exists() and json.loads(protocol.read_text()) != design:
        raise ValueError("Run protocol changed")
    write(protocol, design)
    latest = ROOT / "latest.zip"
    if not frozen.exists():
        env = DummyVecEnv([lambda: DirectTeacherEnv("state",version) for _ in range(2)])
        try:
            source = latest if latest.exists() else start_from
            model = PPO.load(source, env=env, device="cpu") if source else new_model(env)
            if all_measurements:
                enable_all_measurements(model)
            if exploration_step is not None and source == start_from:
                transfer = change_scale(model)
                save(model, latest)
                write(ROOT/"exploration-transfer.json",dict(parent_sha256=digest(start_from),
                      initial_sha256=digest(latest),**transfer))
            if source:
                model.set_random_seed(TRAIN_SEED + model.num_timesteps)
            for target in checkpoints:
                if stop_after is not None and target > stop_after:
                    return
                report_path = ROOT / f"development-{target}.json"
                if report_path.is_file():
                    existing=json.loads(report_path.read_text())
                    if version=="directional" and stop_after is None and existing["finished"]<9:
                        handoff=consider(ROOT,target,exploration_step or direction_step,existing)
                        if handoff is not None:
                            return handoff
                    if existing["finished"] < 9:
                        continue
                while model.num_timesteps < target:
                    more = min(target - model.num_timesteps, SAVE_INTERVAL)
                    if more % ROLL_OUT:
                        raise ValueError("Requested checkpoint splits a PPO rollout")
                    callback = TrainingSummary(env.num_envs)
                    started = time.monotonic()
                    model.learn(more, reset_num_timesteps=False, callback=callback)
                    save(model, latest)
                    progress = dict(step=model.num_timesteps, seconds=round(time.monotonic()-started, 2),
                                    **callback.counts)
                    write(ROOT / f"training-{model.num_timesteps}.json", progress)
                    print("training", progress, flush=True)
                if model.num_timesteps != target:
                    raise ValueError("Missing validation for an older checkpoint")
                candidate = ROOT / f"candidate-{target}.zip"
                if not candidate.exists():
                    save(model, candidate)
                if not report_path.exists():
                    write(report_path, evaluate_state(model, "full", DEV_BASE, 3))
                audit_steps = (direction_step+24_000,384_000,600_000) if version=="directional" else ()
                if exploration_step is not None:
                    audit_steps = (exploration_step+24_000,600_000,900_000)
                if target in audit_steps:
                    behavior = candidate.with_name(f"{candidate.stem}-behavior.json")
                    if not behavior.exists():
                        from state_rollout_audit import audit
                        audit(candidate)
                report = json.loads(report_path.read_text())
                print("development", target, {k:v for k,v in report.items() if k!="rows"}, flush=True)
                if report["finished"] >= 9:
                    write(frozen, dict(path=candidate.name, sha256=digest(candidate),
                                       step=target, development_rank=rank(report)))
                    break
                if version=="directional" and stop_after is None:
                    handoff=consider(ROOT,target,exploration_step or direction_step,report)
                    if handoff is not None:
                        return handoff
            if not frozen.exists():
                write(ROOT / "budget.json", dict(steps=model.num_timesteps, qualified=False,
                                                 qualification_opened=False))
                return
        finally:
            env.close()
    selected = json.loads(frozen.read_text())
    checkpoint = ROOT / selected["path"]
    if digest(checkpoint) != selected["sha256"]:
        raise ValueError("Frozen checkpoint changed")
    policy = PPO.load(checkpoint, device="cpu")
    result = evaluate_state(policy, "full", TEST_BASE, 10)
    write(ROOT / "qualification.json", dict(checkpoint_sha256=selected["sha256"], **result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reward", choices=("progress","sustained","directional"), default="progress")
    parser.add_argument("--all-measurements",action="store_true")
    parser.add_argument("--stop-after",type=int)
    parser.add_argument("--direction-step",type=int,choices=(192000,384000))
    parser.add_argument("--exploration-step",type=int,choices=(384000,600000))
    args = parser.parse_args()
    if args.reward == "sustained":
        ROOT = ORIGINAL.parent / "ppo-state-sustained"
    if args.all_measurements:
        if args.reward == "progress":
            parser.error("Full-input continuation expects its registered sustained-reward checkpoint")
        ROOT = ORIGINAL.parent / "ppo-state-full-sustained"
    if args.reward == "directional":
        if not args.all_measurements or args.direction_step is None:
            parser.error("Directional continuation requires the source full-observation checkpoint")
        ROOT = ORIGINAL.parent / f"ppo-state-full-directional-{args.direction_step}"
    if args.exploration_step is not None:
        if args.reward != "directional" or args.exploration_step - args.direction_step < 192_000:
            parser.error("Exploration adjustment requires the registered directional training interval")
        ROOT = ORIGINAL.parent / f"ppo-state-full-directional-{args.direction_step}-halfxy-{args.exploration_step}"
    torch.set_num_threads(1)
    train(args.reward, args.all_measurements, args.stop_after, args.direction_step, args.exploration_step)

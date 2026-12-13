"""Fine-tune the local camera PPO on native starts, then test the bare actor for 300 steps."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

if __name__ == "__main__":
    sys.modules["neil_camera_repair"] = sys.modules[__name__]

import gymnasium as gym
import torch
from torch import nn
from torch.distributions import Normal
from torch.nn import functional as F

from mani_skill.utils.registration import register_env
from mani_skill.utils.wrappers.flatten import FlattenRGBDObservationWrapper
from task import NEIL_15S_ENV_ID, PushTNeil15s, STEPS
from neil_camera_resources import host_sample, pressure_level
from branch_ppo import BASELINE, save_report
from evaluate import evaluate

sys.path.insert(0, str(BASELINE.resolve()))
from ppo_rgb import Agent, DictArray

BASE_DIR = Path("runs/maniskill-neil-camera-repair")
ROOT = BASE_DIR
TRAIN_ENV = "PushTNeilCameraRepairTrain-v1"
TRAIN_SEED = 447091
VALID_SEED = 30121
CONFIRM_SEED = 91887
TEST_SEED = 613793
ENVS = 512
ROLLOUT = 100
MINIBATCH = 1024
EPOCHS = 4
GAMMA = .99
LAMBDA = .95
MAX_CYCLES = 120
VALIDATE_EVERY = 4


@register_env(TRAIN_ENV, max_episode_steps=STEPS)
class TrainingTask(PushTNeil15s):
    def evaluate(self):
        overlap = self.pseudo_render_intersection()
        return {"success": overlap >= self.intersection_thresh, "overlap": overlap}


def screen():
    candidates = {
        "maniskill-branch-ppo": [(2, 126), (3, 76), (3, 66), (2, 111), (3, 136), (3, 21), (2, 71)],
        "maniskill-neil-camera-15s": [(5, 116), (5, 106), (6, 61), (5, 131), (6, 176)],
    }
    weights = [Path("runs") / group / "camera" / f"stage-{stage}" / "from-0000-try-000" / f"ckpt_{index}.pt"
               for group, pairs in candidates.items() for stage, index in pairs]
    kwargs = dict(env_id=NEIL_15S_ENV_ID, horizon=STEPS, score_steps=(100, STEPS))
    ranking = lambda row: (row["overall"]["finished_15s"], row["overall"]["reached_15s"])
    rows = evaluate("camera", weights, 24, 13177, **kwargs)
    ordered = sorted(rows, key=ranking, reverse=True)
    save_report(ROOT / "screen.json", ordered)
    confirmation = evaluate("camera", [Path(r["checkpoint"]) for r in ordered[:2]], 64, 15521, **kwargs)
    save_report(ROOT / "selection.json", dict(shortlist=confirmation, selected=max(confirmation, key=ranking)["checkpoint"]))


def make_env(name, count, horizon=STEPS):
    env = gym.make(name, num_envs=count, max_episode_steps=horizon, obs_mode="rgb",
                   control_mode="pd_joint_delta_pos", sim_backend="physx_cuda",
                   render_backend="sapien_cuda:0")
    return FlattenRGBDObservationWrapper(env, rgb=True, depth=False, state=True)


def reward_for_training(native, previous_overlap, info, final_step):
    overlap = info["overlap"]
    success = info["success"].float()
    # Near-miss guidance and the potential difference both use the native overlap metric.
    r = native + .35 * overlap.pow(4) + .5 * success + 2 * (GAMMA * overlap - previous_overlap)
    if final_step:
        r = r + 4.0 * success
    return r


def red_block_map(rgb):
    # A training target computed solely from colors in the actor's own camera.
    r, g, b = rgb.to(torch.int16).unbind(-1)
    red = ((r - g > 45) & (r - b > 45)).float().unsqueeze(1)
    return F.avg_pool2d(red, 8).flatten(1)


def checkpoint(path, payload):
    pending = path.with_suffix(".tmp")
    torch.save(payload, pending)
    pending.replace(path)


def seed(value):
    random.seed(value)
    torch.manual_seed(value)


@torch.no_grad()
def collect(env, actor, data, obs, overlap, last):
    for t in range(ROLLOUT):
        data["obs"][t] = obs
        action, logp, _, value = actor.get_action_and_value(obs)
        data["act"][t] = action
        data["logp"][t] = logp
        data["value"][t] = value.flatten()
        obs, native, _, trunc, info = env.step(action.clamp(-1, 1))
        terminal = last and t == ROLLOUT - 1
        data["reward"][t] = reward_for_training(native, overlap, info, terminal)
        overlap = info["overlap"]
    if bool(trunc.all()) != last or (not last and bool(trunc.any())):
        raise RuntimeError("Unexpected time limit during PPO collection")
    next_value = torch.zeros_like(overlap) if last else actor.get_value(obs).flatten()
    tail = 0
    for t in reversed(range(ROLLOUT)):
        delta = data["reward"][t] + GAMMA * next_value - data["value"][t]
        tail = delta + GAMMA * LAMBDA * tail
        data["adv"][t] = tail
        next_value = data["value"][t]
    return obs, overlap


def update(actor, mask_head, optimizer, data):
    flat_obs = data["obs"].reshape((-1,))
    actions = data["act"].flatten(0, 1)
    old_logp = data["logp"].flatten()
    adv = data["adv"].flatten()
    returns = adv + data["value"].flatten()
    steps = 0
    for _ in range(EPOCHS):
        order = torch.randperm(len(adv), device=adv.device)
        for ids in order.split(MINIBATCH):
            batch_obs = flat_obs[ids]
            features = actor.get_features(batch_obs)
            mean = actor.actor_mean(features)
            dist = Normal(mean, actor.actor_logstd.exp())
            ratio_log = dist.log_prob(actions[ids]).sum(-1) - old_logp[ids]
            ratio = ratio_log.exp()
            kl = (ratio - 1 - ratio_log).detach().mean().item()
            if kl > .045:
                return steps
            advantage = adv[ids]
            advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
            policy_loss = torch.maximum(-advantage * ratio, -advantage * ratio.clamp(.8, 1.2)).mean()
            value_loss = F.smooth_l1_loss(actor.critic(features).flatten(), returns[ids], beta=4.)
            # The first 256 values are the native CNN features. Discard this auxiliary head at eval.
            target = red_block_map(batch_obs["rgb"][:128])
            mask_logits = mask_head(features[:128, :256])
            mask_loss = F.binary_cross_entropy_with_logits(mask_logits, target,
                                                           pos_weight=target.new_tensor(35.0))
            loss = policy_loss + .35 * value_loss + .12 * mask_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(list(actor.parameters()) + list(mask_head.parameters()), .5)
            optimizer.step()
            steps += 1
    return steps


@torch.no_grad()
def validation(env, actor):
    # Same balanced sample each time. Physics, starts and rendering come from the unmodified task.
    counts = [0, 0, 0, 0]
    for quadrant in range(1, 5):
        env.unwrapped.goal_quadrants = (quadrant,)
        obs, _ = env.reset(seed=VALID_SEED + 1000 * quadrant)
        reached = torch.zeros(env.unwrapped.num_envs, dtype=torch.bool, device=env.unwrapped.device)
        for t in range(1, STEPS + 1):
            obs, _, _, truncated, info = env.step(actor.get_action(obs, deterministic=True).clamp(-1, 1))
            reached |= info["success"]
            if t in (100, STEPS):
                index = 0 if t == 100 else 2
                counts[index] += int(reached.sum())
                counts[index + 1] += int(info["success"].sum())
        assert truncated.all()
    return dict(zip(("reached_5s", "finished_5s", "reached_15s", "finished_15s"), counts),
                episodes=4 * env.unwrapped.num_envs)


def headroom():
    process = os.getpid()
    birth = int(Path("/proc/self/stat").read_text().rsplit(") ", 1)[1].split()[19])
    sample = host_sample([(process, birth, "PPO")])
    level, reasons = pressure_level(sample)
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    try:
        pids = subprocess.check_output(["nvidia-smi", "-i", gpu, "--query-compute-apps=pid",
                                       "--format=csv,noheader,nounits"], text=True, timeout=8)
        others = {int(s.strip()) for s in pids.splitlines() if s.strip().isdigit()} - {os.getpid()}
        if others:
            level, reasons = "hold", [*reasons, "shared GPU acquired another compute process"]
    except (OSError, subprocess.SubprocessError):
        level, reasons = "hold", [*reasons, "could not check GPU occupancy"]
    save_report(ROOT / "resources.json", dict(**sample, gpu=gpu, cpu_ids=sorted(os.sched_getaffinity(0)),
                                             mode=level, reasons=reasons, checked_at=time.time()))
    return level == "normal"


def train(short_first=False):
    device = torch.device("cuda:0")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    seed(TRAIN_SEED)
    source = Path(json.loads((BASE_DIR / "selection.json").read_text())["selected"])
    save_report(ROOT / "config.json", dict(
        parent=str(source), parent_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        actor="ManiSkill ppo_rgb.Agent", actor_inputs=["128x128 RGB", "24 proprioception, TCP and goal values"],
        train_seed=TRAIN_SEED, selection_seed=VALID_SEED, confirmation_seed=CONFIRM_SEED, test_seed=TEST_SEED,
        control_hz=20, evaluation_horizon=STEPS, reset_on_success=False, native_overlap_threshold=.90,
        training_horizon="100 for the first 30 cycles, then 300" if short_first else STEPS,
        envs=ENVS, rollout_steps=ROLLOUT, minibatch=MINIBATCH, epochs=EPOCHS,
        gamma=GAMMA, gae_lambda=LAMBDA, max_cycles=MAX_CYCLES, validate_every_cycles=VALIDATE_EVERY,
        actor_lr="3e-5 increased by 1e-5 per cycle to 8e-5", min_start_exploration_sd=float(torch.exp(torch.tensor(-1.9))),
        aux_target="16x16 color-mask occupancy generated from the policy RGB during training only",
        train_reward="native + .35*overlap^4 + .5*success + 2*(.99*overlap_next-overlap_previous) + 4*final_success",
        eval_policy="bare deterministic CNN actor at every one of the 300 native steps",
        target="strictly more than 320 finishes on 400 previously unused, quadrant-balanced test episodes"))
    resume = ROOT / "resume.pt"
    best_file = ROOT / "best.pt"
    progress = ROOT / "history.json"
    history = json.loads(progress.read_text()) if progress.exists() else []
    # Each cycle starts with an independently seeded native reset and ends at a true deadline.
    start = 0
    best = -1
    checkpoint_cycle = -1
    cycle_at_resume = 0
    if resume.exists():
        cycle_at_resume = torch.load(resume, weights_only=True, map_location="cpu")["cycle"]
    horizon = 100 if short_first and cycle_at_resume < 30 else STEPS
    env = make_env(TRAIN_ENV, ENVS, horizon)
    val = make_env(NEIL_15S_ENV_ID, 32)
    try:
        initial, _ = env.reset(seed=TRAIN_SEED)
        assert initial["state"].shape == (ENVS, 24) and initial["rgb"].shape == (ENVS, 128, 128, 3)
        assert env.unwrapped.control_freq == 20 and env.unwrapped.intersection_thresh == .90
        model = Agent(env, initial).to(device)
        mask_head = nn.Linear(256, 16 * 16).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=8e-5, eps=1e-5)
        if not resume.exists():
            model.load_state_dict(torch.load(source, weights_only=True, map_location=device))
            optimizer.load_state_dict(torch.load(str(source) + ".optim", weights_only=True, map_location=device))
            with torch.no_grad():
                model.actor_logstd.clamp_(min=-1.9)  # Training exploration SD starts at least .15.
        optimizer.add_param_group({"params":mask_head.parameters(), "lr":3e-4})
        if resume.exists():
            saved = torch.load(resume, weights_only=True, map_location=device)
            model.load_state_dict(saved["model"])
            mask_head.load_state_dict(saved["mask"])
            optimizer.load_state_dict(saved["optimizer"])
            start, best, checkpoint_cycle = saved["cycle"], saved["best"], saved["best_cycle"]
        shape = (ROLLOUT, ENVS)
        buf = {key: torch.empty(shape, device=device) for key in ("logp", "value", "reward", "adv")}
        buf["obs"] = DictArray(shape, env.unwrapped.single_observation_space, device=device)
        buf["act"] = torch.empty((*shape, 7), device=device)
        for cycle in range(start, MAX_CYCLES + 1):
            if cycle % VALIDATE_EVERY == 0:
                measures = validation(val, model)
                entry = dict(cycle=cycle, transitions=cycle * STEPS * ENVS, **measures)
                history = [item for item in history if item["cycle"] < cycle] + [entry]
                save_report(progress, history)
                print("Validation", entry, flush=True)
                if measures["finished_15s"] > best:
                    best, checkpoint_cycle = measures["finished_15s"], cycle
                    checkpoint(best_file, model.state_dict())
                    save_report(ROOT / "best.json", entry)
                if measures["finished_15s"] / measures["episodes"] > .8:
                    break
            if cycle == MAX_CYCLES:
                break
            if not headroom():
                return 75
            if horizon == 100 and cycle >= 30:
                env.close()
                horizon = STEPS
                env = make_env(TRAIN_ENV, ENVS, horizon)
                print(f"Extending training episodes to {horizon} steps at cycle {cycle}", flush=True)
            seed(TRAIN_SEED + 31 * cycle)
            obs, info = env.reset(seed=TRAIN_SEED + 31 * cycle)
            overlap = info["overlap"]
            optimizer.param_groups[0]["lr"] = min(8e-5, 3e-5 + 1e-5 * cycle)
            started = time.monotonic()
            steps = 0
            for block in range(STEPS // ROLLOUT):
                if block and horizon == ROLLOUT:
                    obs, info = env.reset(seed=TRAIN_SEED + 31 * cycle + block)
                    overlap = info["overlap"]
                terminal = horizon == ROLLOUT or block == STEPS // ROLLOUT - 1
                obs, overlap = collect(env, model, buf, obs, overlap, terminal)
                steps += update(model, mask_head, optimizer, buf)
            if not steps:
                raise RuntimeError("PPO completed a cycle without an optimizer step")
            checkpoint(resume, dict(cycle=cycle + 1, model=model.state_dict(), optimizer=optimizer.state_dict(),
                                    mask=mask_head.state_dict(), best=best, best_cycle=checkpoint_cycle))
            print(f"Cycle {cycle + 1}  transitions {(cycle + 1) * STEPS * ENVS}  "
                  f"optimizer steps {steps}  seconds {time.monotonic()-started:.1f}", flush=True)
    finally:
        val.close()
        env.close()
    candidate = torch.load(best_file, weights_only=True, map_location="cpu")
    # Freeze the selected actor before scoring either independent split.
    checkpoint(ROOT / "selected.pt", candidate)
    return 0


@torch.no_grad()
def compare_test_starts(base_seed=TEST_SEED):
    states = []
    for observation_mode in ("state", "rgb"):
        env = gym.make(NEIL_15S_ENV_ID, num_envs=100, max_episode_steps=STEPS,
                       obs_mode=observation_mode, control_mode="pd_joint_delta_pos", sim_backend="physx_cuda")
        try:
            base = env.unwrapped
            starts = []
            for quadrant in range(1, 5):
                base.goal_quadrants = (quadrant,)
                env.reset(seed=base_seed + 1000 * quadrant)
                starts.append(torch.cat((base.agent.robot.get_qpos(), base.agent.robot.get_qvel(),
                                         base.tee.pose.raw_pose, base.goal_tee.pose.raw_pose), 1).cpu())
            states.append(torch.cat(starts))
        finally:
            env.close()
    difference = (states[0] - states[1]).abs().max().item()
    if difference > 1e-4:
        raise RuntimeError(f"The two observation modes produced different test starts: {difference}")
    return difference


def final_score():
    args = dict(env_id=NEIL_15S_ENV_ID, horizon=STEPS, score_steps=(100, STEPS))
    profiles = [BASE_DIR]
    if (BASE_DIR / "short-first" / "enabled").exists():
        profiles.append(BASE_DIR / "short-first")
    profiles = [folder / "precision" if (folder / "precision" / "enabled").exists() else folder
                for folder in profiles]
    if not all((folder / "selected.pt").is_file() for folder in profiles):
        print("Waiting for the remaining training profile before unlocking the fresh test split.", flush=True)
        return
    if (BASE_DIR / "evaluation.json").exists():
        return
    import fcntl
    with (BASE_DIR / "final-score.lock").open("a") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        if (BASE_DIR / "evaluation.json").exists():
            return
        parent = Path(json.loads((BASE_DIR / "selection.json").read_text())["selected"])
        contenders = {parent: "unchanged five-second parent"}
        diagnostic = BASE_DIR / "action-diagnostic"
        for folder in profiles:
            short = "short-first" in folder.parts
            label = "five-second training" if short else "15-second training"
            if json.loads((folder / "best.json").read_text())["cycle"] > 0:
                contenders[folder / "selected.pt"] = label
            elif (diagnostic / "scores.json").is_file():
                prefix = "five-cycle-" if short else "fifteen-cycle-"
                rows = [r for r in json.loads((diagnostic / "scores.json").read_text()) if r["variant"].startswith(prefix)]
                if rows:
                    winner = max(rows, key=lambda r: (r["finished_15s"], r["reached_15s"]))
                    contenders[diagnostic / (winner["variant"] + ".pt")] = label + " with validated correction scale"
        gains = BASE_DIR / "gain-diagnostic" / "scores.json"
        if gains.is_file():
            rows = json.loads(gains.read_text())
            winner = max(rows, key=lambda r: (r["finished_15s"], r["reached_15s"]))
            baseline = json.loads((diagnostic / "scores.json").read_text())[0]["finished_15s"]
            if winner["finished_15s"] > baseline:
                contenders[Path(winner["checkpoint"])] = "calibrated PPO output gain"
        from neil_camera_precision import PrecisionActor
        torch.backends.cuda.matmul.allow_tf32 = False
        def score_camera(path, seed):
            weights = torch.load(path, map_location="cpu", weights_only=True)
            factory = PrecisionActor if "parent.actor_logstd" in weights else None
            result, = evaluate("camera", [path], 100, seed, camera_factory=factory, **args)
            return dict(**result, variant=contenders[path])
        confirmation = [score_camera(path, CONFIRM_SEED) for path in contenders]
        val = max(confirmation, key=lambda row: (row["overall"]["finished_15s"], row["overall"]["reached_15s"]))
        ckpt = Path(val["checkpoint"])
        save_report(BASE_DIR / "frozen-selection.json", {"checkpoint": str(ckpt), "validation": confirmation,
                    "sha256":hashlib.sha256(ckpt.read_bytes()).hexdigest()})
        start_difference = compare_test_starts()
        all_test = [score_camera(path, TEST_SEED) for path in contenders]
        result = next(row for row in all_test if row["checkpoint"] == str(ckpt))
        parent_test = next(row for row in all_test if row["checkpoint"] == str(parent))
        jimmy = Path("runs/maniskill-branch-ppo/jimmy-reference/reference.pt")
        state, = evaluate("state", [jimmy], 100, TEST_SEED, **args)
        save_report(BASE_DIR / "evaluation.json",
                    dict(selected=str(ckpt), parent=str(parent), selection_seed=VALID_SEED,
                         confirm_seed=CONFIRM_SEED, test_seed=TEST_SEED, confirmation=confirmation,
                         test_parent=parent_test, test=result, test_profiles=all_test, test_jimmy=state,
                         max_initial_state_difference=start_difference,
                         passed=result["overall"]["finished_15s"] > 320))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase", choices=("screen", "train", "score"))
    ap.add_argument("--short-first", action="store_true")
    args = ap.parse_args()
    if args.short_first:
        ROOT = BASE_DIR / "short-first"
    if args.phase == "train":
        if (ROOT / "precision" / "enabled").exists():
            from neil_camera_precision import train as train_precision
            sys.exit(train_precision(args.short_first))
        sys.exit(train(args.short_first))
    if args.phase == "score":
        final_score()
    else:
        screen()

"""Continue each reward-only motor PPO with adaptive training starts."""
import argparse
import fcntl
import json
import os
import shutil
import time

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from benchmark import write
from deadline_critic import DeadlinePolicy, enable_deadline_critic
from motor_arrivals import MotorArrivals
from motor_starts import LEVELS, NATIVE, MotorStarts
from ppo import save
from train_motor_ppo import MotorTrainingStats, ROOT, evaluate, make_env, sha


BATCH = 2_400
LESSON_INTERVAL = 9_600
NATIVE_INTERVAL = 48_000
CAMERA_TRANSFER_CHECK = 31_200
UNIFORM_BEFORE_TEST = 24_000
STALL_STEPS = 96_000
REFERENCE_AT = {"state": 192_000, "camera": 4_800}
TWO_BEARINGS_AT = {"state": 312_000, "camera": 19_200}
CHECK_CRITIC_FROM = {"state": 432_000, "camera": 144_000}
BUDGET = 2_400_000
MAX_WARMUP = BUDGET // 4
MAX_STALLED_LESSON = 24 * LESSON_INTERVAL
SEEDS = {"state": 728_000_000, "camera": 738_000_000}


def read(path):
    return json.loads(path.read_text())


def request_handoff(mode):
    """The original worker finishes its active batch, saves, then releases its lock."""
    parent = ROOT/f"{mode}-contact"
    if not (parent/"latest.zip").is_file():
        raise FileNotFoundError(f"Missing independently trained {mode} PPO checkpoint in {parent}")
    if (parent/"selection.json").exists():
        raise ValueError("The source already has a selected checkpoint for qualification")
    stop = parent/"done.json"
    if not stop.exists():
        progress = read(parent/"progress.json")
        write(stop, dict(continuation="curriculum", last_saved_at_request=progress["steps"],
                         qualification_opened=False))


def start(path, mode):
    source = ROOT/f"{mode}-contact"
    parent = path/"parent.zip"
    if not parent.exists():
        tmp = path/"parent-pending.zip"
        shutil.copyfile(source/"latest.zip", tmp)
        tmp.replace(parent)
    latest = path/"latest.zip"
    model = PPO.load(latest if latest.exists() else parent, device="cpu")
    protocol = path/"protocol.json"
    if protocol.exists():
        plan = read(protocol)
        if plan["parent_sha256"] != sha(parent) or plan["modality"] != mode:
            raise ValueError("Curriculum parent differs from its registered checkpoint")
    else:
        plan = dict(modality=mode, parent_source=str(source), parent_steps=model.num_timesteps,
                    parent_sha256=sha(parent), levels=LEVELS, rollout_size=BATCH,
                    starting_distribution="65% current, 10% previous, 10% next, 15% native; final level 100% native",
                    demonstration_count=0, budget_additional_decisions=BUDGET,
                    optimizer_epochs=model.n_epochs, train_seed_base=SEEDS[mode],
                    lesson_interval=LESSON_INTERVAL, promote_after="6 of 8 deterministic lesson finishes",
                    native_development_interval=NATIVE_INTERVAL, native_training_before_selection=UNIFORM_BEFORE_TEST,
                    development="9 of 12 on the original four-quadrant task", qualification="32 of 40 at tick 150")
        write(protocol, plan)
    stop = source/"done.json"
    if stop.exists():
        marker = read(stop)
        if marker.get("continuation") == "curriculum" and "parent_sha256" not in marker:
            write(stop, dict(marker, steps=plan["parent_steps"], parent_sha256=plan["parent_sha256"],
                             frozen_copy=str(parent)))
    return model, plan["parent_steps"]


class LessonStats(MotorTrainingStats):
    def __init__(self, count, live, start):
        super().__init__(count, live, start, BATCH)
        self.by_level = {}
        self.by_bearing = {}
        self.reference_total = 0.

    def _on_step(self):
        for done, info in zip(self.locals["dones"], self.locals["infos"]):
            self.reference_total += info.get("added_reference_reward",0.)
            if done:
                name = info.get("arrival_start") or LEVELS[info["reset_level"]][0]
                bucket = self.by_level.setdefault(name, dict(episodes=0, finished=0))
                bucket["episodes"] += 1
                bucket["finished"] += int(info["success"])
                bearing = info.get("reference_bearing")
                if bearing is not None:
                    group = self.by_bearing.setdefault(bearing, dict(episodes=0, finished=0))
                    group["episodes"] += 1
                    group["finished"] += int(info["success"])
        return super()._on_step()


def upgrade_stalled_critic(path, model, mode, elapsed):
    if (isinstance(model.policy, DeadlinePolicy) or elapsed < CHECK_CRITIC_FROM[mode]
            or elapsed % NATIVE_INTERVAL):
        return False
    step = model.num_timesteps
    reports = [read(path/f"development-{n}.json") for n in (step-NATIVE_INTERVAL, step)]
    if any(r["episodes"] != 12 or r["finished"] > 1 for r in reports):
        return False
    previous = path/f"before-deadline-critic-{step}.zip"
    if not previous.exists():
        save(model, previous, exclude=["motor_arrivals"])
    enable_deadline_critic(model)
    write(path/"deadline-critic-handoff.json", dict(steps=step, previous=previous.name, sha256=sha(previous),
          native_development=[dict(steps=r["steps"], finished=r["finished"]) for r in reports],
          input="fraction of the 150 ticks remaining, provided only to the value function",
          initialization="zero new value residual; original motor action distribution, value estimates and Adam moments"))
    return True


def camera_needs_holding_practice(path, arrivals, elapsed, step):
    """Use a camera policy's own visits when it reaches the goal and never holds it."""
    if elapsed < 24_000:
        return False
    handoff = path/"camera-holding-practice.json"
    if handoff.exists():
        return True
    stored = {q:len(states) for (q,band),states in arrivals.buckets.items() if band == "on-goal"}
    if len(stored) < 2 or sum(stored.values()) < 4:
        return False
    recent = [read(f) for f in sorted((path/"updates").glob("*.json"))[-6:]]
    hits = sum(r["reached"] for r in recent)
    if len(recent) < 6 or hits < 4 or any(r["finished"] for r in recent):
        return False
    write(handoff, dict(steps=step, recent_episodes=sum(r["episodes"] for r in recent),
                        recent_reaches=hits, recent_finishes=0, own_on_goal_starts_per_quadrant=stored,
                        applies_to="first curriculum level only; at most 20% of non-native training resets"))
    return True


def full_training_after_stall(path, step, since, current):
    if step-since < MAX_STALLED_LESSON or current["episodes"] != 12 or current["finished"]:
        return False
    bearings = path/"two-bearings-handoff.json"
    if not bearings.exists() or step-read(bearings)["steps"] < 2*NATIVE_INTERVAL:
        return False
    critic = path/"deadline-critic-handoff.json"
    if critic.exists() and step-read(critic)["steps"] < NATIVE_INTERVAL:
        return False
    for interval in (1, 2):
        previous = path/f"development-{step-interval*NATIVE_INTERVAL}.json"
        if not previous.exists():
            return False
        report = read(previous)
        if report["episodes"] != 12 or report["finished"]:
            return False
    return True


def run(path, mode, max_updates, eval_allowance, slot_phase):
    model, parent_step = start(path, mode)
    native_plan = path/"native-training-schedule.json"
    if not native_plan.exists() or "stalled_lesson_decisions" not in read(native_plan):
        write(native_plan, dict(maximum_curriculum_decisions=MAX_WARMUP,
              latest_native_handoff=parent_step+MAX_WARMUP,
              remaining_budget_on_original_resets=BUDGET-MAX_WARMUP,
              stalled_lesson_decisions=MAX_STALLED_LESSON,
              early_native_phase="three consecutive 0/12 native checks after sustained training on one lesson",
              selection="9/12 original-task finishes after at least 24000 consecutive native decisions"))
    if not hasattr(model, "motor_arrivals"):
        model.motor_arrivals = MotorArrivals(SEEDS[mode]+1)
    schedule = path/"arrival-reset-schedule.json"
    if not schedule.exists():
        write(schedule, dict(collection_began_at=model.num_timesteps, after_decisions_at_same_level=STALL_STEPS,
                             training_only=True, non_native_replacement_probability=.20,
                             source="first own-policy decision in each overlap band per ordinary training episode",
                             bands=["0.75 to below 0.90","at least 0.90"], capacity_per_quadrant_per_band=12,
                             final_level_and_all_scored_cohorts="original scheduled reset, zero reservoir draws"))
    count = 4 if mode == "state" else 1
    route_file = path/"promotions.json"
    route = read(route_file) if route_file.exists() else []
    raw_tasks = []
    env = None
    updates = 0
    try:
        while not (path/"done.json").exists():
            step = model.num_timesteps
            elapsed = step-parent_step
            level = route[-1]["to"] if route else 0
            since = route[-1]["steps"] if route else parent_step
            candidate = path/f"candidate-{step}.zip"

            def score(stage, *, lesson=None):
                fname = ("qualification.json" if stage == "qualification" else
                         f"development-{step}.json" if stage == "development" else f"lesson-{lesson}-{step}.json")
                dest = path/fname
                episodes = {"qualification": 40, "development": 12, "lesson": 8}[stage]
                renderer = "software" if stage=="qualification" else "any"
                if not candidate.exists():
                    save(model, candidate, exclude=["motor_arrivals"])
                if dest.exists():
                    report = read(dest)
                    if report["checkpoint_sha256"] != sha(candidate):
                        raise ValueError(f"Checkpoint mismatch for {dest}")
                    if report["episodes"] == episodes and (stage != "qualification" or (path/"done.json").exists()):
                        return report
                    renderer = report.get("renderer",renderer)
                write(path/"progress.json", dict(steps=step, phase=stage, renderer=renderer,
                                                 level=level, additional_decisions=elapsed))
                allowance = eval_allowance
                if mode == "camera":
                    backend = "software" if os.environ.get("ICL_RENDERER_BUS")=="software" else "hardware"
                    if slot_phase != stage or renderer not in ("any",backend):
                        return None
                    if backend=="hardware":
                        allowance = episodes
                complete = evaluate(path, mode, model, candidate, stage, allowance,
                                    lesson=lesson, manage_selection=False)
                return read(dest) if complete else None

            selected = path/"selection.json"
            if selected.exists():
                if score("qualification") is not None:
                    write(path/"progress.json", dict(steps=step, phase="complete", level=level,
                                                     additional_decisions=elapsed))
                return
            if level < NATIVE and elapsed >= MAX_WARMUP:
                previous = path/f"before-full-randomization-{step}.zip"
                if not previous.exists():
                    save(model, previous, exclude=["motor_arrivals"])
                route.append(dict(steps=step, from_level=level, to=NATIVE, previous=previous.name,
                                  checkpoint_sha256=sha(previous),
                                  reason="end of bounded warm-up; train on original random resets"))
                write(route_file, route)
                continue
            if mode == "camera" and elapsed == CAMERA_TRANSFER_CHECK:
                # A stock-camera transfer check after the first bidirectional batches.
                # The scheduled development checks below handle all selection decisions.
                if score("development") is None:
                    return
            native_only = level == NATIVE and step-since >= UNIFORM_BEFORE_TEST
            if elapsed % NATIVE_INTERVAL == 0 or (native_only and step-since == UNIFORM_BEFORE_TEST):
                report = score("development")
                if report is None:
                    return
                if report["finished"] >= 9:
                    if native_only:
                        write(selected, dict(steps=step, checkpoint=candidate.name, sha256=sha(candidate),
                                             development_finishes=report["finished"]))
                        continue
                    if level < NATIVE:
                        route.append(dict(steps=step, to=NATIVE, reason="9/12 native development finishes"))
                        write(route_file, route)
                        continue
                if level < NATIVE and full_training_after_stall(path, step, since, report):
                    route.append(dict(steps=step, from_level=level, to=NATIVE, previous=candidate.name,
                                      checkpoint_sha256=sha(candidate),
                                      reason="three 0/12 native checks during a prolonged lesson; train on full resets"))
                    write(route_file, route)
                    continue
            if level < NATIVE and elapsed % LESSON_INTERVAL == 0 and (not route or step > since):
                report = score("lesson", lesson=level)
                if report is None:
                    return
                if report["finished"] >= 6:
                    route.append(dict(steps=step, to=level+1, from_level=level, finished=report["finished"],
                                      episodes=report["episodes"], checkpoint_sha256=sha(candidate)))
                    write(route_file, route)
                    continue
            if elapsed >= BUDGET:
                write(path/"done.json", dict(steps=step, qualified=False, budget_exhausted=True))
                write(path/"progress.json", dict(steps=step, phase="complete", level=level, additional_decisions=elapsed))
                return
            write(path/"progress.json", dict(steps=step, phase="training", renderer="any",
                                             level=level, additional_decisions=elapsed))
            if updates >= max_updates or (mode == "camera" and slot_phase != "training"):
                return
            if upgrade_stalled_critic(path, model, mode, elapsed) and env is not None:
                env.close()
                env = None
            if env is None:
                mixed = mode=="camera" and os.environ.get("LIBGL_ALWAYS_SOFTWARE")=="1"
                if mixed and not (path/"software-render-settings.json").exists():
                    write(path/"software-render-settings.json",dict(from_decisions=step, stock_fraction=.25,
                          other_episodes="3 mm robot display mesh clustering, shadows and reflections disabled",
                          physics="native unmodified mesh model", evaluation="original stock camera graphics"))
                raw_tasks = [MotorStarts(mode, level, mix=True, fast_ticks=True) for _ in range(count)]
                timed = isinstance(model.policy, DeadlinePolicy)
                env = DummyVecEnv([lambda task=task: make_env(mode, True, True, mixed, reset_task=task,
                                                             light_mesh=mixed, critic_clock=timed)
                                   for task in raw_tasks])
                model.set_env(env)
                if model.n_steps * count != BATCH:
                    raise ValueError("Parent and curriculum rollout sizes differ")
                env.env_method("use_settled_reward", True, True)
            two_bearings = elapsed >= TWO_BEARINGS_AT[mode]
            bearing_plan = path/"two-bearings-handoff.json"
            if two_bearings and not bearing_plan.exists():
                previous = path/f"before-two-bearings-{step}.zip"
                if not previous.exists():
                    save(model, previous, exclude=["motor_arrivals"])
                write(bearing_plan, dict(steps=step, previous=previous.name, sha256=sha(previous),
                      training="equal probability of the two axial reference directions on ordinary curriculum starts",
                      diagnostics="original one-direction lesson checks and native benchmark cohorts"))
            practice_arrivals = level < NATIVE and step-since >= STALL_STEPS
            if mode == "camera" and level == 0 and not practice_arrivals:
                practice_arrivals = camera_needs_holding_practice(path, model.motor_arrivals, elapsed, step)
            for task in raw_tasks:
                task.set_level(level, mix=True)
                task.arrivals = model.motor_arrivals
                task.practice_arrivals = practice_arrivals
                task.vary_push_bearing = two_bearings
            reference = elapsed >= REFERENCE_AT[mode]
            env.env_method("use_reference_reward",reference)
            reference_plan = path/"maniskill-reward-handoff.json"
            if reference and not reference_plan.exists():
                previous = path/f"before-reference-reward-{step}.zip"
                if not previous.exists():
                    save(model,previous,exclude=["motor_arrivals"])
                write(reference_plan,dict(steps=step,previous=previous.name,sha256=sha(previous),
                      component="normalized ManiSkill translation, yaw and tip reach at each 10 Hz decision",
                      centering="subtract the same scalar at reset on each of the 150 decisions",
                      retained="15-second success reward, earlier shaping, actor, critic and Adam moments"))
            model.set_random_seed(SEEDS[mode]+step)
            model.set_env(model.get_env(), force_reset=True)
            live = path/"rollout-progress.json"
            stats = LessonStats(count, live, step)
            start_time = time.monotonic()
            previous_updates = model._n_updates
            previous_adam_steps = int(model.policy.optimizer.state[model.policy.log_std]["step"])
            model.learn(BATCH, reset_num_timesteps=False, callback=stats, log_interval=None)
            if stats.counts["episodes"] != BATCH//150:
                raise RuntimeError("Unexpected episode count in curriculum batch")
            step = model.num_timesteps
            metrics = dict(steps=step, seconds=time.monotonic()-start_time, level=level, by_level=stats.by_level,
                           two_bearings=two_bearings, by_bearing=stats.by_bearing,
                           deadline_critic=isinstance(model.policy, DeadlinePolicy),
                           practicing_arrivals=raw_tasks[0].practice_arrivals,
                           stored_arrivals=sum(map(len, model.motor_arrivals.buckets.values())),
                           reference_reward=reference, mean_added_reference_reward=stats.reference_total/BATCH,
                           epochs_entered=model._n_updates-previous_updates,
                           optimizer_minibatches=int(model.policy.optimizer.state[model.policy.log_std]["step"])-previous_adam_steps,
                           optimizer={k:float(v) for k,v in model.logger.name_to_value.items()
                                      if k.startswith("train/") and np.isscalar(v)}, **stats.counts, **stats.measurements())
            save(model, path/"latest.zip")
            write(path/"updates"/f"{step:09d}.json", metrics)
            print(f"{mode} {step:,} decisions, {LEVELS[level][0]}, rollout finishes {stats.by_level}", flush=True)
            updates += 1
    finally:
        if env is not None:
            env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("modality", choices=tuple(SEEDS))
    parser.add_argument("--handoff", action="store_true")
    parser.add_argument("--updates", type=int, default=BUDGET//BATCH)
    parser.add_argument("--eval-episodes", type=int, default=40,
                        help="Maximum episodes per CPU evaluation block. An idle GPU scores its entire development cohort.")
    parser.add_argument("--slot-phase", choices=("training","development","lesson","qualification"), default="training")
    args = parser.parse_args()
    if min(args.updates, args.eval_episodes) < 1:
        parser.error("Positive block sizes are required")
    torch.set_num_threads(1)
    if args.handoff:
        request_handoff(args.modality)
    else:
        directory = ROOT/f"{args.modality}-curriculum"
        directory.mkdir(parents=True, exist_ok=True)
        with (directory/"writer.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run(directory, args.modality, args.updates, args.eval_episodes, args.slot_phase)

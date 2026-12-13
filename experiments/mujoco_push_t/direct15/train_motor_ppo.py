"""Train and qualify independent state and RGB PPO teachers on native 15 s Push-T."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time

import gymnasium as gym
import mujoco
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from benchmark import write
from camera_ppo import verify_observation
from direct_task import placement_errors
from motor_ppo import (GAMMA, CameraFeatures, ContactPolicy, LiftConditionedPolicy, MotorPolicy, MotorPPOEnv,
                       RelativePolicy, StateFeatures, condition_xy_on_lift, restart_lift, transfer_actor)
from ppo import save
from ppo_goal_region import GoalRegionBuffer, enable_goal_region_updates
from train_direct_state import DEV_BASE, TEST_BASE, TrainingSummary


ROOT = Path("runs/mujoco-pusht/direct15/ppo-repair")
CHECKS = (2400, 9600, 24000, 48000, 96000, 192000, 384000, 600000, 900000, 1200000, 1800000, 2400000)
UPDATE = 600
RELATIVE_PARENT = 9600
RELATIVE_UPDATE = 2400
CONTACT_PARENT = 24000
SETTLE_AT = 96_000
CONDITION_AT = 288_000
GOAL_REGION_AT = 432_000
GOAL_REGION_LAMBDA = .985
MOTION_CREDIT_AT = 504_000
SETTLEMENT = dict(start_at_decisions=SETTLE_AT, gamma=GAMMA, native_resets="unchanged",
                  objective="signed achieved landmark/overlap quality and center distance, on-goal and deadline finish",
                  shaping="temporary surface approach, useful first contact and combined placement records are "
                          "a discounted potential difference; the potential is zero at reset and at the deadline")
TRAIN = {"state": 704_000_000, "camera": 714_000_000}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class MotorTrainingStats(TrainingSummary):
    levels = np.array([.50,.75,.90])

    def __init__(self, count, live=None, start=0, total=0):
        super().__init__(count)
        self.live, self.start, self.total = live,start,total
        self.previous_overlap = np.zeros(count)
        self.overlap_ticks = np.zeros(3,dtype=int)
        self.goal_actions = self.goal_lower = 0
        self.visible = []
        self.pixel_error = []
        self.lighting_episodes = [0,0]

    def _on_step(self):
        for j,info in enumerate(self.locals["infos"]):
            overlap = info["overlap"]
            buffer = self.locals["rollout_buffer"]
            if isinstance(buffer,GoalRegionBuffer):
                buffer.reached_overlap[buffer.pos,j] = max(self.previous_overlap[j],overlap)
            self.overlap_ticks += overlap >= self.levels
            if self.previous_overlap[j]>=.90:
                self.goal_actions += 1
                self.goal_lower += int(self.locals["actions"][j,2]<0.)
            self.previous_overlap[j] = 0. if self.locals["dones"][j] else overlap
            if "visible_t_pixels" in info:
                self.visible.append(info["visible_t_pixels"])
            if "rgb_centroid_error_cm" in info:
                self.pixel_error.append(info["rgb_centroid_error_cm"])
            if self.locals["dones"][j] and "lighter_training_lighting" in info:
                self.lighting_episodes[int(info["lighter_training_lighting"])] += 1
        result = super()._on_step()
        if self.live is not None and any(self.locals["dones"]):
            write(self.live,dict(checkpoint_steps=self.start,sampled=self.num_timesteps-self.start,
                                 update_size=self.total,episodes=self.counts["episodes"]))
        return result

    def measurements(self):
        result = dict(ticks_at_overlap_50_75_90=self.overlap_ticks.tolist(), actions_from_goal=self.goal_actions,
                      lower_actions_from_goal=self.goal_lower)
        if self.visible:
            result.update(sampled_camera_frames=len(self.visible),frames_with_red_silhouette=len(self.pixel_error))
        if self.pixel_error:
            result.update(median_rgb_centroid_error_cm=float(np.median(self.pixel_error)),
                          p90_rgb_centroid_error_cm=float(np.percentile(self.pixel_error,90)))
        if sum(self.lighting_episodes):
            result.update(stock_lighting_episodes=self.lighting_episodes[0],lighter_lighting_episodes=self.lighting_episodes[1])
        return result


class SoftwareTrainingLighting(gym.Wrapper):
    """Alternate stock software frames with lower-cost training graphics."""
    flags = [int(mujoco.mjtRndFlag.mjRND_SHADOW),int(mujoco.mjtRndFlag.mjRND_REFLECTION)]

    def __init__(self, env, light_mesh=False):
        super().__init__(env)
        self.ordinal = 0
        self.lighter = False
        self.saved_flags = None
        self.stock_camera = self.unwrapped.camera
        self.unwrapped.camera = self.frame
        self.meshes = None
        if light_mesh:
            from training_render_meshes import TrainingRenderMeshes
            self.meshes = TrainingRenderMeshes(self.unwrapped)

    def lighting(self,scene):
        self.saved_flags = scene.flags[self.flags].copy()
        scene.flags[self.flags] = 0

    def frame(self):
        if self.meshes is not None:
            self.meshes.select(self.lighter)
        if not self.lighter:
            return self.stock_camera()
        world = self.unwrapped
        try:
            return world.render(camera="overhead",scene_option=world._camera_option,scene_callback=self.lighting)
        finally:
            if self.saved_flags is not None:
                world._renderer.scene.flags[self.flags] = self.saved_flags
                self.saved_flags = None

    def reset(self, **kwargs):
        self.lighter = self.ordinal%4 != 0
        self.ordinal += 1
        return self.env.reset(**kwargs)

    def step(self, action):
        obs,reward,t,u,info = self.env.step(action)
        info["lighter_training_lighting"] = self.lighter
        return obs,reward,t,u,info


def make_env(modality, training, contact=False, mixed_software=False, reset_task=None, *, light_mesh=False,
             critic_clock=False):
    env = MotorPPOEnv(modality, training, contact_credit=contact, reset_task=reset_task)
    if modality == "camera":
        verify_observation(env.env)
        if mixed_software:
            if not training or os.getenv("LIBGL_ALWAYS_SOFTWARE")!="1":
                raise ValueError("Mixed lighting applies only to software-rendered training")
            env = SoftwareTrainingLighting(env, light_mesh=light_mesh)
        if training and os.getenv("ICL_PPO_SOFTWARE_FRAME_LOCK")=="1":
            camera = env.unwrapped.camera
            def shared_camera():
                with open("/tmp/icl-mujoco-primary-render.lock","a") as slot:
                    fcntl.flock(slot,fcntl.LOCK_EX)
                    return camera()
            env.unwrapped.camera = shared_camera
    if critic_clock:
        from deadline_critic import CriticClock
        env = CriticClock(env)
    return env


def make_model(modality, env, relative=False, contact=False, conditioned=False):
    update = RELATIVE_UPDATE if relative else UPDATE
    policy = ContactPolicy if contact else (RelativePolicy if relative else MotorPolicy)
    if conditioned:
        policy = LiftConditionedPolicy
    return PPO(policy, env, device="cpu", seed=TRAIN[modality],
               n_steps=update//env.num_envs, batch_size=200 if relative else 100, n_epochs=4 if relative else 8,
               learning_rate=3e-4, gamma=GAMMA, gae_lambda=.96,
               clip_range=.18, target_kl=.025, ent_coef=.008,
               policy_kwargs=dict(features_extractor_class=StateFeatures if modality == "state" else CameraFeatures,
                                  net_arch=dict(pi=[128,128], vf=[128,128]), log_std_init=-.50))


def design(modality):
    return dict(modality=modality, initialization="independent random weights", training_seed=TRAIN[modality],
                training_resets="native unfiltered Q1-Q4 throughout", horizon_ticks=150, control_hz=10,
                action="continuous 2 cm XY per axis and signed binary lift every tick",
                policy="bounded tanh-normal XY and independent Bernoulli lift conditional on observations and last action",
                reward="signed native T placement and surface-approach changes, achieved placement and terminal success",
                observation=("full simulator state and teacher goal" if modality=="state" else
                             "96x96 stock overhead RGB, robot proprioception, teacher goal; CNN and visible red moments"),
                demonstration_count=0, development_steps=list(CHECKS), update_steps=UPDATE,
                development_base=DEV_BASE, test_base=TEST_BASE, development_gate=9, strong_test_finishes=32)


def run_folder(modality, relative, contact=False):
    if contact:
        return ROOT/f"{modality}-contact"
    return ROOT/(f"{modality}-relative" if relative else modality)


def evaluate(path, modality, model, checkpoint, stage, allowance, *, lesson=None, manage_selection=True, replication=None):
    is_test = stage=="qualification"
    base, per_q = (TEST_BASE,10) if is_test else (DEV_BASE,3)
    dest = path/("qualification.json" if is_test else f"development-{model.num_timesteps}.json")
    if stage == 'replication' or replication is not None:
        if stage != 'replication' or replication is None or manage_selection or lesson is not None:
            raise ValueError('A replication needs its own cohort and cannot select a checkpoint')
        base, per_q = replication
        if per_q < 1 or base in (DEV_BASE, TEST_BASE):
            raise ValueError('Invalid independent replication cohort')
        dest = path/'replication.json'
    reset_task = None
    if lesson is not None:
        if stage != "lesson":
            raise ValueError("Only lesson diagnostics can use a modified start")
        from motor_starts import MotorStarts
        base, per_q = 1_322_000_000 + 100_000*lesson, 2
        dest = path/f"lesson-{lesson}-{model.num_timesteps}.json"
        reset_task = MotorStarts(modality, lesson, mix=False)
    digest = sha(checkpoint)
    seeds = [(q, base+q*10000+i) for i in range(per_q) for q in range(1,5)]
    report = json.loads(dest.read_text()) if dest.exists() else dict(checkpoint_sha256=digest, rows=[])
    rows = report["rows"]
    if modality == "camera":
        device = os.environ["ICL_RENDERER_BUS"]
        renderer = "software" if device=="software" else "hardware"
        if rows and report.get("renderer","software") != renderer:
            raise ValueError("One stock rendering backend is required throughout a camera cohort")
        report["renderer"] = renderer
    if (report["checkpoint_sha256"] != digest or
            [(r["quadrant"],r["seed"]) for r in rows] != seeds[:len(rows)]):
        raise ValueError("Evaluation checkpoint or existing seeds differ")
    if is_test:
        frozen = json.loads((path/"selection.json").read_text())
        if frozen["sha256"] != digest:
            raise ValueError("Qualification checkpoint differs from the frozen weights")
    if reset_task is not None:
        report.update(reset_level=lesson, cohort="curriculum diagnostic")
    env = make_env(modality, False, reset_task=reset_task, critic_clock="time_remaining" in model.observation_space.spaces)
    try:
        for q, seed in seeds[len(rows):len(rows)+allowance]:
            env.unwrapped.quadrants = (q,)
            obs, _ = env.reset(seed=seed)
            initial = placement_errors(env.unwrapped)
            contact = moved = False
            peak = 0.
            low = clipped = switches = contact_ticks = 0
            previous_lift = None
            for tick in range(150):
                action, _ = model.predict(obs, deterministic=True)
                obs, _, term, trunc, info = env.step(action)
                if (term or trunc) != (tick==149):
                    raise RuntimeError("Unexpected native episode duration")
                contact |= bool(info["contact"])
                moved |= info["displacement"] > .02
                peak = max(peak, float(info["peak"]))
                low += int(action[2] < 0.)
                switches += int(previous_lift is not None and action[2] != previous_lift)
                previous_lift = action[2]
                contact_ticks += int(info["contact"])
                clipped += int(np.sum(np.abs(action[:2]) >= .99))
            final = placement_errors(env.unwrapped)
            delta = initial-final
            rows.append(dict(seed=seed, quadrant=q, contact=contact, moved=bool(moved), peak=peak,
                             reached=peak>=.9, finished=bool(info["success"]), final=float(info["overlap"]),
                             lower_ticks=low, xy_near_bound=clipped/300, distance_gained_cm=100*delta[0],
                             yaw_gained_deg=np.rad2deg(delta[1]), final_distance_cm=100*final[0],
                             final_yaw_error_deg=np.rad2deg(final[1]), lift_switches=switches, contact_ticks=contact_ticks))
            if modality=="camera":
                rows[-1]["renderer_device"] = device
            report.update(steps=model.num_timesteps, episodes=len(rows),
                          **{key:sum(r[key] for r in rows) for key in ("contact","moved","reached","finished")},
                          mean_peak=float(np.mean([r["peak"] for r in rows])),
                          mean_final=float(np.mean([r["final"] for r in rows])))
            write(dest, report)
    finally:
        env.close()
    if len(rows) != len(seeds):
        return False
    print(f"{modality} {stage} at {model.num_timesteps:,}: {report['finished']}/{len(rows)} finishes; "
          f"{report['contact']} contacts; mean peak {report['mean_peak']:.3f}", flush=True)
    if is_test:
        write(path/"done.json", dict(steps=model.num_timesteps, test_finishes=report["finished"],
                                     qualified=report["finished"]>=32))
    elif lesson is not None or not manage_selection:
        return True
    elif report["finished"] >= 9:
        write(path/"selection.json", dict(steps=model.num_timesteps, checkpoint=checkpoint.name,
                                         sha256=digest, development_finishes=report["finished"]))
    elif model.num_timesteps == CHECKS[-1]:
        write(path/"done.json", dict(steps=model.num_timesteps, qualified=False, development_finishes=report["finished"]))
    return True


def run(args):
    mode = args.modality
    path = run_folder(mode, args.relative, args.contact)
    path.mkdir(parents=True, exist_ok=True)
    protocol = path/"protocol.json"
    plan = design(mode)
    checks = CHECKS
    update = UPDATE
    if args.relative:
        parent = ROOT/mode/f"candidate-{RELATIVE_PARENT}.zip"
        update = RELATIVE_UPDATE
        checks = (14400, *(s for s in CHECKS if s>RELATIVE_PARENT))
        plan.update(parent=str(parent), parent_sha256=sha(parent), parent_decisions=RELATIVE_PARENT,
                    action_mean="original world XY plus trainable coefficients in observed relative coordinate frames",
                    initialization="identical parent policy and value function; zero relative coefficients; fresh Adam",
                    update_steps=update, development_steps=list(checks), episodes_per_update=16, epochs_per_update=4)
    if args.contact:
        parent = run_folder(mode,True)/f"candidate-{CONTACT_PARENT}.zip"
        checks = (38400, *(s for s in CHECKS if s>CONTACT_PARENT))
        plan.update(parent=str(parent), parent_sha256=sha(parent), parent_decisions=CONTACT_PARENT,
                    development_steps=list(checks), initialization="preserved relative XY, features and critic; fresh Adam; "
                    "lift logits reset to odds 2:1 lower; last lift sign excluded from actor",
                    reward="signed realized placement, positioning, once-only first contact and combined placement records, "
                           "above-reset placement occupancy and deadline success")
        schedule=path/"reward-schedule.json"
        if schedule.exists() and json.loads(schedule.read_text()) != SETTLEMENT:
            raise ValueError("Contact credit schedule differs on resume")
        if not schedule.exists():
            write(schedule,SETTLEMENT)
        expansion = dict(start_at_decisions=CONDITION_AT,
                         policy="one learned lift probability and separate observation-dependent XY means and scales "
                                "for raising and lowering; same native motor actions and PPO likelihood",
                         initialization="copy previous weights and Adam moments; new head initially has zero effect")
        expansion_path = path/"xy-policy-schedule.json"
        if expansion_path.exists() and json.loads(expansion_path.read_text())!=expansion:
            raise ValueError("XY policy schedule differs on resume")
        if not expansion_path.exists():
            write(expansion_path,expansion)
        region_plan=dict(from_decisions=GOAL_REGION_AT,gae_lambda=GOAL_REGION_LAMBDA,
                         minibatches="keep every actual transition; add up to 12.5 percent more rows per epoch, "
                         "taken only from the current on-policy rollout; no cross-update replay",
                         maximum_repetitions={"0.50":2,"0.75":6,"0.90":12},
                         priority="better native overlap immediately before or after the real motor decision")
        region_path=path/"goal-region-schedule.json"
        if region_path.exists() and json.loads(region_path.read_text())!=region_plan:
            raise ValueError("Goal-region update schedule differs on resume")
        if not region_path.exists():
            write(region_path,region_plan)
        motion_plan = dict(start_at_decisions=MOTION_CREDIT_AT,
                           placement="pay the discounted value of each measured placement gain or loss on its tick",
                           preserved="full-episode discounted objective, success bonuses, native resets and actions",
                           optimizer="preserve current PPO policy, value function, rollout settings and Adam")
        motion_path = path/"placement-credit-schedule.json"
        if motion_path.exists() and json.loads(motion_path.read_text()) != motion_plan:
            raise ValueError("Placement credit schedule differs on resume")
        if not motion_path.exists():
            write(motion_path,motion_plan)
        if mode=="camera":
            light_plan = dict(from_decisions=SETTLE_AT,software_training="one stock episode then three without "
                              "shadows and reflections, original MSAA in all four",hardware_training="stock",
                              development_and_qualification="stock", measured_probe="software-lighting-probe.json")
            lighting_path=path/"software-lighting-plan.json"
            if lighting_path.exists() and json.loads(lighting_path.read_text())!=light_plan:
                raise ValueError("Software lighting plan differs on resume")
            if not lighting_path.exists():
                write(lighting_path,light_plan)
    if protocol.exists() and json.loads(protocol.read_text()) != plan:
        raise ValueError("Another design already uses this run directory")
    write(protocol,plan)
    latest = path/"latest.zip"
    count = 4 if mode=="state" else 1
    env = None
    model = PPO.load(latest,device="cpu") if latest.exists() else None
    updates = 0
    try:
        while not (path/"done.json").exists():
            step = model.num_timesteps if model is not None else 0
            selection = path/"selection.json"
            dev = path/f"development-{step}.json"
            next_stage = "contact" if args.relative else "relative"
            handoff_step = CONTACT_PARENT if args.relative else RELATIVE_PARENT
            handoff = not args.contact and (path/f"request-{next_stage}").exists() and not selection.exists()
            if handoff and step >= handoff_step:
                source = path/f"candidate-{handoff_step}.zip"
                if not source.exists() and step==handoff_step:
                    save(model, source)
                write(path/"done.json",dict(steps=step, continuation=next_stage, parent=source.name,
                                             parent_sha256=sha(source), qualification_opened=False))
                write(path/"progress.json",dict(steps=step,phase="continued"))
                return
            measured = json.loads(dev.read_text()) if dev.exists() else {}
            early_miss = handoff and measured.get("episodes",0)-measured.get("finished",0)>3 and step<handoff_step
            if early_miss and not (path/f"early-stop-{step}.json").exists():
                write(path/f"early-stop-{step}.json",dict(reason="Nine finishes already impossible before requested continuation",
                                                          scored=measured["episodes"], finished=measured["finished"]))
                write(path/"progress.json",dict(steps=step,phase="training"))
                if mode=="camera":
                    return
            pending = measured.get("episodes",0)<12 or measured.get("finished",0)>=9 or step==CHECKS[-1]
            if selection.exists() or (step in checks and pending and not early_miss):
                stage = "qualification" if selection.exists() else "development"
                required_renderer = "any"
                if mode=="camera":
                    if stage=="qualification" or not args.relative:
                        required_renderer = "software"
                    elif dev.exists():
                        required_renderer = json.loads(dev.read_text())["renderer"]
                status = dict(steps=step, phase=stage, renderer=required_renderer)
                write(path/"progress.json",status)
                if mode=="camera":
                    renderer = "software" if os.getenv("ICL_RENDERER_BUS")=="software" else "hardware"
                    if updates or required_renderer not in ("any",renderer):
                        return
                    write(path/"progress.json",dict(status,renderer=renderer))
                candidate = path/f"candidate-{step}.zip"
                if stage=="development" and not candidate.exists():
                    save(model,candidate)
                if stage=="qualification" and candidate.name != json.loads(selection.read_text())["checkpoint"]:
                    raise ValueError("Training advanced after checkpoint selection")
                if not evaluate(path, mode, model, candidate, stage, args.eval_episodes):
                    return
                if (path/"done.json").exists():
                    write(path/"progress.json",dict(steps=step,phase="complete"))
                    return
                if mode == "camera":
                    next_phase = "qualification" if selection.exists() else "training"
                    write(path/"progress.json", dict(steps=step,phase=next_phase))
                    return
                continue
            if updates >= args.updates:
                return
            if env is None:
                mixed = mode=="camera" and args.contact and step>=SETTLE_AT and os.getenv("LIBGL_ALWAYS_SOFTWARE")=="1"
                env = DummyVecEnv([lambda: make_env(mode, True, args.contact, mixed) for _ in range(count)])
                if model is None:
                    model = make_model(mode, env, args.relative, args.contact)
                    if args.relative:
                        source_policy = PPO.load(parent, device="cpu")
                        model = restart_lift(source_policy, model) if args.contact else transfer_actor(source_policy, model)
                        step = model.num_timesteps
                else:
                    model.set_env(env)
            if args.contact and step>=CONDITION_AT and not isinstance(model.policy,LiftConditionedPolicy):
                source = path/f"before-conditional-xy-{step}.zip"
                if not source.exists():
                    save(model,source)
                model = condition_xy_on_lift(model,make_model(mode,env,True,True,True))
                write(path/"conditional-xy-handoff.json",dict(step=step,parent=source.name,parent_sha256=sha(source)))
                save(model,latest)
            if args.contact and step>=GOAL_REGION_AT and not isinstance(model.rollout_buffer,GoalRegionBuffer):
                source=path/f"before-goal-region-{step}.zip"
                if not source.exists():
                    save(model,source)
                enable_goal_region_updates(model,GOAL_REGION_LAMBDA)
                write(path/"goal-region-handoff.json",dict(step=step,parent=source.name,parent_sha256=sha(source)))
                save(model,latest)
            model.set_random_seed(TRAIN[mode]+step)
            model.set_env(model.get_env(), force_reset=True)
            settled = args.contact and step>=SETTLE_AT
            motion_credit = args.contact and step>=MOTION_CREDIT_AT
            if motion_credit and step == MOTION_CREDIT_AT:
                source = path/f"before-placement-credit-{step}.zip"
                if not source.exists():
                    save(model,source)
            if args.contact:
                if model.gamma != GAMMA:
                    raise ValueError("PPO and shaping discounts differ")
                env.env_method("use_settled_reward", settled, motion_credit)
            live = path/"rollout-progress.json" if mode=="camera" else None
            stats = MotorTrainingStats(count,live,step,update)
            if live is not None:
                write(live,dict(checkpoint_steps=step,sampled=0,update_size=update,episodes=0))
            start = time.monotonic()
            model.learn(update, reset_num_timesteps=False, callback=stats, log_interval=None)
            if stats.counts["episodes"] != update//150:
                raise RuntimeError("A PPO update lost physical episodes")
            save(model,latest)
            step = model.num_timesteps
            write(path/"updates"/f"{step:09d}.json",dict(steps=step,seconds=time.monotonic()-start,
                  settled_contact_credit=settled, immediate_placement_credit=motion_credit,
                  xy_conditioned_on_lift=isinstance(model.policy,LiftConditionedPolicy),
                  goal_region_minibatches=isinstance(model.rollout_buffer,GoalRegionBuffer),
                  **stats.counts, **stats.measurements(), optimizer={k:float(v) for k,v in model.logger.name_to_value.items()
                                             if k.startswith("train/") and np.isscalar(v)}))
            write(path/"progress.json",dict(steps=step,phase="development" if step in checks else "training"))
            updates += 1
    finally:
        if env is not None:
            env.close()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("modality",choices=tuple(TRAIN))
    parser.add_argument("--relative",action="store_true")
    parser.add_argument("--contact",action="store_true")
    parser.add_argument("--updates",type=int,default=CHECKS[-1]//UPDATE)
    parser.add_argument("--eval-episodes",type=int,default=40)
    args=parser.parse_args()
    args.relative = args.relative or args.contact
    if min(args.updates,args.eval_episodes)<1:
        parser.error("Block sizes must be positive")
    torch.set_num_threads(1)
    directory=run_folder(args.modality,args.relative,args.contact)
    directory.mkdir(parents=True,exist_ok=True)
    with (directory/"writer.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args)

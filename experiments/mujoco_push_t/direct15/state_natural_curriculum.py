"""A secondary PPO study that selects real seeded starts, then restores fully uniform sampling."""
import fcntl
import hashlib
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from benchmark import write
from direct_task import DirectTeacherEnv, placement_errors
from env import CENTER
from ppo import save
from train_state import evaluate_state, rank


FOCUS = 90_000
FADE_END = 216_000
MIN_UNIFORM = 180_000
RULE = ("At 600k or 900k after at least 192k decisions with the most recent uniform exploration "
        "setting, switch only with zero deterministic finishes, at most one reach and mean peak "
        "<=0.25 on the 12 registered development starts. No test-based switching.")
PLAN = dict(rule=RULE,first_phase_steps=FOCUS,fade_complete_at=FADE_END,
    minimum_uniform_steps_before_nomination=MIN_UNIFORM,selection_probability=.70,
    bounds=dict(distance_max_m=.14,yaw_error_max_deg=45.,tip_distance_max_m=.24),
    sampling="Unmodified all-quadrant natural resets with integer seeds in [1500000000,1800000000). "
             "If selected for filtering, reject up to 127 starts based only on the initial physical geometry; "
             "accept draw 128 regardless. Other episodes use the first natural draw. All episodes play "
             "the full original 15 seconds with the identical PPO reward and motor interface.",
    selection="Linear fade after 90k. From 216k onward always use the first original reset draw. "
              "Only nominate a frozen checkpoint on the uniform 12 development seeds following 180k "
              "further uniform training decisions; require >=9/12 before one 40-seed qualification.")


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def register(root):
    path=root/"natural-reset-plan.json"
    if path.exists() and json.loads(path.read_text())!=PLAN:
        raise ValueError("Natural-reset study plan changed")
    if not path.exists():
        write(path,PLAN)


def consider(root,step,latest_setting,report):
    if step not in (600_000,900_000) or step-latest_setting < 192_000:
        return None
    register(root)
    candidate=root/f"candidate-{step}.zip"
    behavior=candidate.with_name(f"{candidate.stem}-behavior.json")
    if not behavior.is_file():
        from state_rollout_audit import audit
        audit(candidate)
    means=json.loads(behavior.read_text())["means"]
    decision=dict(rule=RULE,checkpoint_sha256=checksum(candidate),step=step,
        latest_uniform_setting_step=latest_setting,finished=report["finished"],reached=report["reached"],
        mean_xy_clipping_probability=means["mean_xy_action_clipping_probability"],
        mean_distance_reduction_m=means["distance_reduction_m"],mean_angle_reduction_deg=means["angle_reduction_deg"],
        mean_peak=report["mean_peak"],switch=report["finished"]==0 and report["reached"]<=1 and report["mean_peak"]<=.25,
        qualification_opened=False)
    write(root/f"natural-reset-decision-{step}.json",decision)
    if decision["switch"]:
        write(root/"natural-reset-handoff.json",dict(checkpoint=candidate.name,**decision))
        return candidate


class NaturalTrainingStarts(gym.Wrapper):
    def __init__(self,worker,folder,parent_step):
        super().__init__(DirectTeacherEnv("state","directional"))
        self.worker=worker
        self.folder=folder
        self.parent_step=parent_step
        self.set_progress(parent_step)

    def set_progress(self,step):
        self.current=step
        self.ordinal=0

    def reset(self,**kwargs):
        if kwargs.get("options"):
            raise ValueError("Training curriculum never overrides physical reset options")
        rng=np.random.default_rng(np.random.SeedSequence([3771,self.worker,self.current,self.ordinal]))
        self.ordinal+=1
        elapsed=self.current-self.parent_step
        probability=.70*np.clip((FADE_END-elapsed)/(FADE_END-FOCUS),0.,1.)
        filtering=rng.random()<probability
        for draw in range(1,129):
            seed=int(rng.integers(1_500_000_000,1_800_000_000))
            obs,info=self.env.reset(seed=seed)
            distance,angle=placement_errors(self.unwrapped)
            tip_gap=float(np.linalg.norm(self.unwrapped.tip[:2]-self.unwrapped.block_pose[0]))
            meets=distance<=.14 and np.rad2deg(angle)<=45. and tip_gap<=.24
            if not filtering or meets or draw==128:
                break
        direction=self.unwrapped.goal_xy-CENTER
        quadrant=(1 if direction[0]>0 else 2) if direction[1]>0 else (4 if direction[0]>0 else 3)
        self.current_start=dict(step=self.current,worker=self.worker,episode_ordinal=self.ordinal-1,
            seed=seed,quadrant=quadrant,filter_probability=float(probability),filter_requested=bool(filtering),
            draws=draw,meets_easy_bounds=bool(meets),distance_m=float(distance),yaw_error_deg=float(np.rad2deg(angle)),
            tip_distance_m=tip_gap)
        return obs,info

    def step(self,action):
        obs,reward,term,trunc,info=self.env.step(action)
        if term or trunc:
            with (self.folder/"completed-training-starts.jsonl").open("a") as f:
                print(json.dumps(dict(**self.current_start,finished=bool(info["success"]))),file=f)
        return obs,reward,term,trunc,info


def run(parent):
    from train_direct_state import DEV_BASE, TEST_BASE, SAVE_INTERVAL, TrainingSummary
    handoff=json.loads((parent.parent/"natural-reset-handoff.json").read_text())
    if checksum(parent)!=handoff["checkpoint_sha256"] or not handoff["switch"]:
        raise ValueError("Curriculum handoff needs a matching qualifying uniform checkpoint")
    start=handoff["step"]
    folder=parent.parent.parent/f"{parent.parent.name}-natural-starts-{start}"
    folder.mkdir(exist_ok=True)
    with (folder/"writer.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (folder/"qualification.json").is_file() or (folder/"budget.json").is_file():
            return
        checkpoints=sorted({start+i for i in (48_000,90_000,156_000,216_000,300_000,396_000,480_000,600_000)}
                           |{n for n in (1_200_000,1_800_000,2_400_000) if n>=start+396_000})
        register(folder)
        write(folder/"protocol.json",dict(**PLAN,parent=str(parent),parent_sha256=checksum(parent),
              uniform_resume_step=start+FADE_END,earliest_qualification_step=start+FADE_END+MIN_UNIFORM,
              development_steps=checkpoints,development_base=DEV_BASE,qualification_base=TEST_BASE))
        frozen=folder/"frozen.json"
        if not frozen.is_file():
            env=DummyVecEnv([lambda i=i: NaturalTrainingStarts(i,folder,start) for i in range(2)])
            try:
                latest=folder/"latest.zip"
                model=PPO.load(latest if latest.is_file() else parent,env=env,device="cpu")
                model.set_random_seed(1_415_000_000+model.num_timesteps)
                for target in checkpoints:
                    path=folder/f"development-{target}.json"
                    if path.exists():
                        report=json.loads(path.read_text())
                    else:
                        if model.num_timesteps>target:
                            raise ValueError("Missing earlier curriculum evaluation")
                        while model.num_timesteps<target:
                            env.env_method("set_progress",model.num_timesteps)
                            if model.num_timesteps==start+FADE_END:
                                # VecEnv already reset an episode at the end of the previous
                                # rollout. Discard that unused draw at the exact phase boundary.
                                model._last_obs=env.reset()
                                model._last_episode_starts=np.ones(env.num_envs,dtype=bool)
                            summary=TrainingSummary(env.num_envs)
                            model.learn(min(target-model.num_timesteps,SAVE_INTERVAL),reset_num_timesteps=False,callback=summary)
                            save(model,latest)
                            write(folder/f"training-{model.num_timesteps}.json",dict(step=model.num_timesteps,**summary.counts))
                        save(model,folder/f"candidate-{target}.zip")
                        report=evaluate_state(model,"full",DEV_BASE,3)
                        write(path,report)
                    if target>=start+FADE_END+MIN_UNIFORM and report["finished"]>=9:
                        path=folder/f"candidate-{target}.zip"
                        write(frozen,dict(step=target,path=path.name,sha256=checksum(path),rank=rank(report)))
                        break
            finally:
                env.close()
        if frozen.is_file():
            selected=json.loads(frozen.read_text())
            path=folder/selected["path"]
            if checksum(path)!=selected["sha256"]:
                raise ValueError("Selected curriculum checkpoint changed")
            result=evaluate_state(PPO.load(path,device="cpu"),"full",TEST_BASE,10)
            write(folder/"qualification.json",dict(checkpoint_sha256=selected["sha256"],**result))
        else:
            write(folder/"budget.json",dict(steps=checkpoints[-1],qualified=False,qualification_opened=False))

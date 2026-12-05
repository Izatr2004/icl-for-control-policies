"""Collect the selected teacher's executed motor decisions for goal-hidden ICL."""
import argparse
import fcntl
import hashlib
import json
import numpy as np

from benchmark import write
from control import CENTER_XY, HALF_RANGE, Script
from data import ACTION_DIM, EPISODES, HORIZON, SPLITS, STATE_DIM, episode_seed, goal_for, groups, save_group, student_state
from delta_control import DELTA_XY_METERS, DeltaXY
from direct15.icl_sources import BC, MANIFEST, ROOT, SCRIPT_NAME, load_teacher, resolve, script_files


SOURCE = BC.name
DATA = ROOT/"data"
BASE = BC.base
FROZEN_SHA = BC.sha256


def trial(env, teacher, split, q, index, slot, record=True, replay=None, *, reset_seed=None, target=None):
    if (reset_seed is None)!=(target is None):
        raise ValueError("A custom trial needs both its reset seed and target")
    seed = episode_seed(split,q,index,slot) if reset_seed is None else reset_seed
    goal = goal_for(split,q,index) if target is None else target
    env.unwrapped.quadrants=(q,)
    obs,info = env.reset(seed=seed,options={"goal_xy":goal})
    if not np.array_equal(goal,env.unwrapped.goal_xy):
        raise ValueError("Reset missed its prescribed physical goal")
    if (teacher is None) == (replay is None):
        raise ValueError("Supply exactly one source of motor commands")
    if teacher is Script:
        script = Script(env.unwrapped, seed + 1, True)
        def decide(obs, info):
            return env.action_from_absolute(script.command(info))
    elif teacher is not None:
        teacher.reset()
        def decide(obs, info):
            return teacher.act(obs)
    state = np.empty((HORIZON,STATE_DIM),np.float32)
    action = np.empty((HORIZON,ACTION_DIM),np.float32)
    overlap = np.empty(HORIZON,np.float32)
    peak = 0.
    physics = hashlib.sha256()
    for tick in range(HORIZON):
        state[tick] = student_state(env.unwrapped)
        physics.update(env.unwrapped.data.qpos.tobytes())
        physics.update(env.unwrapped.data.qvel.tobytes())
        action[tick] = decide(obs, info) if replay is None else replay[tick]
        if not np.isfinite(action[tick]).all() or np.max(np.abs(action[tick]))>1.00001:
            raise ValueError("Invalid direct motor output")
        obs,_,term,trunc,info = env.step(action[tick].copy())
        if bool(term or trunc)!=(tick==HORIZON-1):
            raise ValueError("Wrong direct control horizon")
        overlap[tick] = info["overlap"]
        peak = max(peak,float(info["peak"]))
    physics.update(env.unwrapped.data.qpos.tobytes())
    physics.update(env.unwrapped.data.qvel.tobytes())
    row = dict(seed=seed,quadrant=q,index=index,peak=peak,final=float(info["overlap"]),
               reached=peak>=.90,finished=bool(info["success"]),physics_sha256=physics.hexdigest())
    if record:
        row.update(state=state,action=action,overlap=overlap)
    return row


def replay_check(env, sample, split, q, i, source=BC):
    direct_step=env.env.step
    ticks=0
    def check_target(absolute):
        nonlocal ticks
        label=sample["action"][0,ticks]
        expected_xy=np.clip((env.unwrapped.tip[:2]+DELTA_XY_METERS*label[:2]-CENTER_XY)/HALF_RANGE,-1.,1.)
        expected=np.asarray([*expected_xy,label[2]],np.float32)
        if not np.array_equal(expected,absolute):
            raise ValueError("Saved delta produces a different underlying Cartesian command")
        ticks+=1
        return direct_step(absolute)
    env.env.step=check_target
    try:
        replay=trial(env,None,split,q,i,0,replay=sample["action"][0])
    finally:
        env.env.step=direct_step
    for key in ("state","action","overlap","physics_sha256","reached","finished"):
        if not np.array_equal(replay[key],sample[key][0]):
            raise ValueError(f"Stored actions did not reproduce {key}")
    write(source.base/"action-replay.json",dict(seed=replay["seed"],ticks=ticks,teacher_sha256=source.sha256,
          raw_command_to_servo_target_bit_identical=True,physics_qpos_qvel_sha256=replay["physics_sha256"],
          pre_action_student_states_identical=True,overlaps_identical=True,task_outcome_identical=True))


def build(env, teacher, split, q, i, source=BC):
    path=source.base/split/f"q{q}-{i:03d}.npz"
    if path.exists():
        with np.load(path) as prev:
            if str(prev["checkpoint_sha256"])!=source.sha256:
                raise ValueError(f"Teacher source changed in {path}")
        return
    rows=[trial(env,teacher,split,q,i,s) for s in range(EPISODES)]
    arrays={k:np.stack([r[k] for r in rows]) for k in ("state","action","overlap","reached","finished","physics_sha256")}
    save_group(path,**arrays,seeds=np.asarray([r["seed"] for r in rows]),goal_xy=goal_for(split,q,i),
        quadrant=q,index=i,split=split,teacher=source.name,checkpoint_sha256=source.sha256)
    print("saved",path, "finished",sum(r["finished"] for r in rows),flush=True)


def ceiling(env, teacher, split, source=BC):
    path=source.base/f"{split}-teacher-ceiling.json"
    report=json.loads(path.read_text()) if path.exists() else dict(teacher_sha256=source.sha256,rows=[])
    if report["teacher_sha256"]!=source.sha256:
        raise ValueError("Teacher ceiling source changed")
    done={r["seed"] for r in report["rows"]}
    for q,i in groups(split):
        if episode_seed(split,q,i,3) in done:
            continue
        report["rows"].append(trial(env,teacher,split,q,i,3,record=False))
        report.update(episodes=len(report["rows"]),finished=sum(r["finished"] for r in report["rows"]),
                      reached=sum(r["reached"] for r in report["rows"]))
        write(path,report)


def collect(source=BC):
    base=source.base
    base.mkdir(parents=True,exist_ok=True)
    with (base/"collector.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        teacher=load_teacher(source)
        if (base/"complete.json").is_file():
            if json.loads((base/"complete.json").read_text())["sha256"]!=source.sha256:
                raise ValueError("Completed dataset has a different source")
            return
        scripted=source.name==SCRIPT_NAME
        origin=dict(source_files=script_files(),script_seed="reset seed + 1") if scripted else dict(manifest=str(MANIFEST))
        labels="script.command(info) encoded by DeltaXY.action_from_absolute" if scripted else "BC actor output"
        print("collecting",source.name,source.sha256,flush=True)
        env=DeltaXY("state","full")
        try:
            write(base/"protocol.json",dict(teacher=source.name,**origin,sha256=source.sha256,
                  sample_rule="Keep every trajectory, including failures; three trajectories per goal",
                  split={k:dict(quadrants=v[1],goals_per_quadrant=v[2]) for k,v in SPLITS.items()},
                  student_input="9 physical measurements from teacher_icl.data.student_state; true goal stored separately as reset metadata",
                  labels=f"{labels} actually passed to DeltaXY on each 100 ms tick",
                  test_query="reserved slot 3, shared across teacher ceiling and all student conditions"))
            build(env,teacher,"train",1,0,source)
            if not (base/"action-replay.json").is_file():
                with np.load(base/"train"/"q1-000.npz") as first:
                    replay_check(env,first,"train",1,0,source)
            counts={}
            for split in SPLITS:
                for q,i in groups(split):
                    build(env,teacher,split,q,i,source)
                paths=list((base/split).glob("q*-*.npz"))
                expected=list(groups(split))
                if len(paths)!=len(expected):
                    raise ValueError("Incomplete source dataset")
                finished=0
                for path in paths:
                    with np.load(path) as row:
                        finished+=int(row["finished"].sum())
                counts[split]=dict(goals=len(paths),episodes=EPISODES*len(paths),finished=finished)
                if scripted:
                    write(base/split/"complete.json",dict(**counts[split],teacher_sha256=source.sha256))
            for split in ("test-in","test-q4"):
                ceiling(env,teacher,split,source)
            write(base/"complete.json",dict(teacher=source.name,sha256=source.sha256,split=counts))
        finally:
            env.close()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",choices=(BC.name,SCRIPT_NAME),default=BC.name)
    collect(resolve(parser.parse_args().source))

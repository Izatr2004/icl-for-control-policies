"""Collect frozen-camera teacher trajectories with the goal hidden in student inputs."""
import argparse
from contextlib import contextmanager
from concurrent.futures import ProcessPoolExecutor
import cProfile
import fcntl
import hashlib
import json
import multiprocessing
import os
import time
from pathlib import Path
import pstats

# In-flight scheduler shells can request software fallback even when the
# dedicated helper owns it. Yield before importing Torch and MuJoCo.
if __name__ == "__main__" and os.getenv("LIBGL_ALWAYS_SOFTWARE") == "1":
    try:
        scheduler_fd = os.readlink("/proc/self/fd/8")
    except OSError:
        scheduler_fd = ""
    if scheduler_fd.endswith("/scheduler.lock"):
        with Path("runs/mujoco-pusht/teacher-icl/data/spare-cpu.lock").open("a") as helper:
            try:
                fcntl.flock(helper, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                time.sleep(8)
                raise SystemExit(0)

import numpy as np
import torch

from camera_eval import load_deployment
from control import SharedXY
from data import ROOT, episode_seed, goal_for, group_path, groups, save_group

REPAIR = Path("runs/mujoco-pusht/shared-xy-15s/repair26")
DEPLOYMENTS = {"camera-ppo": REPAIR / "camera-final", "camera-bc": REPAIR / "matched-bc/camera"}
SPLITS = ("train", "validation", "test-in", "test-q4")


@contextmanager
def render_capacity():
    if os.getenv("LIBGL_ALWAYS_SOFTWARE") != "1":
        yield
        return
    while True:
        slots = [Path("/tmp/icl-mujoco-primary-render.lock")]
        if os.getloadavg()[0] < .625*len(os.sched_getaffinity(0)):
            slots.append(Path("/tmp/icl-mujoco-secondary-render.lock"))
        for path in slots:
            with path.open("a") as candidate:
                try: fcntl.flock(candidate,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError: continue
                yield
                return
        time.sleep(.5)


def schedule(per_quadrant):
    # Deliver the predeclared pilot before the full ID/Q4 test collections.
    work = sorted(((int(j >= 2 or split not in ("train","validation")),j,split_i,q,split)
                   for split_i, split in enumerate(SPLITS)
                   for q, j in groups(split) if j < per_quadrant))
    return [(split,q,j) for _,j,_,q,split in work]


def assert_hidden_target(env):
    e = env.unwrapped
    marker_ids = [e.model.geom(i).id for i in range(e.model.ngeom)
                  if e.model.geom(i).name.startswith("t_goal_")]
    if len(marker_ids) != 2 or any(e._camera_option.geomgroup[e.model.geom_group[i]] for i in marker_ids):
        raise RuntimeError("The target marker must be hidden in the original RGB camera")


def sensor_input(observation):
    # Keep the student input allowlist separate from the teacher-only goal dictionary.
    rgb = np.asarray(observation["rgb"])
    proprio = np.asarray(observation["proprio"], dtype=np.float32)
    if rgb.dtype != np.uint8 or rgb.shape != (96, 96, 3) or proprio.shape != (16,):
        raise ValueError("Unexpected camera or proprioceptive sensor shape")
    return rgb, proprio


def tracker_audit(actor):
    tracker = actor.camera
    frame = getattr(tracker,"first_invalid_evidence_frame",None)
    return dict(tracker_empty_crops=getattr(tracker,"invalid_evidence_crops",-1),
                tracker_first_empty_frame=0 if frame is None else int(frame))


def record_episode(env, deployment, goal, q, seed):
    selector, constructor = deployment
    env.unwrapped.quadrants = (q,)
    actor = constructor(selector, seed+1)
    frames = np.empty((150, 96, 96, 3), np.uint8)
    proprio = np.empty((150, 16), np.float32)
    actions = np.empty((150, 3), np.float32)
    applied = np.empty((150, 3), dtype="<f8")
    exact = hashlib.sha256()
    overlap = np.empty(150, np.float32)
    reached = False
    peak = 0.
    try:
        obs, _ = env.reset(seed=seed, options={"goal_xy":goal})
        assert_hidden_target(env)
        np.testing.assert_array_equal(env.unwrapped.goal_xy, goal)
        for tick in range(150):
            frames[tick], proprio[tick] = sensor_input(obs)
            action, _, _ = actor.step(obs)
            actions[tick] = action
            applied[tick] = action
            exact.update(applied[tick].tobytes())
            obs, _, term, trunc, info = env.step(action)
            if bool(term or trunc) != (tick == 149):
                raise RuntimeError("Unexpected episode horizon")
            overlap[tick] = info["overlap"]
            reached |= info["peak"] >= .9
            peak = max(peak,float(info["peak"]))
        return dict(rgb=frames, proprio=proprio, action=actions, audit_action_f64=applied, overlap=overlap,
                    reached=bool(reached), finished=bool(info["success"]), seed=seed,
                    peak=peak,final=float(info["overlap"]),
                    exact_action_sha256=exact.hexdigest(), provenance="independent closed loop",
                    renderer="stock software EGL" if os.getenv("LIBGL_ALWAYS_SOFTWARE")=="1" else "stock hardware EGL",
                    **tracker_audit(actor))
    finally:
        if hasattr(actor, "close"):
            actor.close()


def profiled_episode(env, deployment, goal, q, seed, folder):
    backend="software" if os.getenv("LIBGL_ALWAYS_SOFTWARE")=="1" else "hardware"
    report=folder/f"{backend}-profile.txt"
    if not report.exists():
        with report.with_suffix(".lock").open("a") as probe:
            acquired=True
            try: fcntl.flock(probe,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError: acquired=False
            if acquired and not report.exists():
                profiler=cProfile.Profile()
                row=profiler.runcall(record_episode,env,deployment,goal,q,seed)
                temporary=report.with_suffix(".tmp")
                with temporary.open("w") as out:
                    pstats.Stats(profiler,stream=out).strip_dirs().sort_stats("cumulative").print_stats(45)
                temporary.replace(report)
                return row
    return record_episode(env,deployment,goal,q,seed)


def pack(path, chunks, teacher, split, q, j, goal, digest):
    columns = {}
    for slot, chunk in enumerate(chunks):
        with np.load(chunk) as d:
            assert int(d["seed"]) == episode_seed(split, q, j, slot)
            if str(d["checkpoint_sha256"]) != digest:
                raise ValueError("Mixed teacher checkpoints in a prompt group")
            for name in ("rgb", "proprio", "action", "overlap", "finished", "reached", "seed"):
                columns.setdefault("seeds" if name == "seed" else name, []).append(d[name])
            for key, default in (("exact_action_sha256",""),("provenance","independent closed loop"),
                                 ("renderer","stock EGL, backend unrecorded")):
                columns.setdefault(key,[]).append(str(d[key]) if key in d else default)
            if "audit_action_f64" in d:
                columns.setdefault("audit_action_f64",[]).append(d["audit_action_f64"])
            for key in ("tracker_empty_crops","tracker_first_empty_frame"):
                columns.setdefault(key,[]).append(int(d[key]) if key in d else -1)
            columns.setdefault("reused_stock_renderer",[]).append(int(d["reused_stock_renderer"]) if "reused_stock_renderer" in d else -1)
            for key in ("verify_seconds","rollout_seconds"):
                columns.setdefault(key,[]).append(float(d[key]) if key in d else -1.)
    if len(columns.get("audit_action_f64",[]))!=3:
        columns.pop("audit_action_f64",None)
    save_group(path, **{k: np.stack(v) for k, v in columns.items()}, goal_xy=goal,
               quadrant=q, index=j, teacher=teacher, checkpoint_sha256=digest)
    for chunk in chunks:
        chunk.unlink()
    print("completed", path, "finishes", [bool(x) for x in columns["finished"]], flush=True)


def certify_bc(deployment,split,q,j,slot,seed,goal,certificate,bc_digest):
    """Induction over identical observations, internal resets and all applied motor commands."""
    from env import CENTER
    source=group_path("camera-ppo",split,q,j)
    if not source.exists():
        return None
    ppo_digest = hashlib.sha256((DEPLOYMENTS["camera-ppo"]/"selected.pt").read_bytes()).hexdigest()
    if certificate.exists():
        memo=json.loads(certificate.read_text())
        if (memo["bc_sha256"],memo["ppo_sha256"],memo["seed"])!=(bc_digest,ppo_digest,seed):
            raise RuntimeError("Cached camera equivalence audit has different provenance")
        if not memo["equivalent"]: return None
    audit_started=time.monotonic()
    def audit(equivalent, **detail):
        record=dict(bc_sha256=bc_digest,ppo_sha256=ppo_digest,ppo_group=str(source),
                    slot=slot,seed=seed,equivalent=equivalent,
                    check_seconds=time.monotonic()-audit_started,**detail)
        tmp=certificate.with_suffix(".tmp")
        tmp.write_text(json.dumps(record,indent=2)+"\n")
        tmp.replace(certificate)
    with np.load(source) as d:
        if str(d["checkpoint_sha256"]) != ppo_digest:
            raise RuntimeError("Recorded PPO actor and currently frozen PPO weights differ")
        np.testing.assert_array_equal(d["goal_xy"],goal)
        assert int(d["seeds"][slot]) == seed
        expected=str(d["exact_action_sha256"][slot]) if "exact_action_sha256" in d else ""
        rgb,pro,actions = (d[key][slot] for key in ("rgb","proprio","action"))
        sel, constructor=deployment
        actor=constructor(sel,seed+1)
        goal_obs=((goal - CENTER).astype(np.float32)*5)
        exact=hashlib.sha256()
        applied = np.empty((150,3),dtype="<f8")
        try:
            for t in range(150):
                action,_,_ = actor.step(dict(rgb=rgb[t],proprio=pro[t],goal=goal_obs))
                if not np.array_equal(np.asarray(action,np.float32),actions[t]):
                    audit(False,first_different_tick=t,comparison="recorded float32",
                          ppo_action=actions[t].tolist(),bc_action=np.asarray(action).tolist())
                    return None
                applied[t]=action
                exact.update(applied[t].tobytes())
        finally: actor.close()
        recorded_digest=bool(expected and expected not in ("None","unknown"))
        if not recorded_digest:
            from paired_state_view import original_commands, signature
            original=original_commands(d,slot,"camera-ppo")
            expected=signature(original)
            if exact.hexdigest()!=expected:
                differs=np.asarray(original,dtype="<f8").view("<u8")!=applied.view("<u8")
                first=int(np.flatnonzero(differs.any(axis=1))[0])
                audit(False,first_different_tick=first,comparison="reconstructed frozen PPO float64",
                      ppo_action=original[first].tolist(),bc_action=applied[first].tolist())
                return None
        elif exact.hexdigest() != expected:
            audit(False,comparison="recorded float64 command digest",bc_action_sha256=exact.hexdigest(),
                  ppo_action_sha256=expected)
            return None
        proof="original recorded float64 digest" if recorded_digest else "reconstructed frozen PPO commands with all original float32 labels verified"
        audit(True,comparison=proof,commands_verified=150,exact_action_sha256=expected)
        return dict(rgb=rgb,proprio=pro,action=actions,audit_action_f64=applied,overlap=d["overlap"][slot],seed=seed,
                    reached=bool(d["reached"][slot]),finished=bool(d["finished"][slot]),
                    exact_action_sha256=expected,provenance="BC verified all 150 exact PPO motor commands",
                    renderer=str(d["renderer"][slot]) if "renderer" in d else "stock EGL, backend unrecorded",
                    **tracker_audit(actor))


def next_episode(teacher, per_quadrant, deployment, digest, world, certify_only=False):
    folder = ROOT / "data" / teacher
    folder.mkdir(parents=True, exist_ok=True)
    for split,q,j in schedule(per_quadrant):
        path = group_path(teacher, split, q, j)
        if certify_only and not group_path("camera-ppo",split,q,j).exists():
            continue
        if path.exists():
            with np.load(path) as existing:
                assert str(existing["checkpoint_sha256"]) == digest
                np.testing.assert_array_equal(existing["seeds"],[episode_seed(split,q,j,n) for n in range(3)])
                needs_index = "index" not in existing
            if needs_index:
                with path.with_suffix(".lock").open("a") as package:
                    fcntl.flock(package,fcntl.LOCK_EX)
                    with np.load(path) as existing:
                        if "index" not in existing:
                            save_group(path,**dict(existing),index=j)
            continue
        path.parent.mkdir(parents=True,exist_ok=True)
        goal = goal_for(split, q, j)
        chunks = [path.parent/f".{path.stem}-episode-{n}.npz" for n in range(3)]
        produced = False
        for slot, chunk in enumerate(chunks):
            if path.exists() or chunk.exists(): continue
            certificate=chunk.with_suffix(".certificate.json")
            if certify_only and certificate.exists():
                if not json.loads(certificate.read_text())["equivalent"]: continue
            with chunk.with_suffix(".lock").open("a") as claim:
                try: fcntl.flock(claim,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError: continue
                if path.exists() or chunk.exists(): continue
                with render_capacity():
                    seed=episode_seed(split,q,j,slot)
                    started=time.monotonic()
                    row=certify_bc(deployment,split,q,j,slot,seed,goal,certificate,digest) if teacher=="camera-bc" else None
                    verify_seconds=time.monotonic()-started if teacher=="camera-bc" else 0.
                    if certify_only and row is None:
                        return True
                    started=time.monotonic()
                    independent=row is None
                    if independent:
                        reused=int(bool(world and world[0].unwrapped._renderer is not None))
                        if not world: world.append(SharedXY(True,"camera"))
                        row=profiled_episode(world[0],deployment,goal,q,seed,folder)
                    else: reused=-1
                    row["reused_stock_renderer"]=reused
                    row["verify_seconds"]=verify_seconds
                    row["rollout_seconds"]=time.monotonic()-started if independent else 0.
                save_group(chunk,**row,checkpoint_sha256=digest)
                print(teacher,split,q,j,slot,"finished",row["finished"],row["provenance"],flush=True)
                produced=True
                break
        with path.with_suffix(".lock").open("a") as package:
            fcntl.flock(package,fcntl.LOCK_EX)
            if not path.exists() and all(chunk.exists() for chunk in chunks):
                pack(path, chunks, teacher, split, q, j, goal, digest)
                produced=True
        if produced: return True
    return False


def worker(job):
    teacher, per_quadrant, block, parallel, deadline = job
    torch.set_num_threads(1)
    path = DEPLOYMENTS[teacher]
    digest = hashlib.sha256((path/"selected.pt").read_bytes()).hexdigest()
    model = load_deployment(path)
    # Allocate the stock world only when an independent rollout requires it.
    world = []
    completed = 0
    try:
        if teacher=="camera-bc" and os.getenv("LIBGL_ALWAYS_SOFTWARE")=="1":
            # Use this same low-priority worker to certify up to four stored
            # episodes before assigning its render time to an unmatched case.
            # The fast path instantiates no environment or EGL renderer.
            for _ in range(4):
                if not next_episode(teacher,per_quadrant,model,digest,world,certify_only=True): break
        for _ in range(block):
            episode_started = time.monotonic()
            if not next_episode(teacher, per_quadrant, model, digest, world): break
            completed += 1
            if parallel and os.getloadavg()[0]>.75*len(os.sched_getaffinity(0)):
                break
            # Finish any claimed episode atomically. Only start another when
            # the previous episode's cost fits in this shared slot's budget.
            duration = time.monotonic() - episode_started
            if deadline is not None and time.monotonic() + max(6., duration) > deadline:
                break
            time.sleep(.1)
    finally:
        if world: world[0].close()
    return completed


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("teacher", choices=tuple(DEPLOYMENTS))
    p.add_argument("--per-quadrant", type=int, default=24)
    p.add_argument("--block", type=int, default=3,help="0 adapts duration to current renderer and shared load")
    args = p.parse_args()
    software=os.getenv("LIBGL_ALWAYS_SOFTWARE")=="1"
    light=os.getloadavg()[0] < .625*len(os.sched_getaffinity(0))
    block=args.block or ((2 if light else 1) if software else (12 if light else 4))
    workers=min(block, (2 if software else 3) if light else 1)
    print("camera rendering workers",workers,"for",block,"episode claims",flush=True)
    deadline = time.monotonic()+41 if not software and args.block==0 else None
    jobs=[(args.teacher,args.per_quadrant,block//workers+int(i<block%workers),
           workers>1,deadline) for i in range(workers)]
    started=time.time()
    if workers==1: completed=worker(jobs[0])
    else:
        with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context("spawn")) as pool:
            completed=sum(pool.map(worker,jobs))
    ledger=ROOT/"data"/args.teacher/"block-timing.jsonl"
    with ledger.open("a") as log:
        fcntl.flock(log,fcntl.LOCK_EX)
        log.write(json.dumps(dict(started=started,seconds=time.time()-started,workers=workers,
              episodes=completed,renderer="software" if software else "hardware"))+"\n")
    if all(group_path(args.teacher,s,q,j).exists() for s,q,j in schedule(args.per_quadrant)):
        (ROOT / "data" / args.teacher / f"complete-{args.per_quadrant}").touch()

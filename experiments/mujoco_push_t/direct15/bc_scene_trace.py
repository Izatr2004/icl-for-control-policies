"""Verify reusable visual transforms against an existing full-action-replay RGB trajectory."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np

from bc_data import CAMERA_DATA, training_images
from camera_collect import assert_hidden_target
from delta_control import DeltaXY
from render_turn import camera_turn
from script_demos import ROOT, store

# Native world-space transforms used by MuJoCo's scene builder. Recording only
# the changing visual transforms leaves replayable motor labels separate.
FIELDS=("geom_xpos","geom_xmat","site_xpos","site_xmat","xpos","xmat","xipos","ximat",
        "cam_xpos","cam_xmat","light_xpos","light_xdir","subtree_com")
CACHE=ROOT/"rgb-scene-trace"


def capture(source):
    with np.load(source) as d:
        arrays=dict(d)
    env=DeltaXY()
    try:
        env.unwrapped.quadrants=(int(arrays["quadrant"]),)
        obs,_=env.reset(seed=int(arrays["seed"]))
        state=env.unwrapped.data
        recording={name:[] for name in FIELDS}
        for tick,action in enumerate(arrays["action"]):
            np.testing.assert_allclose(obs,arrays["obs_state"][tick],rtol=1e-6,atol=1e-6)
            np.testing.assert_allclose(env.unwrapped.proprio(),arrays["obs_proprio"][tick],atol=1e-6)
            for name in FIELDS:
                recording[name].append(getattr(state,name).copy())
            obs,_,term,trunc,info=env.step(action)
            if (term or trunc)!=(tick==149):
                raise ValueError("Replay horizon mismatch")
            np.testing.assert_allclose(info["overlap"],arrays["overlap"][tick],atol=1e-6)
        # A scene contains static props and moving links. Store fixed transforms
        # once and use lossless native precision for every moving element.
        compact={}
        for name,values in recording.items():
            x=np.stack(values);fixed=x[0]
            moving=np.any(x!=fixed,axis=(0,2))
            compact[name+"_base"]=fixed
            compact[name+"_indices"]=np.flatnonzero(moving)
            compact[name+"_moving"]=x[:,moving]
        return compact
    finally:
        env.close()


def frames(env,scene):
    state=env.unwrapped.data
    for name in FIELDS:
        getattr(state,name)[:]=scene[name+"_base"]
    images=[]
    fields=[(getattr(state,k),scene[k+"_indices"],scene[k+"_moving"]) for k in FIELDS]
    for t in range(150):
        for target,ids,parts in fields:
            target[ids]=parts[t]
        images.append(env.unwrapped.camera().copy())
    return np.stack(images)



def warm_report(backend):
    return CACHE/"validation"/("warm-"+backend.replace(":","_").replace(" ","_")+".json")


def approved(backend):
    report=warm_report(backend)
    if not report.exists():
        return False
    rows=json.loads(report.read_text())
    return ({int(r["quadrant"]) for r in rows}=={1,2,3,4}
            and all(r["native_mismatch"]==r["replay_mismatch"]==0 for r in rows)
            and sum(r["transform_seconds"] for r in rows)<.8*sum(r["action_replay_seconds"] for r in rows))


def scene_path(source):
    return CACHE/source.parent.name/source.name


def source_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_signature():
    parent=Path(__file__).resolve().parent
    files=(parent/"delta_control.py",parent/"script_demos.py",parent.parent/"env.py",
           parent.parent/"shared_xy"/"control.py")
    return hashlib.sha256(b"".join(p.read_bytes() for p in files)).hexdigest()


def prefetch(train,validation):
    from bc_data import successful
    CACHE.mkdir(exist_ok=True,parents=True)
    with (CACHE/"prefetch.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        signature=source_signature()
        while not (CAMERA_DATA/f"complete-{train}-{validation}").exists():
            waiting=[]
            for split,limit in (("train",train),("validation",validation)):
                counts=successful(split,limit)
                for q,group in enumerate(counts):
                    for rank,p in enumerate(group):
                        if not (CAMERA_DATA/split/p.name).exists():
                            waiting.append((rank,split,q,p))
            waiting.sort()
            available=sum(scene_path(p).exists() for _,_,_,p in waiting)
            if available>=64 or not waiting:
                time.sleep(8)
                continue
            # Prepare some examples just ahead of the hardware worker, which
            # may already be replaying the earliest missing trajectories.
            ordered=waiting[4:]+waiting[:4]
            made=0
            for _,split,_,p in ordered:
                dest=scene_path(p)
                if dest.exists() or (CAMERA_DATA/split/p.name).exists():
                    continue
                trace=capture(p)
                trace["source_sha256"]=source_hash(p)
                trace["simulator_signature"]=signature
                store(dest,trace)
                made+=1
                if made>=12:
                    break
            print("prepared complete physical-action render traces",made,"previously ready",available,flush=True)
            if not made:
                time.sleep(8)


def from_trace(env,source,signature):
    path=scene_path(source)
    if not path.exists():
        return None
    with np.load(path) as d:
        if ("source_sha256" not in d or str(d["source_sha256"])!=source_hash(source)
                or str(d["simulator_signature"])!=signature):
            return None
        trace=dict(d)
    with np.load(source) as d:
        arrays=dict(d)
    env.unwrapped.quadrants=(int(arrays["quadrant"]),)
    obs,_=env.reset(seed=int(arrays["seed"]))
    np.testing.assert_allclose(obs,arrays["obs_state"][0],atol=1e-6,rtol=1e-6)
    arrays["obs_rgb"]=frames(env,trace)
    arrays["rgb_replay_method"]="native visual transforms captured during checked full motor-action replay"
    return arrays


def main():
    backend=os.environ["ICL_BC_RENDERER"]
    reference=None
    for path in sorted((CAMERA_DATA/"validation").glob("*.npz")):
        with np.load(path) as d:
            if str(d["renderer"])==backend:
                reference=path
                break
    if reference is None:
        return
    source=ROOT/"demos"/"validation"/reference.name
    target=CACHE/"validation"/reference.name
    if not target.exists():
        store(target,capture(source))
    with np.load(reference) as d:
        expected=d["obs_rgb"];seed=int(d["seed"]);quadrant=int(d["quadrant"])
    with np.load(target) as d:
        trace=dict(d)
    env=DeltaXY()
    try:
        env.unwrapped.quadrants=(quadrant,);env.reset(seed=seed)
        training_images(env.unwrapped);assert_hidden_target(env)
        with camera_turn():
            start=time.monotonic()
            actual=frames(env,trace)
            elapsed=time.monotonic()-start
        delta=np.abs(actual.astype(np.int16)-expected.astype(np.int16))
        result=dict(backend=backend,source=source.name,frames=150,
                    different_channels=int(np.count_nonzero(delta)),max_channel_difference=int(delta.max()),
                    seconds=float(elapsed))
        print(result,flush=True)
        import json
        (target.parent/(source.stem+"-probe.json")).write_text(json.dumps(result,indent=2))
    finally:
        env.close()


def benchmark(precompute=False,block=1):
    import json
    from script_demos import replay
    backend=os.environ.get("ICL_BC_RENDERER","NVIDIA EGL 00000000:D6:00.0")
    choices={}
    for p in sorted((CAMERA_DATA/"validation").glob("*.npz")):
        with np.load(p) as d:
            if str(d["renderer"])==backend:
                choices.setdefault(int(d["quadrant"]),p)
    out=warm_report(backend)
    rows=json.loads(out.read_text()) if out.exists() else []
    done={r["source"] for r in rows}
    env=None
    try:
        for q,p in choices.items():
            if p.name in done:
                continue
            source=ROOT/"demos"/"validation"/p.name; cache=CACHE/"validation"/p.name
            if not cache.exists():
                store(cache,capture(source))
            if precompute:
                continue
            if env is None:
                env=DeltaXY();training_images(env.unwrapped)
                with camera_turn():
                    env.unwrapped.camera()
            with np.load(p) as d:
                expected=d["obs_rgb"];seed=int(d["seed"])
            with np.load(cache) as d:
                scene=dict(d)
            with camera_turn():
                env.unwrapped.quadrants=(q,);env.reset(seed=seed)
                then=time.monotonic();native=frames(env,scene);native_s=time.monotonic()-then
                then=time.monotonic();original=replay(env,source)["obs_rgb"];original_s=time.monotonic()-then
            row=dict(source=p.name,quadrant=q,backend=backend,frames=150,transform_seconds=native_s,
                     action_replay_seconds=original_s,native_mismatch=int(np.count_nonzero(native!=expected)),
                     replay_mismatch=int(np.count_nonzero(original!=expected)))
            rows.append(row);out.write_text(json.dumps(rows,indent=2));print(row,flush=True)
            block-=1
            if block==0:return
    finally:
        if env is not None:env.close()



if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("verify","precompute","benchmark","prefetch"));p.add_argument("--block",type=int,default=1)
    p.add_argument("--train",type=int,default=256);p.add_argument("--validation",type=int,default=4)
    a=p.parse_args()
    if a.stage=="verify":main()
    elif a.stage=="prefetch":prefetch(a.train,a.validation)
    else:benchmark(a.stage=="precompute",a.block)

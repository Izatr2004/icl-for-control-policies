"""Recover hidden-goal numerical observations for the exact recorded camera trajectories."""
import hashlib
import time

import numpy as np

from camera_collect import DEPLOYMENTS
from camera_eval import load_deployment
from control import SharedXY
from data import HORIZON, ROOT, SPLITS, STATE_DIM, group_path, groups, save_group, student_state
from env import CENTER


def signature(commands):
    return hashlib.sha256(np.asarray(commands, dtype="<f8").tobytes()).hexdigest()


def original_commands(d, slot, source):
    labels = d["action"][slot]
    expected = str(d["exact_action_sha256"][slot]) if "exact_action_sha256" in d else ""
    if "audit_action_f64" in d and np.isfinite(d["audit_action_f64"][slot]).all():
        result = d["audit_action_f64"][slot]
    elif expected and signature(labels) == expected:
        result = labels
    else:
        model, constructor = load_deployment(DEPLOYMENTS[source])
        controller = constructor(model, int(d["seeds"][slot]) + 1)
        try:
            rgb, proprio = d["rgb"][slot], d["proprio"][slot]
            goal = (d["goal_xy"] - CENTER).astype(np.float32) * 5
            result = []
            for image, robot in zip(rgb,proprio):
                command, _, _ = controller.step(dict(rgb=image, proprio=robot, goal=goal))
                result.append(np.asarray(command,dtype=np.float64))
            result = np.stack(result)
        finally:
            controller.close()
    np.testing.assert_array_equal(np.asarray(result,np.float32),labels)
    if expected and expected not in ("None","unknown","") and signature(result) != expected:
        raise ValueError("Recovered controller commands differ from their recorded hash")
    return result


def derive(env, source, split, q, i, src, dst):
    env.unwrapped.quadrants = (q,)
    with np.load(src) as d:
        states = np.empty((3,HORIZON,STATE_DIM),np.float32)
        seeds, goal = d["seeds"], d["goal_xy"]
        observed = d["proprio"]
        overlaps, reached, finished = d["overlap"], d["reached"], d["finished"]
        for slot in range(3):
            acts = original_commands(d,slot,source)
            env.reset(seed=int(seeds[slot]),options={"goal_xy":goal})
            hit = False
            for t,action in enumerate(acts):
                states[slot,t] = student_state(env.unwrapped)
                np.testing.assert_allclose(env.unwrapped.proprio(),observed[slot,t],rtol=1e-6,atol=1e-6)
                _,_,term,trunc,info=env.step(action)
                np.testing.assert_allclose(info["overlap"],overlaps[slot,t],atol=1e-6)
                hit |= info["peak"] >= .90
                if bool(term or trunc) != (t == HORIZON-1):
                    raise RuntimeError("Unexpected replay horizon")
            if hit != reached[slot] or bool(info["success"]) != finished[slot]:
                raise ValueError("Replayed outcomes differ")
        save_group(dst,state=states,action=d["action"],seeds=seeds,goal_xy=goal,quadrant=q,index=i,
                   split=split,teacher=source,checkpoint_sha256=d["checkpoint_sha256"],
                   overlap=overlaps,reached=reached,finished=finished)


def main():
    env=SharedXY(True,"state")
    try:
        while True:
            pending=0
            made=0
            for source in DEPLOYMENTS:
                out=ROOT/"paired-state"/source
                for split in SPLITS:
                    for q,i in groups(split):
                        src=group_path(source,split,q,i)
                        dst=out/split/src.name
                        if dst.exists():
                            continue
                        pending+=1
                        if src.is_file():
                            derive(env,source,split,q,i,src,dst)
                            made+=1
                if all(sum(1 for _ in (out/s).glob("q*.npz")) == len(list(groups(s))) for s in SPLITS):
                    (out/"complete").touch()
            if pending==0:
                return
            if not made:
                time.sleep(10)
    finally:
        env.close()


if __name__=="__main__":
    main()

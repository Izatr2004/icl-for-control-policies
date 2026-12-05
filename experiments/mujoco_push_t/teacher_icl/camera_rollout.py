"""Paired frozen-student rollouts with identical query starts and explicit context controls."""
import argparse
from collections import deque
import ctypes
import json
import os
import sys
from pathlib import Path

from camera_runtime import use_collector_runtime

full_runtime = os.getenv("ICL_CAMERA_OBSERVER_RUNTIME")=="1" or (
    len(sys.argv)>1 and Path(sys.argv[1]).name=="full")
RUNTIME = use_collector_runtime() if full_runtime else None

import numpy as np
import torch

# Use the training environment's torch/transformers and the pinned CPU MuJoCo install.
if (mujoco_packages := Path(".local/mujoco-oc/venv/lib/python3.11/site-packages")).is_dir():
    sys.path.append(str(mujoco_packages.resolve()))

from camera_collect import DEPLOYMENTS, assert_hidden_target, render_capacity, sensor_input, tracker_audit
from camera_eval import load_deployment
from camera_student import (CONDITIONS, HISTORY, atomic_json, errors, load_groups, load_student,
                            partner, pixels, support, support_count)
from control import SharedXY
from data import episode_seed, goal_for


def renderer_bus():
    if os.getenv("LIBGL_ALWAYS_SOFTWARE") == "1":
        return None
    if "MUJOCO_EGL_DEVICE_ID" not in os.environ:
        return "unrecorded"
    ordinal = int(os.environ["MUJOCO_EGL_DEVICE_ID"])
    # The guarded launcher asserts equal EGL and CUDA ordinals for this device.
    cuda = ctypes.CDLL("libcuda.so.1")
    bus = ctypes.create_string_buffer(40)
    if cuda.cuInit(0) or cuda.cuDeviceGetPCIBusId(bus, len(bus), ordinal):
        raise RuntimeError("Could not identify the reserved stock camera renderer")
    return bus.value.decode()


@torch.inference_mode()
def trial(env, student, group, source, split, condition, seed, device):
    # Store no teacher observer in the deployed student process.
    env.unwrapped.quadrants = (group["q"],)
    obs, _ = env.reset(seed=seed, options={"goal_xy":goal_for(split,group["q"],group["index"])})
    assert_hidden_target(env)
    px, pro, act = support(source, support_count(condition))
    def as_tensor(x):
        return torch.as_tensor(x,device=device)
    states = student.encode(as_tensor(px)[None], as_tensor(pro)[None])
    cache = student.icl.cache_context(states, as_tensor(act)[None])
    state_history = deque(maxlen=HISTORY)
    action_history = deque(maxlen=HISTORY)
    peak = 0.
    contact = False
    displacement = 0.
    for tick in range(150):
        if set(obs) != {"rgb", "proprio"}:
            raise ValueError("Visual student observation contains an unexpected field")
        rgb, raw_pro = sensor_input(obs)
        qpro = as_tensor(raw_pro)[None]
        qstate = student.encode(as_tensor(pixels(rgb))[None],qpro)
        if tick == 0:
            for _ in range(HISTORY):
                state_history.append(qstate)
                action_history.append(torch.zeros((1,3),device=device))
        output = student.icl.predict_query(cache,torch.stack(list(state_history),dim=1),
                                           torch.stack(list(action_history),dim=1),qstate)
        action = student.action(output,qpro)
        state_history.append(qstate)
        action_history.append(action)
        obs,_,term,trunc,info = env.step(action[0].cpu().numpy())
        if bool(term or trunc) != (tick == 149):
            raise RuntimeError("Unexpected 15-second episode duration")
        peak = max(peak,float(info["peak"]))
        contact |= bool(info["contact"])
        displacement = max(displacement,float(info["displacement"]))
    return dict(index=group["index"],quadrant=group["q"],seed=seed,condition=condition,
                reached=peak>=.90,finished=bool(info["success"]),peak=peak,final=float(info["overlap"]),
                contacted=contact,max_displacement_m=displacement)


def ceiling(env, teacher, group, split, seed):
    env.unwrapped.goal_visible=True
    env.unwrapped.quadrants=(group["q"],)
    selector, constructor=load_deployment(DEPLOYMENTS[teacher])
    actor=constructor(selector,seed+1)
    try:
        obs,_=env.reset(seed=seed,options={"goal_xy":goal_for(split,group["q"],group["index"])})
        peak=0.
        contact=False
        displacement=0.
        for tick in range(150):
            action,_,_=actor.step(obs)
            obs,_,term,trunc,info=env.step(action)
            assert bool(term or trunc)==(tick==149)
            peak=max(peak,float(info["peak"]))
            contact |= bool(info["contact"])
            displacement=max(displacement,float(info["displacement"]))
        return dict(index=group["index"],quadrant=group["q"],seed=seed,condition="teacher-ceiling",
                    reached=peak>=.90,finished=bool(info["success"]),peak=peak,final=float(info["overlap"]),
                    contacted=contact,max_displacement_m=displacement,**tracker_audit(actor))
    finally:
        actor.close()
        env.unwrapped.goal_visible=False


def paired_changes(rows):
    by_condition={c:{r["seed"]:r for r in rows if r["condition"]==c}
                  for c in (*CONDITIONS,"teacher-ceiling")}
    results={}
    for first,second in (("correct","wrong"),("correct","none"),("correct","one-correct"),
                         ("one-correct","none"),("teacher-ceiling","correct")):
        a,b=by_condition[first],by_condition[second]
        keys=sorted(a.keys() & b.keys())
        if not keys:continue
        first_only=sum(a[s]["finished"] and not b[s]["finished"] for s in keys)
        second_only=sum(b[s]["finished"] and not a[s]["finished"] for s in keys)
        results[first+" minus "+second]=dict(pairs=len(keys),first_only=first_only,second_only=second_only,
              deadline_rate_difference=(first_only-second_only)/len(keys),
              mean_peak_difference=float(np.mean([a[s]["peak"]-b[s]["peak"] for s in keys])))
    return results


def main(args):
    torch.set_num_threads(1)
    student, ck, digest = load_student(args.folder,args.device)
    dataset = load_groups(ck["teacher"],args.split,args.per_quadrant)
    if any(g["teacher_digest"] != ck["teacher_sha256"] for g in dataset):
        raise ValueError("Student source teacher differs from evaluation support teacher")
    path = args.folder/f"{args.split}-{args.per_quadrant}perq-rollouts.json"
    if path.exists():
        report=json.loads(path.read_text())
        if report["checkpoint_sha256"] != digest:
            raise RuntimeError("An existing evaluation uses another student checkpoint")
    else:
        report=dict(checkpoint_sha256=digest,teacher=ck["teacher"],checkpoint_step=ck["step"],
                    split=args.split,per_quadrant=args.per_quadrant,
                    numerical_runtime=RUNTIME,offline=errors(student,dataset,args.device),rows=[])
        atomic_json(path,report)
    seen = {(r["seed"],r["condition"]) for r in report["rows"]}
    conditions=(*CONDITIONS,"teacher-ceiling")
    expected={(episode_seed(args.split,g["q"],g["index"],3),c) for g in dataset for c in conditions}
    if len(seen)!=len(report["rows"]) or not seen.issubset(expected):
        raise ValueError("Unexpected or duplicated held-out rollout")
    maximum = len(expected)
    if seen==expected:
        path.with_suffix(".done").touch()
        return
    full = args.folder.name == "full"
    remaining = max(len(conditions),args.block) if full and args.block else args.block or maximum
    bus = renderer_bus()
    renderer = "stock software EGL" if os.getenv("LIBGL_ALWAYS_SOFTWARE")=="1" else "stock hardware EGL"
    env=SharedXY(True,"camera")
    env.unwrapped.goal_visible=False
    try:
        for group in dataset:
            seed=episode_seed(args.split,group["q"],group["index"],3)
            if all((seed,c) in seen for c in conditions):
                continue
            existing=[r for r in report["rows"] if r["seed"]==seed]
            if full and any((r["renderer"],r["renderer_pci_bus"])!=(renderer,bus) for r in existing):
                continue
            for condition in conditions:
                if (seed,condition) in seen:
                    continue
                source = partner(dataset, group) if condition == "wrong" else group
                with render_capacity():
                    if condition=="teacher-ceiling":
                        row=ceiling(env,ck["teacher"],group,args.split,seed)
                    else:
                        row=trial(env,student,group,source,args.split,condition,seed,args.device)
                row["renderer"]=renderer
                row["renderer_pci_bus"]=bus
                report["rows"].append(row)
                report["by_context"]={}
                for c in conditions:
                    subset=[r for r in report["rows"] if r["condition"]==c]
                    report["by_context"][c]=dict(episodes=len(subset),reached=sum(r["reached"] for r in subset),
                                                 finished=sum(r["finished"] for r in subset))
                report["paired_changes"]=paired_changes(report["rows"])
                atomic_json(path,report)
                print(row,flush=True)
                remaining -= 1
                if len(report["rows"]) == maximum:
                    path.with_suffix(".done").touch()
                if remaining == 0:
                    return
            if full and args.block:
                # Keep all five same-reset conditions on the same reserved card.
                return
    finally:
        env.close()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("split",choices=("validation","test-in","test-q4"))
    p.add_argument("--per-quadrant",type=int,default=2)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--block",type=int,default=0,help="score at most this many unfinished episodes per invocation")
    args=p.parse_args()
    if args.per_quadrant<2:p.error("Need two same-quadrant goals for wrong-goal control")
    main(args)

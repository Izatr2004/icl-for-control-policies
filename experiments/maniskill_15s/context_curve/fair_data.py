"""Collect one-second waypoint clips and independent native query trajectories."""
import argparse
from contextlib import ExitStack
import time

import numpy as np
import torch

from collect import actor, headless_env, hidden_frame, numerical, read_rows, restore, sim_env
from fair_design import (CAMERA_CHECKPOINT, CLIP_TIMES, STATE_15S, N_QUERY, OUT, TICKS, WAYPOINTS, all_groups,
                         curves, data_file, designs, fingerprint, queries, read_design)
from protocol import EPISODES, STEPS, write_json, write_npz


def teacher(source, env):
    if source in STATE_15S:
        from jimmy_15s_teacher import load_frozen
        return load_frozen(env.unwrapped.device, source).act
    if source == "jimmy":
        return actor(source, env)
    from neil_camera_precision import PrecisionActor
    obs, _ = env.reset(seed=45801)
    model = PrecisionActor(env, obs).to(env.unwrapped.device).eval()
    model.load_state_dict(torch.load(CAMERA_CHECKPOINT, map_location=env.unwrapped.device, weights_only=True))
    return model.get_action


def destination(mode, source, g):
    if mode in ("approach", "approach_extra"):
        from approach_data import path
        return path(source, g)
    return data_file("clips", source, g) if mode == "clips" else queries(source, g)


def inputs(mode, g):
    if mode in ("approach", "approach_extra"):
        from approach_data import starts
        return starts(g)
    if mode == "clips":
        with np.load(designs(g)) as d:
            seeds = d["support_seed"]
        return read_design(g, "s_"), seeds
    if mode == "test":
        with np.load(designs(g)) as d:
            seeds = d["query_seed"]
        return read_design(g, "q_"), seeds
    ids = np.arange(EPISODES)
    return read_rows(g, ids), g.seed+ids


def audit_goal_mask(env,visible):
    from mani_skill.utils.structs.pose import Pose
    base=env.unwrapped
    original=base.goal_tee.pose.raw_pose.clone()
    alternate=original.clone()
    alternate[:,1]=-original[:,1]
    first=hidden_frame(env)
    try:
        base.goal_tee.set_pose(Pose.create(alternate))
        base.scene._gpu_apply_all()
        base.scene._gpu_fetch_all()
        other=env.observation(base.get_obs())["rgb"]
        hidden=hidden_frame(env)
        changed=(visible!=other).any(-1).flatten(1).sum(1)
        error=(first.int()-hidden.int()).abs().amax(1)
        if error.max()>1 or changed.float().median()<15:
            raise RuntimeError("Goal-marker counterfactual failed")
    finally:
        base.goal_tee.set_pose(Pose.create(original))
        base.scene._gpu_apply_all()
        base.scene._gpu_fetch_all()
    write_json(OUT/"camera_goal_mask_audit.json",dict(starts=len(changed),
               visible_median_changed_pixels=float(changed.float().median()),
               hidden_max_channel_difference=int(error.max()),intensity_range=255))


@torch.inference_mode()
def collect(source, mode, shard, shards):
    camera = source == "camera"
    teacher_metadata = {}
    if source in STATE_15S:
        from jimmy_15s_teacher import pinned
        teacher_metadata["teacher_sha256"] = pinned(source)["sha256"]
    if mode in ("approach", "approach_extra"):
        from approach_data import CANDIDATES, EXTRA, extra_groups, test_groups
        matched = test_groups() if mode == "approach" else extra_groups()
        episodes = CANDIDATES if mode == "approach" else EXTRA
    else:
        matched = [g for g in all_groups() if mode=="clips" or
                   (g.split in ("id","q4") if mode=="test" else g.split in ("train","val"))]
        episodes = N_QUERY if mode == "test" else EPISODES
    work = [g for j,g in enumerate(matched) if j%shards==shard and not destination(mode, source, g).exists()]
    for n in sorted({(WAYPOINTS*curves(g) if mode=="clips" else episodes) for g in work}):
        subset = [g for g in work if (WAYPOINTS*curves(g) if mode=="clips" else episodes)==n]
        slots = min(len(subset), max(1,(72 if camera or source=="script" else 160)//n))
        with ExitStack() as stack:
            env = sim_env(slots*n,"neil" if camera else "jimmy")
            stack.callback(env.close)
            if source == "script":
                from ocbench_script import FiveSecondPandaStick
                from repair_feedback import ScriptBatch
                cpu = headless_env()
                stack.callback(cpu.close)
                arm = FiveSecondPandaStick(cpu.unwrapped)
            else:
                policy = teacher(source, env)
            for offset in range(0,len(subset),slots):
                then = time.monotonic()
                chosen = subset[offset:offset+slots]
                padded = chosen+[chosen[-1]]*(slots-len(chosen))
                blocks, seed_blocks = zip(*(inputs(mode,g) for g in padded))
                rows = {k:np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
                xy = np.repeat([g.xy for g in padded],n,axis=0)
                seeds = np.concatenate(seed_blocks)
                obs, err = restore(env,rows,xy,camera)
                if camera and mode=="test" and not (OUT/"camera_goal_mask_audit.json").is_file():
                    audit_goal_mask(env,obs["rgb"].clone())
                    obs=env.observation(env.unwrapped.get_obs())
                base = env.unwrapped
                state = numerical(base) if camera else obs
                overlap = base.pseudo_render_intersection()
                seen = torch.zeros(len(xy),device=state.device,dtype=torch.bool)
                if source == "script":
                    driver = ScriptBatch(base,arm,state.cpu().numpy(),seeds)
                ticks = TICKS if mode=="clips" else STEPS
                saved_times = set(CLIP_TIMES if mode=="clips" else range(ticks))
                states, commands, frames, overlaps = [], [], [], []
                for t in range(ticks):
                    if source == "script":
                        action = torch.from_numpy(driver.act(t,state.cpu().numpy(),overlap.cpu().numpy())).to(state.device)
                    else:
                        action = policy(obs)
                    action = action.float().clamp(-1,1)
                    save = mode!="test" and t in saved_times
                    if save:
                        states.append(state.clone())
                        commands.append(action.clone())
                        if camera:
                            frames.append(hidden_frame(env))
                    obs, _, _, truncated, info = env.step(action)
                    state = numerical(base) if camera else obs
                    overlap = base.pseudo_render_intersection()
                    seen |= info["success"]
                    if save:
                        overlaps.append(overlap.clone())
                assert torch.equal(overlap>=base.intersection_thresh,info["success"])
                if ticks == STEPS:
                    assert truncated.all()
                cols = dict(seed=seeds,final_obs=state.cpu().numpy(),reached=seen.cpu().numpy(),
                            finished=info["success"].cpu().numpy(),final_overlap=overlap.cpu().numpy())
                for name, buf in (("obs",states),("action",commands),("overlap",overlaps),("rgb",frames)):
                    if buf:
                        cols[name] = torch.stack(buf,1).cpu().numpy()
                for i,g in enumerate(chosen):
                    sl = slice(i*n,(i+1)*n)
                    write_npz(destination(mode,source,g),**{k:v[sl] for k,v in cols.items()},
                              physical_start_sha256=fingerprint(blocks[i]),backend="physx_cuda",reset_max_error=err,
                              **teacher_metadata)
                print(mode,source,[g.key for g in chosen],round(time.monotonic()-then,1),"s",flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source",choices=("jimmy", *STATE_15S, "camera", "script"))
    p.add_argument("mode",choices=("training","clips","test","approach","approach_extra"))
    p.add_argument("shard",type=int)
    p.add_argument("shards",type=int)
    args = p.parse_args()
    torch.set_num_threads(1)
    collect(args.source,args.mode,args.shard,args.shards)

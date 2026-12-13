"""Paired 15-second closed-loop tests for all twenty nested support prefixes."""
import argparse
import hashlib
import time

import numpy as np
import torch

from collect import hidden_frame, numerical, restore, sim_env
from evaluate import wrong_goals
from fair_design import (STATE_15S, N_QUERY, OUT, WAYPOINTS, all_groups, data_file,
                         fingerprint, read_design)
from fair_train import directory, features, load_model, provenance, student_state
from protocol import STEPS, hidden, write_npz


def trial(source,seed,split,condition,k):
    return OUT/"evaluation"/source/f"seed-{seed}"/split/f"{condition}-{k:02d}.npz"


def conditions():
    return [("matched",k) for k in range(WAYPOINTS+1)]+[("wrong_target",k) for k in (1,10,20)]


@torch.inference_mode()
def encode(model, source, groups):
    encoded,acts = [],[]
    if source in STATE_15S:
        from jimmy_15s_teacher import pinned
        expected_teacher = pinned(source)["sha256"]
    for g in groups:
        with np.load(data_file("clips",source,g)) as clip:
            if source in STATE_15S and str(clip["teacher_sha256"]) != expected_teacher:
                raise ValueError(f"Run B evaluation clip fingerprint mismatch at {g.key}")
            state = torch.as_tensor(student_state(clip["obs"],source=="camera"),device="cuda")
            rgb = torch.as_tensor(clip["rgb"],device="cuda") if source=="camera" else None
            x = features(state,rgb)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                encoded.append(model.state_encoder((x-model.mean)/model.scale))
            acts.append(torch.as_tensor(clip["action"],device="cuda"))
    return torch.stack(encoded),torch.stack(acts)


@torch.inference_mode()
def evaluate(source,seed,shard,shards):
    model=load_model(source,seed)
    metadata=provenance(source, seed)
    if metadata:
        metadata.update(model_sha256=hashlib.sha256((directory(source,seed)/"final.pt").read_bytes()).hexdigest(),
                        inference_gpu=torch.cuda.get_device_name(0),
                        inference_precision="BF16" if torch.cuda.get_device_capability(0)[0]>=8 else "FP32")
    evaluate_model(source, seed, shard, shards, model, metadata, trial, conditions())


@torch.inference_mode()
def evaluate_model(source, seed, shard, shards, model, metadata, output, tasks_to_run):
    """Run the same frozen policy with an explicit destination and set of doses."""
    camera=source=="camera"
    full=[(split,cond,k) for cond,k in tasks_to_run for split in ("id","q4")]
    pending=[task for j,task in enumerate(full) if j%shards==shard and not output(source,seed,*task).exists()]
    if not pending:
        return
    env=sim_env(12*N_QUERY,"neil" if camera else "jimmy")
    try:
        for split in ("id","q4"):
            tasks=[(cond,k) for s,cond,k in pending if s==split]
            if not tasks:
                continue
            gs=[g for g in all_groups() if g.split==split]
            count=len(gs)
            groups_idx=np.repeat(np.arange(count),N_QUERY)
            rows=[read_design(g,"q_") for g in gs]
            rows={key:np.concatenate([r[key] for r in rows]) for key in rows[0]}
            shared_sha=fingerprint(rows)
            seeds=np.concatenate([g.seed+np.arange(N_QUERY) for g in gs])
            xy=np.asarray([g.xy for g in gs],dtype=np.float32)[groups_idx]
            enc,actions=encode(model,source,gs)
            query_group_ids=torch.as_tensor(groups_idx,device="cuda")
            wrong=wrong_goals(gs)
            for cond,k in tasks:
                then=time.monotonic()
                goal_ids=np.arange(count) if cond=="matched" else wrong
                support_ids=torch.as_tensor(goal_ids,device="cuda")
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    unique=model.encoded_context(enc[support_ids,:k].flatten(1,2),actions[support_ids,:k].flatten(1,2))
                    cache=None if unique is None else tuple(tuple(t.index_select(0,query_group_ids) for t in layer) for layer in unique)
                obs, err=restore(env,rows,xy,camera)
                state=numerical(env.unwrapped) if camera else obs
                start=(state[:,24:26]-state[:,21:23]).norm(dim=-1)
                seen=torch.zeros(len(seeds),device="cuda",dtype=torch.bool)
                for _ in range(STEPS):
                    if camera:
                        q=features(numerical(env.unwrapped)[:,:21],hidden_frame(env))
                    else:
                        q=hidden(obs)
                    with torch.autocast("cuda",dtype=torch.bfloat16):
                        command=model.online(cache,q)
                    obs,_,_,truncated,info=env.step(command)
                    seen |= info["success"]
                state=numerical(env.unwrapped)
                finish=(state[:,24:26]-state[:,21:23]).norm(dim=-1)
                overlap=env.unwrapped.pseudo_render_intersection()
                assert truncated.all() and torch.equal(overlap>=env.unwrapped.intersection_thresh,info["success"])
                write_npz(output(source,seed,split,cond,k),goal_index=groups_idx,goal_xy=xy,query_seed=seeds,
                          support_goal_index=goal_ids[groups_idx],support_waypoints=np.arange(k),
                          query_state_sha256=shared_sha,reset_max_error=err,start_m=start.cpu().numpy(),
                          finish_m=finish.cpu().numpy(),reached=seen.cpu().numpy(),
                          finished=info["success"].cpu().numpy(),final_overlap=overlap.cpu().numpy(),
                          final_xy=state[:,24:26].cpu().numpy(), **metadata)
                print(split,cond,k,int(seen.sum()),int(info["success"].sum()),round(time.monotonic()-then,1),"s",flush=True)
    finally:
        env.close()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("source")
    p.add_argument("seed",type=int)
    p.add_argument("shard",type=int)
    p.add_argument("shards",type=int)
    args=p.parse_args()
    torch.set_num_threads(1)
    evaluate(args.source,args.seed,args.shard,args.shards)

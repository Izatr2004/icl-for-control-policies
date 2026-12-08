"""Closed-loop 0..20 demonstration test. Save per-start data for paired effects."""
import argparse
import time

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch

from collect import hidden_frame, numerical, read_rows, restore, sim_env
from model_training import Bank, endpoint_path, load_student
from protocol import DOSES, EPISODES, QUERY_STARTS, ROOT, STEPS, group_file, groups, hidden, write_npz


def wrong_goals(gs):
    xy=np.array([g.xy for g in gs])
    ids=np.empty(len(gs),dtype=int)
    for q in set(g.quadrant for g in gs):
        idx=np.array([i for i,g in enumerate(gs) if g.quadrant==q])
        d=np.linalg.norm(xy[idx,None]-xy[None,idx],axis=-1)
        np.fill_diagonal(d,-1e3)
        i,j=linear_sum_assignment(-d)
        ids[idx[i]]=idx[j]
    assert np.all(ids!=np.arange(len(gs))) and len(np.unique(ids))==len(gs)
    return ids


def trial_file(src,seed,split,k,cond):
    return ROOT/"evaluation"/"native-fp32"/src/f"seed-{seed}"/split/f"{cond}-{k:02d}.npz"


@torch.inference_mode()
def evaluate(src,seed,part,parts):
    model=load_student(src,seed)
    n=12*QUERY_STARTS
    cam=src=="neil"
    baseline=None
    if seed==11 and not cam:
        from pusht_state_bc import load_policy
        baseline=load_policy(endpoint_path(src),"cuda")
    env=sim_env(n,src)
    tasks=[(split,k,cond) for split in ("id","q4") for k in DOSES
           for cond in (("correct","wrong") if k else ("none",))]
    try:
        for split in ("id","q4"):
            def endpoint_required(k,c):
                return baseline is not None and k in (1,4,8,12,16,20) and c=="correct"
            pending=[(k,c) for idx,(s,k,c) in enumerate(tasks) if s==split and idx%parts==part and
                     (not trial_file(src,seed,split,k,c).exists() or
                      (endpoint_required(k,c) and not (ROOT/"endpoint"/src/split/f"k{k:02d}.npz").exists()))]
            if not pending:
                continue
            bank=Bank(src,split)
            gs=bank.groups
            context_states=bank.demo_states
            if cam:
                # Every held-out goal has 24 episodes, shared between query
                # starts and budgets. Each distinct camera observation needs
                # just one pass through the frozen visual encoder.
                shape=context_states.shape
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    chunks=[model.state_encoder((x-model.mean)/model.scale) for x in
                            context_states.reshape(-1,shape[-1]).split(512)]
                context_states=torch.cat(chunks).reshape(*shape[:-1],-1)
            if len(gs)*QUERY_STARTS!=n:
                raise ValueError("Unexpected test size")
            gids=np.repeat(np.arange(len(gs)),QUERY_STARTS)
            wrong=wrong_goals(gs)
            xy=np.asarray([g.xy for g in gs],dtype=np.float32)[gids]
            epochs=np.arange(EPISODES,EPISODES+QUERY_STARTS)
            row_list=[read_rows(g,epochs) for g in gs]
            rows={k:np.concatenate([r[k] for r in row_list]) for k in row_list[0]}
            seeds=np.concatenate([g.seed+epochs for g in gs])
            order=np.stack([np.random.default_rng(int(s)+405380).permutation(EPISODES) for s in seeds])
            query_times=np.rint(np.linspace(0,STEPS-1,12)).astype(int)
            query_states,query_actions=[],[]
            endpoints=[]
            for g in gs:
                with np.load(group_file(src,g)) as d:
                    endpoints.append(d["obs"][:EPISODES,-1,24:26])
                    f=d["obs"][EPISODES:][:,query_times]
                    if cam:
                        f=np.concatenate((f[:,:,:21],d["rgb"][EPISODES:][:,query_times].astype(np.float32)/255),axis=-1)
                    else:
                        f=hidden(f)
                    query_states.append(f)
                    query_actions.append(d["action"][EPISODES:][:,query_times])
            offline_q=torch.from_numpy(np.concatenate(query_states)).cuda()
            offline_a=torch.from_numpy(np.concatenate(query_actions)).cuda()
            for k,cond in pending:
                then=time.monotonic()
                support_g=wrong[gids] if cond=="wrong" else gids
                select=(torch.as_tensor(support_g[:,None],device="cuda"),torch.as_tensor(order[:,:k],device="cuda"))
                s=context_states[select].flatten(1,2)
                a=bank.demo_actions[select].flatten(1,2)
                obs,error=restore(env,rows,xy,cam)
                state=numerical(env.unwrapped) if cam else obs
                d_start=(state[:,24:26]-state[:,21:23]).norm(dim=-1)
                ever=torch.zeros(n,dtype=torch.bool,device="cuda")
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    cache=model.encoded_context(s,a) if cam else model.context(s,a)
                    pred=torch.stack([model.online(cache,x) for x in offline_q.unbind(1)],1)
                    action_mse=(pred-offline_a).square().mean((1,2))
                    for t in range(STEPS):
                        with torch.autocast("cuda",enabled=False):
                            if cam:
                                state=numerical(env.unwrapped)
                                q=Bank.features(state[:,:21],hidden_frame(env))
                            else:
                                q=hidden(obs)
                        command=model.online(cache,q)
                        # The robot and overlap calculation use native FP32.
                        # Keep only the frozen transformer under BF16 autocast.
                        with torch.autocast("cuda",enabled=False):
                            obs,_,_,truncated,info=env.step(command)
                        ever|=info["success"]
                assert truncated.all()
                final=numerical(env.unwrapped)
                d_end=(final[:,24:26]-final[:,21:23]).norm(dim=-1)
                overlap=env.unwrapped.pseudo_render_intersection()
                assert torch.equal(overlap>=env.unwrapped.intersection_thresh,info["success"])
                path=trial_file(src,seed,split,k,cond)
                write_npz(path,goal_index=gids,goal_xy=xy,query_seed=seeds,support_goal_index=support_g,
                    support_episode_order=order[:,:k],start_m=d_start.cpu().numpy(),finish_m=d_end.cpu().numpy(),
                    reached=ever.cpu().numpy(),finished=info["success"].cpu().numpy(),overlap=overlap.cpu().numpy(),
                    action_mse=action_mse.cpu().numpy(),
                    reset_max_abs_error=error,final_xy=final[:,24:26].cpu().numpy(),
                    simulator_precision="native-fp32")
                num_finished=int(info["success"].sum())
                if endpoint_required(k,cond):
                    ends=np.stack(endpoints)[support_g[:,None],order[:,:k]]
                    goal=torch.from_numpy(np.median(ends,axis=1)).cuda()
                    obs,_=restore(env,rows,xy)
                    seen=torch.zeros(n,dtype=torch.bool,device="cuda")
                    for _ in range(STEPS):
                        obs,_,_,truncated,info=env.step(baseline.act(torch.cat((hidden(obs),goal),dim=1)))
                        seen|=info["success"]
                    assert truncated.all()
                    write_npz(ROOT/"endpoint"/src/split/f"k{k:02d}.npz",goal_index=gids,query_seed=seeds,
                        inferred_xy=goal.cpu().numpy(),finish_m=(obs[:,24:26]-obs[:,21:23]).norm(dim=-1).cpu().numpy(),
                        reached=seen.cpu().numpy(),finished=info["success"].cpu().numpy())
                print(split,k,cond,"finished",num_finished,"seconds",round(time.monotonic()-then,1),flush=True)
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

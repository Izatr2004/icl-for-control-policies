"""Train and validate direct motor transformers using only the ManiSkill script trajectories."""
import argparse
from collections import deque
import math
import json
import hashlib
import time
import numpy as np
import torch
from torch.nn import functional as F
from collect import restore, sim_env
from model_training import save_weights
from protocol import EPISODES, STEPS, TIMES, groups, group_file, hidden, write_json, write_npz
from repair_eval import Cohort
from repair_policy import CHUNK, FUTURE, LAGS, MotorTransformer, describe
from repair_schedule import REPAIR

BUDGETS = (650, 2200, 5000, 9000)
MODES = ("direct", "chunk3", "inverse")


def device_array(a):
    return torch.as_tensor(a, device="cuda")


class ScriptData:
    def __init__(self, split, with_training=False, native=False, *, group_list=None, archive=None, per_goal=None):
        fresh = split in ("fresh-id","fresh-q4")
        if fresh:
            from repair_confirmation import SUPPORT, fresh_groups, path as fresh_path
        bank_size = SUPPORT if fresh else EPISODES
        data = [g for g in (fresh_groups() if fresh else groups()) if g.split == split]
        if group_list is not None:
            data,bank_size=group_list,per_goal
        self.per_goal=bank_size
        x, y, tokens, finished = [], [], [], []
        for g in data:
            path = REPAIR/"gpu-feedback"/"data"/(g.key+".npz") if native else group_file("script",g)
            if fresh:
                path = fresh_path("data",g)
            if archive is not None:
                path=archive(g)
            with np.load(path) as d:
                np.testing.assert_array_equal(d["seed"][:bank_size],g.seed+np.arange(bank_size))
                obs = hidden(d["obs"][:bank_size])
                actions = d["action"][:bank_size]
                tokens.append(describe(device_array(obs[:, TIMES]), device_array(actions[:,TIMES])))
                if with_training:
                    x.append(np.concatenate((obs, hidden(d["final_obs"][:bank_size,None])), axis=1))
                    y.append(actions)
                    finished.append(d["overlap"][:bank_size,-1]>=.9)
        self.tokens = torch.stack(tokens)
        if with_training:
            self.x = device_array(np.concatenate(x))
            self.y = device_array(np.concatenate(y))
            self.success = device_array(np.concatenate(finished))
            self.active = torch.where((self.y.norm(dim=-1)>.15).flatten())[0]
            self.episodes = len(self.x)

    def prompts(self, episode_ids, k):
        ids = torch.arange(self.per_goal,device="cuda")[None]
        excluded = ids == (episode_ids % self.per_goal)[:,None]
        order = torch.rand(excluded.shape,device="cuda").masked_fill(excluded, 2.).argsort(-1)[:,:min(k,self.per_goal-1)]
        return self.tokens[(episode_ids // self.per_goal)[:,None],order]

    def infer_training_anchors(self, model):
        ids = torch.arange(self.episodes, device="cuda")
        anchors = []
        with torch.inference_mode():
            # Vary the support bank for each query episode. All its own frames are excluded.
            for k in (0,1,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20):
                for _ in range(2):
                    anchors.append(torch.cat([model.context(self.prompts(i,k)) for i in ids.split(256)]))
        self.anchors = torch.stack(anchors).clone()

    def batch(self, n):
        n_active = 3*n//4
        idx = torch.cat((self.active[torch.randint(len(self.active),(n_active,),device="cuda")],
                         torch.randint(self.episodes*STEPS,(n-n_active,),device="cuda")))
        ep, t = idx // STEPS, idx % STEPS
        lag = device_array(LAGS)
        h = self.x[ep[:,None], (t[:,None]-lag).clamp_min(0)]
        # Demonstrate both moving and paused starts to the re-planning motor.
        h = torch.where((torch.rand(n,1,1,device="cuda")<.15), h[:,-1:], h)
        y = self.y[ep[:,None],(t[:,None]+torch.arange(CHUNK,device="cuda")).clamp_max(STEPS-1)]
        poses = self.x[ep[:,None],(t[:,None]+device_array(FUTURE)).clamp_max(STEPS),14:17]
        goal = self.anchors[torch.randint(len(self.anchors),(n,),device="cuda"), ep]
        return h, goal, y, poses


def fit_context(model, train):
    opt = torch.optim.AdamW(model.context.parameters(), lr=.0005, weight_decay=.001, fused=True)
    success = torch.where(train.success)[0]
    ks = (0,1,2,4,8,12,16,20)
    for i in range(480):
        ep = success[torch.randint(len(success),(96,),device="cuda")]
        pred = model.context(train.prompts(ep, ks[i%len(ks)]))
        # The target is the achieved final T position in a separate successful query demonstration.
        loss = F.smooth_l1_loss(pred/.035, train.x[ep,-1,21:23]/.035, beta=.15)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    model.context.requires_grad_(False)


def make_prompts(model, data, cohort, conditions):
    result = []
    for k, cond, _ in conditions:
        goals = cohort.wrong[cohort.gid] if cond == "wrong" else cohort.gid
        tokens = data.tokens[device_array(goals)[:,None],device_array(cohort.order[:,:k])]
        result.append(model.context(tokens))
    return torch.cat(result)


@torch.inference_mode()
def rollout(model, env, cohort, data, conditions, *, runner=None):
    model.eval()
    n = cohort.n
    copies = len(conditions)
    observation, reset_error = restore(env, {k: np.concatenate([v]*copies) for k,v in cohort.rows.items()},
                                      np.tile(cohort.xy,(copies,1)))
    inferred = make_prompts(model,data,cohort,conditions)
    execute = runner(model,inferred,conditions,n) if runner is not None else None
    start = observation[:,24:26].clone()
    # Only the evaluator reads goal positions, overlap, and the success flag.
    actual = observation[:,21:23].clone()
    hist = deque([hidden(observation)]*(max(LAGS)+1),maxlen=max(LAGS)+1)
    use_inverse = device_array(np.repeat([mode=="inverse" for _,_,mode in conditions],n))[:,None]
    use_chunks = device_array(np.repeat([mode=="chunk3" for _,_,mode in conditions],n))[:,None]
    has_inverse, has_chunks = any(c[-1]=="inverse" for c in conditions), any(c[-1]=="chunk3" for c in conditions)
    peak = torch.zeros(len(start),device="cuda")
    moved = torch.zeros_like(peak)
    for t in range(STEPS):
        x = hidden(observation)
        hist.append(x)
        if execute is not None:
            action=execute(torch.stack([hist[-1-lag] for lag in LAGS],dim=1))
        elif t%3 == 0 or any(mode!="chunk3" for _,_,mode in conditions):
            h = torch.stack([hist[-1-lag] for lag in LAGS],dim=1)
            scores, paths, cmds = model.heads(h, inferred)
            idx = torch.arange(len(x),device="cuda")
            best = scores.argmax(-1)
            cmds = cmds[idx,best].clamp(-1,1)
            action = cmds[:,0]
            if has_inverse:
                inv = model.inverse_action(x, paths[idx,best,0]).clamp(-1,1)
                action = torch.where(use_inverse, inv, action)
            if has_chunks and t%3 == 0:
                pending = cmds
        if has_chunks:
            action = torch.where(use_chunks, pending[:,t%3], action)
        observation,_,_,truncated,info = env.step(action)
        overlap = env.unwrapped.pseudo_render_intersection()
        peak = torch.maximum(peak, overlap)
        moved = torch.maximum(moved, (observation[:,24:26]-start).norm(dim=-1))
    assert truncated.all() and torch.equal(overlap>=.9, info["success"])
    scalar = {"finish_cm": (observation[:,24:26]-actual).norm(dim=-1)*100,
              "start_cm": (start-actual).norm(dim=-1)*100, "goal_error_cm": (inferred-actual).norm(dim=-1)*100,
              "overlap": overlap, "peak": peak, "finished": info["success"], "reached": peak>=.9,
              "moved_cm": moved*100}
    raw = {key: val.cpu().numpy() for key,val in scalar.items()}
    rows = []
    for i,(k,cond,mode) in enumerate(conditions):
        g = cohort.wrong[cohort.gid] if cond=="wrong" else cohort.gid
        detail = {key:v[i*n:(i+1)*n] for key,v in raw.items()}
        detail.update(query_seed=cohort.seeds,goal_index=cohort.gid, support_goal_index=g,
                      support_episode_order=cohort.order[:,:k], inferred_goal=inferred[i*n:(i+1)*n].cpu().numpy())
        summary = {key:float(detail[key].mean()) for key in ("start_cm","finish_cm","overlap","peak","goal_error_cm","moved_cm")}
        summary.update(demos=k, condition=cond, mode=mode, n=n, finished=int(detail["finished"].sum()),
                       reached=int(detail["reached"].sum()), reset_error=reset_error)
        rows.append((detail,summary))
    return rows


def run_dir(variant, seed):
    return REPAIR/variant/f"seed-{seed}"


def train(variant, seed):
    if variant not in ("chunk","native"):
        raise ValueError(variant)
    out = run_dir(variant,seed)
    out.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(seed)
    training = ScriptData("train",True,native=variant=="native")
    model = MotorTransformer().cuda()
    trainable = [p for name,p in model.named_parameters() if not name.startswith("context.")]
    opt = torch.optim.AdamW(trainable,lr=.0005,weight_decay=.001,fused=True)
    history, best, first = [], (-1,-1,-1.,-1.), 1
    resume = out/"resume.pt"
    anchor_rng = None
    if resume.exists():
        saved = torch.load(resume,weights_only=False,map_location="cuda")
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["opt"])
        history,best,first = saved["history"],tuple(saved["best"]),saved["step"]+1
        anchor_rng = saved.get("anchor_rng")
        if first > max(BUDGETS) and (out/"best.pt").exists():
            return
    else:
        fit_context(model,training)
    model.context.requires_grad_(False)
    model.context.eval()
    if anchor_rng is not None:
        torch.cuda.set_rng_state(anchor_rng.cpu())
    anchor_rng = torch.cuda.get_rng_state()
    training.infer_training_anchors(model)
    validation = ScriptData("val")
    cohort = Cohort("val")
    conditions = [(16,"correct",m) for m in MODES]
    env = sim_env(cohort.n*len(conditions),"script")
    if resume.exists():
        torch.cuda.set_rng_state(saved["rng"].cpu())
    start = time.monotonic()
    write_json(out/"protocol.json",dict(source="direct script only", seed=seed, budgets=BUDGETS,
            train_goals=60,train_episodes=training.episodes,training_backend="physx_cuda" if variant=="native" else "physx_cpu", teacher_actions="native seven joint deltas",
            history_lags=LAGS, auxiliary_tip_horizons=FUTURE, joint_action_chunk=CHUNK, action_modes=MODES,
            active_sampling="75% sampled from frames with action norm >0.15; 25% uniform",
            checkpoint_selection="15-second validation finishes, reaches, mean peak overlap, negative mean final distance",
            validation_starts=cohort.n,validation_demos=16, support_counts=list(range(21))))
    try:
        for step in range(first,BUDGETS[-1]+1):
            for g in opt.param_groups:
                g["lr"]=.00012+.00040*(1+math.cos(math.pi*step/BUDGETS[-1]))/2
            loss = model.loss(*training.batch(320))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable,3.)
            opt.step()
            if step in BUDGETS:
                scores=[v for _,v in rollout(model,env,cohort,validation,conditions)]
                for row in scores:
                    row["step"]=step
                    score=(row["finished"], row["reached"],row["peak"],-row["finish_cm"])
                    if score>best:
                        best=score
                        save_weights(out/"best.pt",dict(model=model.state_dict(),selection=row,seed=seed,variant=variant))
                history.extend(scores)
                write_json(out/"validation.json",history)
                print("validation",[(s["mode"],s["finished"],s["reached"],round(s["finish_cm"],2)) for s in scores],flush=True)
                model.train()
                model.context.eval()
            if step%250==0 or step in BUDGETS:
                save_weights(resume,dict(model=model.state_dict(),opt=opt.state_dict(),rng=torch.cuda.get_rng_state(),anchor_rng=anchor_rng,
                                         step=step,history=history,best=best))
                print("step",step,"loss",round(loss.item(),4),"seconds",round(time.monotonic()-start,1),flush=True)
    finally:
        env.close()


@torch.inference_mode()
def test(variant, seed, splits=("id","q4")):
    out=run_dir(variant,seed)
    rows=json.loads((out/"validation.json").read_text())
    if max(r["step"] for r in rows)!=max(BUDGETS):
        raise ValueError("Held-out evaluation requires completed training and validation")
    ck=torch.load(out/"best.pt",map_location="cuda",weights_only=True)
    if ck["selection"]!=max(rows,key=lambda r:(r["finished"],r["reached"],r["peak"],-r["finish_cm"])):
        raise ValueError("Held-out checkpoint differs from the validation selection")
    manifest=out/"test"/"selection.json"
    signature={"weights_sha256":hashlib.sha256((out/"best.pt").read_bytes()).hexdigest(),"selection":ck["selection"]}
    if manifest.exists() and json.loads(manifest.read_text())!=signature:
        raise ValueError("Completed trial directory belongs to different weights")
    write_json(manifest,signature)
    model=MotorTransformer().cuda().eval()
    model.load_state_dict(ck["model"])
    mode=ck["selection"]["mode"]
    for split in splits:
        cohort,data=Cohort(split),ScriptData(split)
        env=sim_env(cohort.n,"script")
        directory=out/"test"/split
        directory.mkdir(parents=True,exist_ok=True)
        try:
            for k in (0, 20, 1, *range(2,20)):
                for cond in (("correct","wrong") if k else ("none",)):
                    prefix=directory/f"{cond}-{k:02d}"
                    if prefix.with_suffix(".json").exists() and prefix.with_suffix(".npz").exists():
                        continue
                    detail,summary=rollout(model,env,cohort,data,[(k,cond,mode)])[0]
                    write_npz(prefix.with_suffix(".npz"),**detail)
                    write_json(prefix.with_suffix(".json"),summary)
                    print(split,cond,k,summary["finished"],"/",summary["n"],flush=True)
        finally:
            env.close()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("train","test"))
    p.add_argument("variant")
    p.add_argument("seed",type=int)
    args=p.parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    (train if args.stage=="train" else test)(args.variant,args.seed)

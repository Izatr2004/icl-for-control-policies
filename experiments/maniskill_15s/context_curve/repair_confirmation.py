"""A prospective replication on independent, previously unused target locations."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from protocol import Group, STEPS, write_npz, write_json
from repair_schedule import REPAIR

BASE = REPAIR/"confirmation"
SUPPORT, STARTS = 20, 8


def fresh_groups():
    from pusht_vargoal import AXIS_GAP, GOAL_HALF, QUAD_ORIGIN, _QUAD_SIGNS
    result=[]
    for part,split in enumerate(("fresh-id","fresh-q4")):
        rng=np.random.default_rng(9436812+part)
        for i in range(12):
            q=i%3+1 if part==0 else 4
            xy=np.array(QUAD_ORIGIN)+np.array(_QUAD_SIGNS[q])*rng.uniform(AXIS_GAP,GOAL_HALF)
            result.append(Group(split,i,q,tuple(xy.tolist()),37900000+part*100000+i*100))
    return result


def path(kind,g):
    return BASE/kind/(g.key+".npz")


def register():
    spec=dict(goals=[g.__dict__ for g in fresh_groups()],support_slots=list(range(SUPPORT)),
              query_slots=list(range(SUPPORT,SUPPORT+STARTS)),horizon_steps=STEPS,
              support_source="live GPU script, all attempts",conditions=["empty","1 correct","1 wrong","20 correct","20 wrong"],
              primary="correct-minus-wrong 15-second finish rate at 20 demonstrations, paired by seed, target and start",
              selection="Choose the repaired training backend with the greatest total validation finishes across all three independently selected seeds. Break ties by validation reaches and mean overlap. Use all three weights.")
    target=BASE/"protocol.json"
    if target.exists() and json.loads(target.read_text())!=json.loads(json.dumps(spec)):
        raise RuntimeError("Fresh confirmation protocol changed")
    write_json(target,spec)


@torch.inference_mode()
def collect(shard):
    register()
    chosen=[g for i,g in enumerate(fresh_groups()) if i%2==shard and not path("data",g).exists()]
    collect_groups(chosen, SUPPORT+STARTS, path)


@torch.inference_mode()
def collect_groups(chosen, size, destination, batch_groups=2):
    from collect import headless_env,sim_env
    from ocbench_script import FiveSecondPandaStick
    from repair_feedback import record
    if not chosen:
        return
    env=sim_env(batch_groups*size,"script")
    cpu=None
    try:
        cpu=headless_env()
        arm=FiveSecondPandaStick(cpu.unwrapped)
        for offset in range(0,len(chosen),batch_groups):
            selected=chosen[offset:offset+batch_groups]
            slots=selected+[selected[-1]]*(batch_groups-len(selected))
            contexts=[]
            for g in slots:
                f=destination("starts",g)
                if not f.exists():
                    poses=[]
                    for j in range(size):
                        ob,_=cpu.reset(seed=g.seed+j, options={"goal_xy":g.xy})
                        row={"obs":ob[0].numpy().copy()}
                        for kind,objects in cpu.unwrapped.get_state_dict().items():
                            for name,state in objects.items():
                                row[f"{kind}/{name}"]=state[0].numpy().copy()
                        poses.append(row)
                    write_npz(f,**{key:np.stack([r[key] for r in poses]) for key in poses[0]})
                with np.load(f) as d:
                    contexts.append({key:d[key] for key in d})
            xy=np.repeat([g.xy for g in slots],size,axis=0)
            seeds=np.concatenate([g.seed+np.arange(size) for g in slots])
            x,a,o,final=record(env,arm,contexts,xy,seeds)
            for j,g in enumerate(selected):
                ids=slice(j*size,(j+1)*size)
                write_npz(destination("data",g),obs=x[ids],action=a[ids],overlap=o[ids],seed=seeds[ids],final_obs=final[ids])
                print(g.key,"collected",size,flush=True)
    finally:
        env.close()
        if cpu is not None:
            cpu.close()


def select():
    from repair_train import BUDGETS,run_dir
    scores={}
    for variant in ("chunk","native"):
        per_seed=[]
        for seed in (11,29,47):
            directory=run_dir(variant,seed)
            rows=json.loads((directory/"validation.json").read_text())
            if max(r["step"] for r in rows)!=max(BUDGETS):
                raise RuntimeError(f"{directory} has unfinished validation")
            key=lambda r:(r["finished"],r["reached"],r["peak"],-r["finish_cm"])
            best=max(rows,key=key)
            file=directory/"best.pt"
            ck=torch.load(file,map_location="cpu",weights_only=True)
            if ck["selection"]!=best:
                raise RuntimeError("Validation selection and checkpoint differ")
            per_seed.append(dict(seed=seed,validation=best,weights=str(file),sha256=hashlib.sha256(file.read_bytes()).hexdigest()))
        scores[variant]=per_seed
    def score(v):
        return tuple(sum(s["validation"][k] for s in scores[v]) for k in ("finished","reached","peak"))
    result=dict(selected=max(scores,key=score),candidates=scores)
    target=BASE/"selection.json"
    if target.exists() and json.loads(target.read_text())!=result:
        raise RuntimeError("Previously frozen confirmation selection changed")
    write_json(target,result)


@torch.inference_mode()
def test(seed):
    from collect import sim_env
    from repair_eval import Cohort
    from repair_policy import MotorTransformer
    from repair_train import ScriptData,rollout
    spec=json.loads((BASE/"selection.json").read_text())
    sel=next(s for s in spec["candidates"][spec["selected"]] if s["seed"]==seed)
    weights=Path(sel["weights"])
    if hashlib.sha256(weights.read_bytes()).hexdigest()!=sel["sha256"]:
        raise ValueError("Frozen weights changed")
    model=MotorTransformer().cuda().eval()
    model.load_state_dict(torch.load(weights,map_location="cuda",weights_only=True)["model"])
    mode=sel["validation"]["mode"]
    for split in ("fresh-id","fresh-q4"):
        cohort,data=Cohort(split),ScriptData(split)
        env=sim_env(cohort.n,"script")
        try:
            for k,c in ((0,"none"),(1,"correct"),(1,"wrong"),(20,"correct"),(20,"wrong")):
                dest=BASE/"test"/f"seed-{seed}"/split/f"{c}-{k:02d}"
                if dest.with_suffix(".json").exists() and dest.with_suffix(".npz").exists():
                    continue
                detail,metrics=rollout(model,env,cohort,data,[(k,c,mode)])[0]
                write_npz(dest.with_suffix(".npz"),**detail)
                write_json(dest.with_suffix(".json"),metrics)
        finally:
            env.close()


if __name__=="__main__":
    torch.set_num_threads(1)
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("register","collect","select","test"))
    p.add_argument("index",type=int,nargs="?")
    args=p.parse_args()
    if args.stage=="collect":
        collect(args.index)
    elif args.stage=="test":
        test(args.index)
    else:
        (register if args.stage=="register" else select)()

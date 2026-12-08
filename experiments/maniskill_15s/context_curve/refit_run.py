"""Run the second direct-script ManiSkill experiment through one bounded scheduler."""
import argparse
import hashlib
import json
import numpy as np
from protocol import Group, ROOT, STEPS, groups, write_json

OUT = ROOT/"direct-script-refit"
SEEDS = (11,29,47)
SUPPORT, QUERIES = 20,8
EXTRA_EPISODES = 12
DOSES = (0,1,5,10,20)


def bank_path(kind, group):
    return OUT/kind/(group.key+".npz")


def study_groups(split):
    from pusht_vargoal import AXIS_GAP,GOAL_HALF,QUAD_ORIGIN,_QUAD_SIGNS
    splits=("extra","new-id","new-q4")
    j=splits.index(split)
    n=120 if split=="extra" else 24
    rng=np.random.default_rng(16251009+31*j)
    result=[]
    for i in range(n):
        q=4 if split=="new-q4" else (i%3+1)
        xy=np.array(QUAD_ORIGIN)+np.array(_QUAD_SIGNS[q])*rng.uniform(AXIS_GAP,GOAL_HALF)
        result.append(Group(split,i,q,tuple(xy.tolist()),52100000+200000*j+100*i))
    return result


def old_file(seed):
    from repair_schedule import REPAIR
    old=json.loads((REPAIR/"confirmation"/"selection.json").read_text())
    row=next(s for s in old["candidates"][old["selected"]] if s["seed"]==seed)
    from pathlib import Path
    path=Path(row["weights"])
    if hashlib.sha256(path.read_bytes()).hexdigest()!=row["sha256"]:
        raise ValueError("Original frozen checkpoint changed")
    return path


def register():
    from repair_confirmation import fresh_groups
    primary=study_groups("new-id")+study_groups("new-q4")
    train=study_groups("extra")
    other=groups()+fresh_groups()
    sets=[{tuple(g.xy) for g in gs} for gs in (primary,train,other)]
    assert len(sets[0])==48 and len(sets[1])==120
    assert sets[0].isdisjoint(sets[1]|sets[2]) and sets[1].isdisjoint(sets[2])
    spec=dict(seeds=SEEDS,extra_goals=[g.__dict__ for g in train],test_goals=[g.__dict__ for g in primary],
        native_joint_actions=7,steps=STEPS,hz=20,training="Only numeric states and commands from independent scripted trajectories. Original 60 training goals plus 120 new Q1-Q3 goals.",
        controls="Both models face the same 20 supports and eight distinct query starts at every new goal. Wrong goals stay in the quadrant.",
        selection="Per seed, choose the refit checkpoint and execution mode on closed-loop Q1-Q3 validation by finishes, reaches, mean peak overlap and negative mean final distance. Freeze before test.",
        primary="20 correct: paired change in 15-second finish rate versus the previous frozen model. Report Q1-Q3 and Q4 separately.",
        context_counts=DOSES,wrong_counts=DOSES[1:],old_weights={str(s):hashlib.sha256(old_file(s).read_bytes()).hexdigest() for s in SEEDS})
    p=OUT/"protocol.json"
    if p.exists() and json.loads(p.read_text())!=json.loads(json.dumps(spec)):
        raise ValueError("Registered protocol changed")
    write_json(p,spec)


def collect(split,shard):
    from repair_confirmation import collect_groups
    gs=study_groups(split)
    size=EXTRA_EPISODES if split=="extra" else SUPPORT+QUERIES
    chosen=[g for g in gs if g.index%2==shard and not bank_path("data",g).exists()]
    collect_groups(chosen,size,bank_path,batch_groups=6 if split=="extra" else 2)


def plan():
    jobs=[]
    def add(name,deps,entry,*args,gpu=True):
        jobs.append((name,gpu,deps,[entry,*map(str,args)]))
    # Prioritize starting the retraining with the existing demonstrations.
    for s in SEEDS:
        add(f"motor-a-{s}",[], "refit_train","base",s)
    extra=[]
    for i in range(2):
        name=f"gather-extra-{i}"
        add(name,[],"refit_run","collect","extra",i)
        extra.append(name)
    for s in SEEDS:
        add(f"motor-b-{s}",extra+[f"motor-a-{s}"],"refit_train","expanded",s)
    fresh={}
    for split in ("new-id","new-q4"):
        fresh[split]=[]
        for i in range(2):
            name=f"gather-{split}-{i}"
            add(name,[],"refit_run","collect",split,i)
            fresh[split].append(name)
    add("freeze",[f"motor-b-{s}" for s in SEEDS],"refit_test","freeze",gpu=False)
    tests=[]
    for split in fresh:
        for s in SEEDS:
            name=f"compare-{split}-{s}"
            add(name,["freeze",*fresh[split]],"refit_test","test",split,s)
            tests.append(name)
    add("report",tests,"refit_test","report",gpu=False)
    return jobs


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("schedule","data","collect","register"))
    p.add_argument("split",nargs="?")
    p.add_argument("shard",nargs="?",type=int)
    args=p.parse_args()
    if args.stage=="collect":
        collect(args.split,args.shard)
    else:
        register()
        if args.stage in ("schedule","data"):
            from schedule import main
            stages=plan if args.stage=="schedule" else lambda: [j for j in plan() if j[0].startswith("gather-")]
            main(OUT/"jobs",stages,wait_for_neil=False,max_devices=4)

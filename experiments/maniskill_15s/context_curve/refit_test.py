"""Paired frozen-model evaluation on 48 independent targets for the ManiSkill motor refit."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from collect import sim_env
from protocol import STEPS, hidden, write_json, write_npz
from repair_eval import Cohort
from repair_policy import LAGS,MotorTransformer
from repair_train import ScriptData,rollout
from report import ci
from refit_policy import Execution,RefitMotor
from refit_run import DOSES,OUT,QUERIES,SEEDS,SUPPORT,bank_path,old_file,study_groups
from refit_train import MILESTONES,directory,rank

SPLITS=("new-id","new-q4")
MODELS=("previous","retrained")
CONDITIONS=[(20,"correct"),(20,"wrong"),(0,"none"),(1,"correct"),(1,"wrong"),
            (5,"correct"),(5,"wrong"),(10,"correct"),(10,"wrong")]


def checksum(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def freeze():
    saved={}
    for seed in SEEDS:
        old=old_file(seed)
        ancestor=torch.load(old,map_location="cpu",weights_only=True)
        old_row=ancestor["selection"]
        candidates=[]
        for stage in MILESTONES:
            folder=directory(stage,seed)
            r=json.loads((folder/"completed.json").read_text())
            history=json.loads((folder/"validation.json").read_text())
            if max(row["step"] for row in history)!=max(MILESTONES[stage]):
                raise ValueError(f"Unfinished training {folder}")
            wanted=max((row for row in history if row["step"]>0),key=rank)
            weights=folder/"best.pt"
            current=torch.load(weights,map_location="cpu",weights_only=True)
            for key,value in ancestor["model"].items():
                if key.startswith("context.") and not torch.equal(value,current["model"][key]):
                    raise ValueError("The frozen demonstration encoder changed")
            if wanted!=r or current["selection"]!=r:
                raise ValueError("Validation selection does not match weights")
            candidates.append(dict(path=str(weights),sha256=checksum(weights),selection=r))
        saved[str(seed)]={"previous":dict(path=str(old),sha256=checksum(old),selection=old_row),
                          "retrained":max(candidates,key=lambda item:rank(item["selection"])),"candidates":candidates}
    dest=OUT/"selection.json"
    if dest.exists() and json.loads(dest.read_text())!=saved:
        raise ValueError("Frozen test selections were changed")
    write_json(dest,saved)


def make_cohort(split):
    gs=study_groups(split)
    cohort=Cohort(split,group_list=gs,starts_archive=lambda g:bank_path("starts",g),
                  support_size=SUPPORT,query_count=QUERIES)
    bank=ScriptData(split,group_list=gs,archive=lambda g:bank_path("data",g),per_goal=SUPPORT)
    return cohort,bank


def trial(model,seed,split,k,cond):
    return OUT/"test"/model/f"seed-{seed}"/split/f"{cond}-{k:02d}"


@torch.inference_mode()
def test(split,seed):
    spec=json.loads((OUT/"selection.json").read_text())[str(seed)]
    cohort,bank=make_cohort(split)
    models={}
    for name in MODELS:
        row=spec[name];path=Path(row["path"])
        if checksum(path)!=row["sha256"]:
            raise ValueError("Incorrect frozen weights")
        model=(RefitMotor() if name=="retrained" else MotorTransformer()).cuda().eval()
        model.load_state_dict(torch.load(path,map_location="cuda",weights_only=True)["model"])
        models[name]=model
    # Same control slots across all conditions. Vary model order between tests.
    env=sim_env(cohort.n,"script")
    try:
        for j,(k,cond) in enumerate(CONDITIONS):
            order=MODELS if (SEEDS.index(seed)+SPLITS.index(split)+j)%2==0 else MODELS[::-1]
            for name in order:
                prefix=trial(name,seed,split,k,cond)
                if prefix.with_suffix(".json").exists() and prefix.with_suffix(".npz").exists():
                    if json.loads(prefix.with_suffix(".json").read_text())["sha256"]!=spec[name]["sha256"]:
                        raise ValueError("Saved trials belong to different weights")
                    continue
                c=[(k,cond,spec[name]["selection"]["mode"])]
                detail,row=rollout(models[name],env,cohort,bank,c,runner=Execution if name=="retrained" else None)[0]
                row.update(sha256=spec[name]["sha256"],split=split,seed=seed,model=name)
                write_npz(prefix.with_suffix(".npz"),**detail)
                write_json(prefix.with_suffix(".json"),row)
                print(name,split,k,cond,row["finished"],"/",row["n"],flush=True)
    finally:
        env.close()


def write_csv(dest,rows):
    temp=dest.with_suffix(".tmp")
    with temp.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    temp.replace(dest)


def save_plot(dest,rows):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    fig,axes=plt.subplots(2,2,figsize=(9,5.8),layout="constrained",sharex=True)
    colors={"previous":"#696c76","retrained":"#006f56"}
    for j,split in enumerate(SPLITS):
        for key,col in colors.items():
            for c,style in (("correct","-"),("wrong","--")):
                vals=sorted((r for r in rows if r["model"]==key and r["split"]==split and r["condition"] in ("none",c)),key=lambda r:r["demonstrations"])
                for ax,feature in ((axes[0,j],"finish_pct"),(axes[1,j],"finish_cm")):
                    ax.plot([r["demonstrations"] for r in vals],[r[feature] for r in vals],color=col,ls=style,marker="o",ms=3)
        axes[0,j].set_title("New Q1–Q3 goals" if j==0 else "Held-out Q4 goals")
        axes[1,j].set_xlabel("Distinct demonstrations")
        for ax in axes[:,j]:
            ax.grid(alpha=.2);ax.set_xticks(DOSES)
    for a,b in axes:
        mx=max(a.get_ylim()[1],b.get_ylim()[1]);a.set_ylim(0,mx);b.set_ylim(0,mx)
    axes[0,0].set_ylabel("15-second finishes (%)");axes[1,0].set_ylabel("Final T distance (cm)")
    fig.legend(handles=[Line2D([0],[0],color=c,label=m.title()) for m,c in colors.items()]+
               [Line2D([0],[0],color="#333333",ls=s,label=k) for k,s in (("Correct goal","-"),("Wrong goal","--"))],
               loc="outside lower center",ncol=4,frameon=False,fontsize=9)
    fig.suptitle("ManiSkill Push-T · matched control from scripted demonstrations")
    fig.savefig(dest,dpi=160);plt.close(fig)


def report():
    out=OUT/"reports";out.mkdir(exist_ok=True)
    spec=json.loads((OUT/"selection.json").read_text())
    totals=[];effects=[];ceilings={};datasets={}
    anchor_delta=0.
    for split in SPLITS:
        gs=study_groups(split)
        goal_index=np.repeat(np.arange(len(gs)),QUERIES)
        query_seeds=np.concatenate([g.seed+np.arange(SUPPORT,SUPPORT+QUERIES) for g in gs])
        quarters=np.array([g.quadrant for g in gs])
        true_goals=np.stack([np.asarray(g.xy) for g in gs])[goal_index]
        prompts={}
        shape=(len(SEEDS),len(gs),QUERIES)
        ceiling=[]
        for g in gs:
            with np.load(bank_path("data",g)) as f:
                ceiling.extend(f["overlap"][SUPPORT:,-1]>=.9)
        ceilings[split]=dict(finished=int(np.sum(ceiling)),starts=len(ceiling))
        dest={}
        for name in MODELS:
            for k,c in CONDITIONS:
                rows=[]
                for seed in SEEDS:
                    f=trial(name,seed,split,k,c)
                    metrics=json.loads(f.with_suffix(".json").read_text())
                    if metrics["sha256"]!=spec[str(seed)][name]["sha256"]:
                        raise ValueError("Trial checkpoint mismatch")
                    with np.load(f.with_suffix(".npz")) as raw:
                        rows.append({key:raw[key] for key in raw})
                    d=rows[-1]
                    np.testing.assert_array_equal(d["query_seed"],query_seeds)
                    np.testing.assert_array_equal(d["finished"],d["overlap"]>=.9)
                    np.testing.assert_array_equal(d["goal_index"],goal_index)
                    order=d["support_episode_order"]
                    assert order.shape==(len(query_seeds),k)
                    if k:
                        assert np.all(np.diff(np.sort(order,axis=1),axis=1)>0) and order.min()>=0 and order.max()<SUPPORT
                        assert np.all(d["support_goal_index"]!=goal_index) if c=="wrong" else np.array_equal(d["support_goal_index"],goal_index)
                        np.testing.assert_array_equal(quarters[d["support_goal_index"]],quarters[goal_index])
                    matched_order=np.stack([np.random.default_rng(int(q)+405380).permutation(SUPPORT)[:k] for q in query_seeds])
                    np.testing.assert_array_equal(order,matched_order)
                    key=(seed,k,c)
                    if name=="previous":
                        prompts[key]=(d["inferred_goal"].copy(),d["support_goal_index"].copy())
                    else:
                        xy,assigned=prompts[key]
                        anchor_delta=max(anchor_delta,float(np.abs(d["inferred_goal"]-xy).max()))
                        np.testing.assert_allclose(d["inferred_goal"],xy,atol=.000002,rtol=0)
                        np.testing.assert_array_equal(d["support_goal_index"],assigned)
                    np.testing.assert_allclose(d["goal_error_cm"],100*np.linalg.norm(d["inferred_goal"]-true_goals,axis=1),atol=.001)
                outkeys=("finished","reached","finish_cm","start_cm","goal_error_cm","peak","overlap")
                dest[name,k,c]={key:np.stack([r[key] for r in rows]).reshape(shape) for key in outkeys}
                d=dest[name,k,c]
                totals.append(dict(model=name,split=split,demonstrations=k,condition=c,starts=len(query_seeds),
                    training_seeds=len(SEEDS),rollouts=d["finished"].size,finished=int(d["finished"].sum()),
                    reached=int(d["reached"].sum()),finish_pct=100*d["finished"].mean(),reach_pct=100*d["reached"].mean(),
                    start_cm=d["start_cm"].mean(),finish_cm=d["finish_cm"].mean(),
                    progress_per_demo_cm=(d["start_cm"]-d["finish_cm"]).mean()/k if k else None,
                    mean_overlap=d["overlap"].mean(),mean_goal_error_cm=d["goal_error_cm"].mean()))
        for k,c in CONDITIONS:
            right=dest["retrained",k,c];old=dest["previous",k,c]
            np.testing.assert_allclose(right["start_cm"],old["start_cm"],atol=.001)
            np.testing.assert_allclose(right["goal_error_cm"],old["goal_error_cm"],atol=1e-4)
            comparisons=[("previous-same-context",old)]
            if c=="correct":
                comparisons.extend((("retrained-wrong",dest["retrained",k,"wrong"]),("retrained-empty",dest["retrained",0,"none"])))
                if k>1:
                    comparisons.append(("retrained-one-correct",dest["retrained",1,"correct"]))
            for control,ref in comparisons:
                delta=right["finished"].astype(float)-ref["finished"]
                dist=ref["finish_cm"]-right["finish_cm"]
                low,high=ci(delta*100);dl,dh=ci(dist)
                effects.append(dict(split=split,demonstrations=k,condition=c,control=control,
                    gain_pp=float(100*delta.mean()),low_pp=low,high_pp=high,better=int((delta>0).sum()),worse=int((delta<0).sum()),
                    distance_gain_cm=float(dist.mean()),distance_low_cm=dl,distance_high_cm=dh))
        datasets[split]=dest
    for split in SPLITS:
        for model in MODELS:
            rows=[r for r in totals if r["split"]==split and r["model"]==model]
            empty=next(r for r in rows if r["condition"]=="none")
            for condition in ("correct","wrong"):
                previous=empty
                for r in sorted((r for r in rows if r["condition"]==condition),key=lambda r:r["demonstrations"]):
                    k=r["demonstrations"]
                    r["gain_over_empty_cm"]=empty["finish_cm"]-r["finish_cm"]
                    r["gain_over_empty_per_demo_cm"]=r["gain_over_empty_cm"]/k
                    r["previous_demo_count"]=previous["demonstrations"]
                    r["gain_per_added_demo_cm"]=(previous["finish_cm"]-r["finish_cm"])/(k-previous["demonstrations"])
                    previous=r
            empty.update(gain_over_empty_cm=0.,gain_over_empty_per_demo_cm=None,previous_demo_count=None,gain_per_added_demo_cm=None)
    write_csv(out/"by-demo-count.csv",totals);write_csv(out/"paired-effects.csv",effects)
    write_json(out/"teacher.json",ceilings)
    write_json(out/"audit.json",dict(inferred_goal_max_difference_m=anchor_delta,
        paired_conditions=len(totals)*len(SEEDS),heldout_targets=48,physical_starts=48*QUERIES,
        frozen_seeds=SEEDS,steps_per_rollout=STEPS,rollouts=sum(r["rollouts"] for r in totals)))
    save_plot(out/"context-curve.png",totals)
    primary={}
    text=["# Retraining the direct-script ManiSkill ICL student","",
          "The rows aggregate three frozen training seeds on 192 matched starts per region. Each trial lasts 300 control steps (15 seconds). A finish requires native overlap of at least 90% at the deadline.","",
          "| New test goals | Previous, 20 correct | Retrained, 20 correct | Paired gain in percentage points (95% interval) | Retrained, 20 wrong | Retrained, empty | Goal-visible script |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    for split in SPLITS:
        d=datasets[split]
        count=lambda name,k,c:int(d[name,k,c]["finished"].sum())
        n=d["retrained",20,"correct"]["finished"].size
        e=next(e for e in effects if e["split"]==split and e["demonstrations"]==20 and e["condition"]=="correct" and e["control"]=="previous-same-context")
        before,after=count("previous",20,"correct"),count("retrained",20,"correct")
        empty,wrong=count("retrained",0,"none"),count("retrained",20,"wrong")
        teacher=ceilings[split]
        primary[split]={"previous":before,"retrained":after,"n":n,"wrong":wrong,"empty":empty,"teacher":teacher,
                         "reached":int(d["retrained",20,"correct"]["reached"].sum()),"effect":e}
        text.append(f"| {'Q1–Q3' if split=='new-id' else 'Q4'} | {before}/{n} ({100*before/n:.1f}%) | {after}/{n} ({100*after/n:.1f}%) | {e['gain_pp']:+.1f} ({e['low_pp']:.1f}, {e['high_pp']:.1f}) | {wrong}/{n} | {empty}/{n} | {teacher['finished']}/{teacher['starts']} |")
    retention={}
    for model in MODELS:
        retention[model]={
            key:int(sum(datasets[split][model,20,"correct"][key].sum() for split in SPLITS))
            for key in ("reached","finished")}
    old,new=retention["previous"],retention["retrained"]
    text.extend(["",f"With 20 correct demonstrations, the previous student held {old['finished']}/{old['reached']} placements once it reached the overlap threshold ({100*old['finished']/old['reached']:.1f}%). The retrained student held {new['finished']}/{new['reached']} ({100*new['finished']/new['reached']:.1f}%)."])
    text.extend(["","### Finish rate by number of correct demonstrations","",
        "| New goals | No demos | One | Five | Ten | Twenty | Reaches with twenty |",
        "|---|---:|---:|---:|---:|---:|---:|"])
    for split in SPLITS:
        d=datasets[split]
        values=[100*d["retrained",k,"correct" if k else "none"]["finished"].mean() for k in DOSES]
        values.append(100*d["retrained",20,"correct"]["reached"].mean())
        text.append("| "+("Q1–Q3" if split=="new-id" else "Q4")+" | "+" | ".join(f"{n:.1f}%" for n in values)+" |")
    text.extend(["","### Frozen checkpoints","",
        "| Training seed | Selected stage | Fine-tuning update in stage | Validation finishes / 72 | Previous / retrained test finishes, Q1–Q3 | Previous / retrained test finishes, Q4 |",
        "|---:|---|---:|---:|---:|---:|"])
    for i,seed in enumerate(SEEDS):
        v=spec[str(seed)]["retrained"]["selection"]
        cells=[" / ".join(str(int(datasets[split][model,20,"correct"]["finished"][i].sum())) for model in MODELS) for split in SPLITS]
        text.append(f"| {seed} | {v['stage']} | {v['step']} | {v['finished']} | {cells[0]} | {cells[1]} |")
    text.extend(["","The training set expanded from 1,440 to 2,880 clean scripted trajectories. The motor transformer was fine-tuned with supervised contact-region labels derived from future stick and T motion. A learned withdrawal head uses terminal motion in successful demonstrations. The frozen student sees its inferred goal and causal numerical observations and issues seven native joint deltas. The previous and new models use identical frozen demonstration encoders.","",
        "The selection rule uses closed-loop Q1–Q3 validation finishes, then reaches, mean peak overlap and final distance. Newly sampled targets and reset seeds are disjoint from training and earlier evaluations. Intervals resample training seeds and entire goals while retaining paired starts. The data expansion and motor-training changes were evaluated together.","",
        "[Detailed scores](by-demo-count.csv) · [Paired effects](paired-effects.csv) · [Context curve](context-curve.png) · [Frozen checkpoint selection](../selection.json) · [Registered test](../protocol.json)"])
    (out/"results.md").write_text("\n".join(text)+"\n")
    write_json(out/"primary.json",primary)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("freeze","test","report"))
    p.add_argument("split",nargs="?",choices=SPLITS);p.add_argument("seed",type=int,nargs="?")
    args=p.parse_args();torch.set_num_threads(1)
    if args.stage=="test":
        test(args.split,args.seed)
    else:
        (freeze if args.stage=="freeze" else report)()

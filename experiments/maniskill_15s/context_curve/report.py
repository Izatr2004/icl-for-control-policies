"""Summarize the paired distance curve, teacher ceiling, and native success."""
import argparse
import csv
import fcntl
import hashlib
import json
from pathlib import Path

import numpy as np
from evaluate import trial_file
from protocol import DOSES, EPISODES, JIMMY, NEIL, QUERY_STARTS, ROOT, group_file, groups, write_json
from schedule import SEEDS


def teacher(src, gs):
    all_rows=[]
    for g in gs:
        with np.load(group_file(src,g)) as d:
            idx=slice(EPISODES,EPISODES+QUERY_STARTS)
            first=d["obs"][idx,0]
            final=d["final_obs"][idx]
            overlap=d["overlap"][idx]
            all_rows.append(dict(start_m=np.linalg.norm(first[:,24:26]-g.xy,axis=1),
                finish_m=np.linalg.norm(final[:,24:26]-g.xy,axis=1),finished=overlap[:,-1]>=.9,
                reached=(overlap>=.9).any(1),overlap=overlap[:,-1]))
    return {k:np.stack([r[k] for r in all_rows]) for k in all_rows[0]}


def ci(matrix,seed=5227):
    # matrix is [training seed, goal, start]. Resample whole goals and training seeds,
    # keeping all paired context conditions and all starts within a goal together.
    data=matrix.mean(axis=-1)
    rng=np.random.default_rng(seed)
    sample_seed=rng.integers(data.shape[0],size=(2000,data.shape[0],1))
    sample_goal=rng.integers(data.shape[1],size=(2000,1,data.shape[1]))
    boot=data[sample_seed,sample_goal].mean((1,2))
    return np.quantile(boot,[.025,.975]).tolist()


def report(src):
    out=ROOT/"reports"/src
    out.mkdir(parents=True,exist_ok=True)
    paths={"jimmy":[JIMMY],"script_bc":[ROOT/"bc"/"best.pt"],"neil":[NEIL],
           "script":[Path("experiments/maniskill_15s/ocbench_script.py"),Path("experiments/mujoco_push_t/scripted.py")]}[src]
    write_json(out/"source.json",dict(source=src,files={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}))
    summary,curve=[],[]
    for split in ("id","q4"):
        gs=[g for g in groups() if g.split==split]
        reference=teacher(src,gs)
        summary.append(dict(split=split,source=src,starts=reference["start_m"].size,
            reached=float(reference["reached"].mean()),finished=float(reference["finished"].mean()),
            mean_overlap=float(reference["overlap"].mean()),start_cm=float(reference["start_m"].mean()*100),
            finish_cm=float(reference["finish_m"].mean()*100),median_finish_cm=float(np.median(reference["finish_m"])*100)))
        base=None
        prev={}
        for k in DOSES:
            for c in (("correct","wrong") if k else ("none",)):
                by_seed=[]
                for seed in SEEDS:
                    with np.load(trial_file(src,seed,split,k,c)) as d:
                        idx=np.array([g.seed+i for g in gs for i in range(EPISODES,EPISODES+QUERY_STARTS)])
                        np.testing.assert_array_equal(d["query_seed"],idx)
                        np.testing.assert_allclose(d["start_m"].reshape(len(gs),-1),reference["start_m"],atol=1e-4)
                        prefix=d["support_episode_order"]
                        if k:
                            if np.any(np.diff(np.sort(prefix),axis=1)==0):
                                raise ValueError("Duplicate support episodes")
                            prev_file=trial_file(src,seed,split,k-1,c if k>1 else "none")
                            with np.load(prev_file) as old:
                                np.testing.assert_array_equal(old["support_episode_order"],prefix[:,:-1])
                            if (np.any(d["support_goal_index"]==d["goal_index"]) if c=="wrong"
                                    else np.any(d["support_goal_index"]!=d["goal_index"])):
                                raise ValueError("Invalid support goal assignment")
                        by_seed.append({key:d[key].reshape(len(gs),QUERY_STARTS) for key in (*reference,"action_mse")})
                values={key:np.stack([d[key] for d in by_seed]) for key in by_seed[0]}
                start,finish=100*values["start_m"],100*values["finish_m"]
                prog=start-finish
                if k==0:
                    base=finish
                    prev=dict(correct=finish,wrong=finish)
                extra=base-finish
                effect=prev[c]-finish if k else None
                low,high=ci(extra)
                lowm,highm=ci(effect) if k else (None,None)
                curve.append(dict(source=src,split=split,condition=c,demos=k,training_seeds=len(SEEDS),
                    distinct_starts=finish.shape[1]*finish.shape[2],start_cm=float(start.mean()),finish_cm=float(finish.mean()),
                    median_finish_cm=float(np.median(finish)),median_progress_cm=float(np.median(prog)),
                    progress_cm=float(prog.mean()),progress_per_demo_cm=float(prog.mean()/k) if k else None,
                    gain_over_zero_cm=float(extra.mean()),gain_over_zero_ci_low=low,gain_over_zero_ci_high=high,
                    gain_over_zero_per_demo_cm=float(extra.mean()/k) if k else None,
                    marginal_gain_cm=float(effect.mean()) if k else None,marginal_ci_low=lowm,marginal_ci_high=highm,
                    latest_demo_improved_fraction=float((effect>0).mean()) if k else None,
                    reached_pct=100*values["reached"].mean(),finished_pct=100*values["finished"].mean(),
                    mean_overlap=values["overlap"].mean(),query_action_mse=values["action_mse"].mean(),
                    teacher_finish_gap_pp=100*(reference["finished"].mean()-values["finished"].mean())))
                if k: prev[c]=finish
    write_json(out/"teacher.json",summary)
    def write_csv(p,rows):
        tmp=p.with_suffix(".tmp")
        with tmp.open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(p)
    write_csv(out/"distance-by-demo.csv",curve)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,2,figsize=(10,3.5),sharey=True)
    for ax,split in zip(axs,("id","q4")):
        for c,color in (("correct","#00754b"),("wrong","#974714")):
            rows=[r for r in curve if r["split"]==split and r["condition"] in (c,"none")]
            x=[r["demos"] for r in rows]
            ax.plot(x,[r["gain_over_zero_cm"] for r in rows],color=color,label=f"{c.capitalize()} goal")
            ax.fill_between(x,[r["gain_over_zero_ci_low"] for r in rows],
                               [r["gain_over_zero_ci_high"] for r in rows],alpha=.13,color=color)
        ax.axhline(0,color=".5",lw=.7)
        ax.set(title="Unseen Q1–Q3 goals" if split=="id" else "Held-out Q4 goals",xlabel="Distinct demonstrations")
        ax.set_xticks(range(0,21,4))
    axs[0].set_ylabel("Final distance improvement over zero demos (cm)")
    axs[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out/"distance-gain.png",dpi=160)
    plt.close(fig)
    combine()


def combine():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    root=ROOT/"reports"
    names={"jimmy":"Jimmy · state PPO","script":"OCBench-style script",
           "script_bc":"Script-trained BC","neil":"Neil · camera PPO"}
    colors={"jimmy":"#005f98","script":"#008451","script_bc":"#aa4d16","neil":"#794781"}
    with (root/"combine.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        joint,ceilings=[],[]
        for src in names:
            csv_path=root/src/"distance-by-demo.csv"
            if csv_path.is_file():
                with csv_path.open() as f:
                    joint.extend(csv.DictReader(f))
                ceilings.extend(json.loads((root/src/"teacher.json").read_text()))
        tmp=root/"all-sources.tmp"
        with tmp.open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(joint[0]))
            writer.writeheader()
            writer.writerows(joint)
        tmp.replace(root/"all-sources.csv")
        write_json(root/"teacher-ceilings.json",ceilings)
        fig,axes=plt.subplots(2,2,figsize=(10,6),sharex=True)
        fig.suptitle("Distance to the hidden goal by ICL demonstration source",fontsize=14)
        for j,split in enumerate(("id","q4")):
            axes[0,j].set_title("Unseen Q1–Q3 goals" if split=="id" else "Held-out Q4 goals")
            start=float(next(r["start_cm"] for r in joint if r["split"]==split))
            axes[0,j].axhline(start,color=".45",linestyle="--",lw=1,label="Mean start distance")
            for src,name in names.items():
                rows=[r for r in joint if r["source"]==src and r["split"]==split and r["condition"] in ("none","correct")]
                if not rows: continue
                x=[int(r["demos"]) for r in rows]
                axes[0,j].plot(x,[float(r["finish_cm"]) for r in rows],color=colors[src],label=name)
                axes[1,j].plot(x[1:],[float(r["marginal_gain_cm"]) for r in rows[1:]],color=colors[src])
            for ax in axes[:,j]:
                ax.axhline(0,color=".5",lw=.7)
            axes[1,j].set_xticks(range(0,21,4))
            axes[1,j].set_xlabel("Distinct correct-goal demonstrations")
        axes[0,0].set_ylabel("Mean final distance (cm)")
        axes[1,0].set_ylabel("Gain from latest demo (cm)")
        axes[0,0].legend(frameon=False,fontsize=8)
        fig.text(.5,.015,"Three training seeds and 192 matched 15-second starts per region.",ha="center",fontsize=9)
        fig.tight_layout(rect=(0,.04,1,.97))
        tmp=root/"all-sources.tmp.png"
        fig.savefig(tmp,dpi=160)
        tmp.replace(root/"all-sources.png")
        plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("source")
    report(p.parse_args().source)

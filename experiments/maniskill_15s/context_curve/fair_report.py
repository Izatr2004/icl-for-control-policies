"""Verify paired trials and produce figures, uncertainty intervals and machine-readable results."""
import csv
import hashlib
import json
import shutil
import sys
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from fair_design import (CAMERA_CHECKPOINT, CLIP_TIMES, JIMMY_15S, N_QUERY, OUT, REPLICA, STATE_15S, SEEDS, SOURCES, WAYPOINTS,
                         all_groups, data_file, designs, fingerprint, queries, read_design,write_evaluation_manifest)
from protocol import JIMMY, write_json


REPORT = OUT/"report"
SPLITS = ("id","q4")
LABEL = {"jimmy":"Simulator-state PPO","camera":"Camera PPO","script":"Direct script"}
COLOR = {"jimmy":"#2454A4","camera":"#B34918","script":"#21815D"}
LABEL[JIMMY_15S] = "Simulator-state PPO (Jimmy’s 15 s run B)"
COLOR[JIMMY_15S] = COLOR["jimmy"]
LABEL[REPLICA] = "Simulator-state PPO (15 s reproduction)"
COLOR[REPLICA] = COLOR["jimmy"]
TITLE = {"id":"New targets in training quadrants (Q1–Q3)","q4":"Held-out quadrant (Q4)"}


def publish_latest(path,name):
    pending=REPORT.parent/(name+".tmp")
    shutil.copyfile(path,pending)
    pending.replace(REPORT.parent/name)


def training_manifest(seeds):
    result={}
    for seed in seeds:
        configs=[json.loads((OUT/"models"/s/f"seed-{seed}"/"config.json").read_text()) for s in SOURCES]
        for key in configs[0]:
            if key not in ("source","student_encoder","packed_vs_online_max_abs"):
                if not all(c[key]==configs[0][key] for c in configs[1:]):
                    raise ValueError(f"Unmatched training configuration for seed {seed} in {key}")
        result[str(seed)]=dict(zip(SOURCES,configs))
    return result


def csv_file(name,rows):
    with (REPORT/name).open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_trials(source,split,cond,k,gs,shared,start,seeds=SEEDS):
    from fair_eval import trial
    keys=("reached","finished","start_m","finish_m")
    buffers={key:[] for key in keys}
    wanted=np.repeat(np.arange(len(gs)),N_QUERY)
    for seed in seeds:
        with np.load(trial(source,seed,split,cond,k)) as d:
            assert str(d["query_state_sha256"])==shared and np.array_equal(d["goal_index"],wanted)
            assert np.array_equal(d["query_seed"],np.concatenate([g.seed+np.arange(N_QUERY) for g in gs]))
            assert np.array_equal(d["support_waypoints"],np.arange(k))
            assert np.all(d["support_goal_index"]==wanted) if cond=="matched" else np.all(d["support_goal_index"]!=wanted)
            assert np.allclose(d["start_m"],start,atol=5e-5) and float(d["reset_max_error"])<5e-4
            for key in keys:
                buffers[key].append(d[key].reshape(len(gs),N_QUERY))
    return {key:np.stack(rows) for key,rows in buffers.items()}


def weights(groups,split,training_seeds=SEEDS):
    rng=np.random.default_rng(196025 + SPLITS.index(split))
    n=2000
    nseeds=len(training_seeds)
    seeds=rng.multinomial(nseeds,np.full(nseeds,1/nseeds),size=n)/nseeds
    goals=np.zeros((n,len(groups)))
    quadrants=np.array([g.quadrant for g in groups])
    for q in np.unique(quadrants):
        ids=np.flatnonzero(quadrants==q)
        goals[:,ids]=rng.multinomial(len(ids),np.full(len(ids),1/len(ids)),size=n)/len(groups)
    return seeds[:,:,None]*goals[:,None,:]


def estimate(arr,w):
    means=arr.mean(-1)
    boot=np.einsum("rsg,sg->r",w,means)
    return tuple(map(float,(means.mean(),*np.percentile(boot,[2.5,97.5]))))


def picture_layout():
    fig,ax=plt.subplots(1,2,figsize=(10.5,4.65),layout="constrained")
    for col,split in enumerate(SPLITS):
        gs=[g for g in all_groups() if g.split==split]
        for j,g in enumerate(gs):
            with np.load(designs(g)) as d:
                xy=d["waypoints"][0]*100
                goal=np.asarray(g.xy)*100
            alpha=1. if j==0 else .22
            ax[col].plot(*xy.T,color="#2454A4",alpha=alpha,lw=1)
            ax[col].scatter(*xy.T,s=7,c=np.arange(1,21),cmap="viridis",alpha=alpha)
            ax[col].scatter(*goal,s=30,marker="x",c="#5E281F",alpha=alpha)
        ax[col].set(title=TITLE[split],xlabel="Table x (cm)",ylabel="Table y (cm)",aspect="equal")
    fig.suptitle("The 24 evaluation curves and their 20 waypoint starts\nThe first curve in each split is highlighted. Crosses mark target centers.",fontsize=12)
    return fig


def figure(rows,panels,title,bounds=None,subtitle="Shading shows paired 95% bootstrap intervals over target curves and training seeds.",
           condition="matched"):
    fig,axes=plt.subplots(len(panels),2,figsize=(11.4,3.45*len(panels)+.9),squeeze=False,
                          sharey="row",layout="constrained")
    for i,(metric,ylabel) in enumerate(panels):
        for j,split in enumerate(SPLITS):
            ax=axes[i,j]
            for src in SOURCES:
                subset=[r for r in rows if r["source"]==src and r["split"]==split and r["condition"]==condition
                        and r["metric"]==metric]
                x=np.array([r["demonstrations"] for r in subset])
                y=np.array([r["mean"] for r in subset])
                ax.fill_between(x,[r["lower_95"] for r in subset],[r["upper_95"] for r in subset],
                                color=COLOR[src],alpha=.12,lw=0)
                ax.plot(x,y,"o-",ms=3,lw=1.65,color=COLOR[src],label=LABEL[src])
            if bounds:
                ax.set_ylim(*bounds)
            elif "improvement" in metric or "marginal" in metric or "reduction" in metric or condition=="wrong_target":
                ax.axhline(0,c="#888888",lw=.7)
            if i==0:
                ax.set_title(TITLE[split],fontsize=11)
            ax.set_xlim(-.25,20.25)
            ax.set_xticks([1,10,20] if condition=="wrong_target" else [0,1,2,4,6,8,10,12,14,16,18,20])
            ax.grid(axis="y",alpha=.2)
            ax.spines[["top","right"]].set_visible(False)
            ax.set_ylabel(ylabel)
            if i==len(panels)-1:
                ax.set_xlabel("One-second demonstrations, farthest to nearest")
            if i==0 and j==0:
                ax.legend(fontsize=8,ncol=1,frameon=False)
    fig.suptitle(title+"\n"+subtitle,fontsize=13)
    return fig


def interim_figures(seeds):
    multiple=len(seeds)>1
    folder=REPORT.parent/("first-two-seeds" if multiple else "first-seed")
    folder.mkdir(parents=True,exist_ok=True)
    rows=[]
    for split in SPLITS:
        gs=[g for g in all_groups() if g.split==split]
        w=weights(gs,split,seeds)
        physical=[read_design(g,"q_") for g in gs]
        shared=fingerprint({k:np.concatenate([r[k] for r in physical]) for k in physical[0]})
        ref=np.concatenate([r["obs"] for r in physical])
        start=np.linalg.norm(ref[:,24:26]-ref[:,21:23],axis=-1)
        for src in SOURCES:
            previous=None
            baseline=None
            for k in range(WAYPOINTS+1):
                scored=load_trials(src,split,"matched",k,gs,shared,start,seeds)
                finish=scored["finish_m"]
                values=dict(reached_percent=100*scored["reached"],finished_percent=100*scored["finished"],
                            finish_cm=100*finish)
                if k==0:
                    baseline=finish
                else:
                    values["marginal_cm"]=100*(previous-finish)
                    values["rollout_reduction_per_demo_cm"]=100*(scored["start_m"]-finish)/k
                    values["improvement_per_demo_cm"]=100*(baseline-finish)/k
                previous=finish
                for metric,value in values.items():
                    mean,lower,upper=estimate(value,w)
                    rows.append(dict(source=src,split=split,demonstrations=k,condition="matched",metric=metric,
                                     mean=mean,lower_95=lower,upper_95=upper))
    with (folder/"student_metrics.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    subtitle=("Training seeds 11 and 29. Shading shows paired 95% intervals over target curves and seeds."
              if multiple else "Training seed 11. Shading shows 95% bootstrap intervals across target curves.")
    maximum=max(r["upper_95"] for r in rows if r["metric"] in ("reached_percent","finished_percent"))
    path=folder/("two_seed_figures.pdf" if multiple else "first_seed_figures.pdf")
    with PdfPages(path) as pdf:
        panels=[
            ("success",figure(rows,[("reached_percent","Reached at least once (%)"),("finished_percent","At goal at 15 s (%)")],
                             "Preliminary  •  closed-loop success",(0,min(100,max(10,10*np.ceil(maximum/10)))),subtitle)),
            ("distance",figure(rows,[("finish_cm","Final center distance (cm)")],"Preliminary  •  goal distance",subtitle=subtitle))]
        if multiple:
            panels.append(("per_nudge",figure(rows,[("marginal_cm","Gain over previous dose (cm)"),
                ("improvement_per_demo_cm","Gain over zero / demos (cm)"),
                ("rollout_reduction_per_demo_cm","Start-to-finish gain / demos (cm)")],
                "Preliminary  •  distance gained per nudge",subtitle=subtitle)))
        for name,fig in panels:
            pdf.savefig(fig)
            fig.savefig(folder/f"{name}.png",dpi=175)
            plt.close(fig)
    if not (REPORT/"maniskill_icl_results.zip").is_file():
        if multiple or not (REPORT.parent/"first-two-seeds"/"two_seed_figures.pdf").is_file():
            publish_latest(path,"latest_matched_figures.pdf")
        if multiple:
            write_evaluation_manifest(REPORT.parent/"evaluation_curves.json")
            write_json(folder/"training_protocol.json",training_manifest(seeds))
            geometry=OUT/"report"/"evaluation_curves.png"
            if not geometry.is_file():
                geometry=folder/"evaluation_curves.png"
                fig=picture_layout()
                fig.savefig(geometry,dpi=175)
                plt.close(fig)
            files=[path,folder/"student_metrics.csv",folder/"success.png",folder/"distance.png",folder/"per_nudge.png",
                   folder/"training_protocol.json",geometry,OUT/"design.json",REPORT.parent/"evaluation_curves.json"]
            if SOURCES[0] in STATE_15S:
                files.append(OUT/SOURCES[0]/"teacher.json")
            bundle=folder/"matched_two_seed_results.zip"
            with zipfile.ZipFile(bundle.with_suffix(".tmp"),"w",compression=zipfile.ZIP_STORED) as z:
                for f in files:
                    z.write(f,f.name)
            bundle.with_suffix(".tmp").replace(bundle)
            publish_latest(bundle,"latest_matched_results.zip")


def support_figure(rows):
    fig,axes=plt.subplots(2,2,figsize=(11.4,7.2),layout="constrained")
    for j,split in enumerate(SPLITS):
        for src in SOURCES:
            groups=[[r for r in rows if r["split"]==split and r["source"]==src and r["waypoint"]==k]
                    for k in range(1,21)]
            x=np.arange(1,21)
            last=[np.mean([r["last_visible_cm"] for r in group]) for group in groups]
            moved=[100*np.mean([r["displacement_cm"]>=1 for r in group]) for group in groups]
            axes[0,j].plot(x,last,"o-",ms=3,color=COLOR[src],label=LABEL[src])
            axes[1,j].plot(x,moved,"o-",ms=3,color=COLOR[src])
            if src==SOURCES[0]:
                start=[np.mean([r["start_cm"] for r in group]) for group in groups]
                axes[0,j].plot(x,start,"--",color="#555555",lw=1.5,label="Before each nudge")
        axes[0,j].set_title(TITLE[split],fontsize=11)
        axes[0,j].set_ylabel("Mean visible end distance (cm)")
        axes[1,j].set(ylabel="T moved at least 1 cm (%)",xlabel="Waypoint, farthest to nearest",ylim=(-2,102))
        for ax in axes[:,j]:
            ax.set_xticks([1,2,4,6,8,10,12,14,16,18,20])
            ax.grid(axis="y",alpha=.2)
            ax.spines[["top","right"]].set_visible(False)
    axes[0,0].legend(fontsize=8,frameon=False)
    fig.suptitle("What the student sees in each demonstration\nOne-second teacher clips on the same 12 curves in each split.",fontsize=13)
    return fig


def produce():
    from fair_eval import conditions
    state_weights, original_checkpoint, original_seconds = JIMMY, "state_rl/teachers/ppo_vargoal_seed1_50M.pt", 5
    state_description = "Jimmy’s state teacher is the 50M-transition PPO distributed on his branch. Its original episode deadline was five seconds."
    if SOURCES[0] in STATE_15S:
        from jimmy_15s_teacher import pinned
        teacher_record = pinned(SOURCES[0])
        state_weights = OUT / SOURCES[0] / teacher_record["file"]
        original_checkpoint, original_seconds = teacher_record["selected_checkpoint"], 15
        state_description = ("The state teacher is a separate Clifford reproduction of Jimmy’s annealed 15-second PPO, "
                             f"selected at {original_checkpoint}." if SOURCES[0] == REPLICA else
                             "The state teacher uses the supplied weights for Jimmy’s annealed 15-second Run B, checkpoint 631.")
    REPORT.mkdir(parents=True,exist_ok=True)
    manifest=training_manifest(SEEDS)
    measurements,teacher_rows,clips,pairwise=[],[],[],[]
    raw={}
    for split in SPLITS:
        gs=[g for g in all_groups() if g.split==split]
        w=weights(gs,split)
        query_rows=[read_design(g,"q_") for g in gs]
        shared=fingerprint({k:np.concatenate([r[k] for r in query_rows]) for k in query_rows[0]})
        ref=np.concatenate([r["obs"] for r in query_rows])
        start_m=np.linalg.norm(ref[:,24:26]-ref[:,21:23],axis=-1)
        raw[f"{split}_goal_xy"]=np.array([g.xy for g in gs])
        raw[f"{split}_query_seeds"]=np.stack([g.seed+np.arange(N_QUERY) for g in gs])
        def add(dst,meta,metric,arr):
            mean,lo,hi=estimate(arr,w)
            dst.append(dict(**meta,metric=metric,mean=mean,lower_95=lo,upper_95=hi))
        matched_by_arm={}
        for src in SOURCES:
            matched={}
            for cond,k in conditions():
                r=load_trials(src,split,cond,k,gs,shared,start_m)
                meta=dict(source=src,split=split,condition=cond,demonstrations=k,
                          physical_starts=len(gs)*N_QUERY,training_seeds=len(SEEDS))
                if cond=="matched":
                    matched[k]=r
                add(measurements,meta,"reached_percent",100*r["reached"])
                add(measurements,meta,"finished_percent",100*r["finished"])
                add(measurements,meta,"finish_cm",100*r["finish_m"])
                add(measurements,meta,"start_cm",100*r["start_m"])
                add(measurements,meta,"rollout_reduction_cm",100*(r["start_m"]-r["finish_m"]))
                if cond=="matched":
                    gain=100*(matched[0]["finish_m"]-r["finish_m"])
                    add(measurements,meta,"improvement_vs_zero_cm",gain)
                    if k:
                        add(measurements,meta,"improvement_per_demo_cm",gain/k)
                        add(measurements,meta,"rollout_reduction_per_demo_cm",100*(r["start_m"]-r["finish_m"])/k)
                        add(measurements,meta,"marginal_cm",100*(matched[k-1]["finish_m"]-r["finish_m"]))
                        add(measurements,meta,"reached_gain_vs_zero_pp",100*(r["reached"].astype(float)-matched[0]["reached"]))
                        add(measurements,meta,"finished_gain_vs_zero_pp",100*(r["finished"].astype(float)-matched[0]["finished"]))
                else:
                    add(measurements,meta,"wrong_minus_matched_finish_cm",100*(r["finish_m"]-matched[k]["finish_m"]))
                    for key in ("reached","finished"):
                        add(measurements,meta,f"matched_minus_wrong_{key}_pp",
                            100*(matched[k][key].astype(float)-r[key]))
            matched_by_arm[src]=matched
            for key in ("reached","finished","finish_m","start_m"):
                raw[f"{src}_{split}_{key}"]=np.stack([matched[k][key] for k in range(WAYPOINTS+1)])
            refs=[]
            for g in gs:
                with np.load(queries(src,g)) as q, np.load(designs(g)) as d, np.load(data_file("clips",src,g)) as c:
                    if src in STATE_15S and any(str(v["teacher_sha256"]) != teacher_record["sha256"] for v in (q,c)):
                        raise ValueError(f"Run B teacher reference fingerprint mismatch at {g.key}")
                    assert str(q["physical_start_sha256"])==fingerprint(read_design(g,"q_"))
                    assert str(c["physical_start_sha256"])==fingerprint(read_design(g,"s_"))
                    assert np.array_equal(q["seed"],d["query_seed"]) and np.array_equal(c["seed"],d["support_seed"])
                    refs.append((q["reached"],q["finished"],np.linalg.norm(q["final_obs"][:,24:26]-g.xy,axis=1)))
                    start=d["waypoints"][0]
                    before=c["obs"][:,0,24:26]
                    last=c["obs"][:,-1,24:26]
                    end=c["final_obs"][:,24:26]
                    assert np.allclose(start,before,atol=5e-5)
                    radii=np.linalg.norm(start-g.xy,axis=1)*100
                    assert (np.diff(radii)<0).all()
                    for i,(p,r) in enumerate(zip(start,radii)):
                        clips.append(dict(source=src,split=split,goal_index=g.index,quadrant=g.quadrant,
                             waypoint=i+1,goal_x=g.xy[0],goal_y=g.xy[1],start_x=p[0],start_y=p[1],
                             arc_spacing_cm=100*float(d["lengths"][0])/WAYPOINTS,start_cm=r,
                             last_visible_cm=100*np.linalg.norm(last[i]-g.xy),end_cm=100*np.linalg.norm(end[i]-g.xy),
                             displacement_cm=100*np.linalg.norm(end[i]-p),reached_within_clip=int(c["reached"][i])))
            for h,metric in enumerate(("reached_percent","finished_percent","finish_cm")):
                arr=np.stack([r[h] for r in refs])
                add(teacher_rows,dict(source=src,split=split,physical_starts=len(gs)*N_QUERY),metric,
                    100*np.broadcast_to(arr,(len(SEEDS),*arr.shape)))
        for i,src in enumerate(SOURCES):
            for other in SOURCES[i+1:]:
                for k in range(WAYPOINTS+1):
                    for key in ("reached","finished","finish_m"):
                        a=matched_by_arm[src][k][key].astype(float)
                        b=matched_by_arm[other][k][key]
                        add(pairwise,dict(source_minus=src,other_source=other,split=split,demonstrations=k),
                            "difference_cm" if key=="finish_m" else key+"_difference_pp",100*(a-b))
    csv_file("student_metrics.csv",measurements)
    csv_file("paired_source_differences.csv",pairwise)
    csv_file("teacher_reference.csv",teacher_rows)
    csv_file("support_geometry_and_motion.csv",clips)
    write_evaluation_manifest(REPORT/"evaluation_curves.json")
    np.savez_compressed(REPORT/"paired_rollouts.npz",**raw,training_seeds=SEEDS,dose=np.arange(21))
    success_upper=max(r["upper_95"] for r in measurements if r["condition"]=="matched" and
                      r["metric"] in ("reached_percent","finished_percent"))
    success_limit=min(100,max(10,10*np.ceil(success_upper/10)))
    with PdfPages(REPORT/"maniskill_icl_figures.pdf") as pdf:
        figs=[
            ("success",figure(measurements,[("reached_percent","Reached the goal at least once (%)"),
                ("finished_percent","At the goal at 15 s (%)")],"ManiSkill Push-T  •  closed-loop success",(0,success_limit))),
            ("distance",figure(measurements,[("finish_cm","Final center distance (cm)"),
                ("rollout_reduction_cm","Start minus finish (cm)"),
                ("improvement_vs_zero_cm","Gain over zero demos (cm)")],"ManiSkill Push-T  •  distance to the goal")),
            ("per_nudge",figure(measurements,[("marginal_cm","Gain over previous dose (cm)"),
                ("improvement_per_demo_cm","Gain over zero / demos (cm)"),
                ("rollout_reduction_per_demo_cm","Start-to-finish gain / demos (cm)")],"ManiSkill Push-T  •  how much each nudge adds")),
            ("correct_target_control",figure(measurements,[("wrong_minus_matched_finish_cm","Closer with correct demos (cm)"),
               ("matched_minus_wrong_reached_pp","Reach gain with correct demos (pp)")],
               "Providing the correct target’s demonstrations versus another target in the same quadrant",condition="wrong_target")),
            ("evaluation_curves",picture_layout()),("demonstration_motion",support_figure(clips))]
        for name,fig in figs:
            pdf.savefig(fig)
            fig.savefig(REPORT/f"{name}.png",dpi=175)
            plt.close(fig)
    md=["# Matched one-second context on ManiSkill Push-T","",
        "Three goal-blind students each learned from a single teacher. State PPO and direct script students used the same 28 numerical inputs. The camera student used 21 robot fields plus a goal-hidden 64 × 64 RGB image. The teacher saw the goal. All students output seven native joint deltas.","",
        "Each arm used the same 60 training targets, 1,440 independent 300-step training query episodes, and 2,400 one-second clips from two curves per target. Each clip supplied 12 fixed observation/action pairs across 20 ticks. Three random seeds per arm trained for 24,000 AdamW updates, with 16 prompts and 16 query labels per prompt. Every evaluation used the final update.","",
        "On each of 24 fresh evaluation curves, all configurations, seeds and context counts used the same 20 independently randomized physical query starts. Every query had 300 control ticks at 20 Hz. Q1–Q3 and Q4 each have 12 curves and 240 physical starts. The native criterion is at least 90% T overlap and includes orientation. Center distance alone does not measure alignment.","",
        "The main sweep nests the first 0 through 20 one-second teacher nudges. Waypoints are the midpoints of equal arc-length intervals and approach the target. More context therefore also supplies a closer landmark. The three teacher policies have different native success rates. The script is synthetic demonstration data.","",
        state_description + " The single-camera PPO is Clifford’s frozen 15-second precision checkpoint. Their prior training histories differ. The 15-second supervision and evaluation budgets match for the three ICL students. Q4 is a held-out quadrant for these students. Teacher development included Q4.","",
        "Success and distance graphics include 95% percentile intervals from 2,000 paired resamples of training seeds and target curves. Q1–Q3 resampling preserves quadrant representation. Each curve keeps all its matched query starts. Intervals for neighboring counts are pointwise. A separate wrong-target check at 1, 10 and 20 demos substitutes a different target from the same quadrant.","",
        "Student metrics and paired source differences include every dose. Positive distance gain refers to a reduction in final distance. The raw rollout array axes are context count, training seed, target index and query start. The support geometry table records actual physical start, final visible position and post-clip position. Files with teacher reference scores use the identical query starts.","",
        "| Split | Student | Reached 0 / 1 / 10 / 20 (%) | Finished 0 / 1 / 10 / 20 (%) | Final distance 0 / 20 (cm) |",
        "|---|---|---|---|---|"]
    for split in SPLITS:
        for src in SOURCES:
            def show(metric,ks):
                return " / ".join(f'{next(r["mean"] for r in measurements if (r["split"],r["source"],r["condition"],r["demonstrations"],r["metric"])==(split,src,"matched",k,metric)):.1f}' for k in ks)
            md.append(f'| {split} | {LABEL[src]} | {show("reached_percent",(0,1,10,20))} | {show("finished_percent",(0,1,10,20))} | {show("finish_cm",(0,20))} |')
    md.extend(["","| Split | Goal-aware teacher | Reached at least once (%) | At goal after 15 s (%) |",
               "|---|---|---|---|"])
    for split in SPLITS:
        for src in SOURCES:
            selected={r["metric"]:r["mean"] for r in teacher_rows if r["source"]==src and r["split"]==split}
            md.append(f'| {split} | {LABEL[src]} | {selected["reached_percent"]:.1f} | {selected["finished_percent"]:.1f} |')
    (REPORT/"README.md").write_text("\n".join(md)+"\n")
    write_json(REPORT/"protocol_and_training.json",dict(training=manifest,checkpoint_state_ppo=str(state_weights),
               checkpoint_camera_ppo=str(CAMERA_CHECKPOINT),script="FiveSecondFeedbackPushT / FiveSecondPandaStick",
               checkpoint_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (state_weights,CAMERA_CHECKPOINT)},
               jimmy_original_checkpoint=original_checkpoint,
               jimmy_original_episode_seconds=original_seconds,simulation_backend="physx_cuda native FP32",
               camera_marker_test=json.loads((OUT/"camera_goal_mask_audit.json").read_text()),
               clip_control_ticks=20,clip_samples=CLIP_TIMES.tolist(),query_control_ticks=300,control_hz=20,
               main_rollouts=3*3*21*24*20,wrong_target_rollouts=3*3*3*24*20,teacher_rollouts=3*24*20,
               data_budget_per_arm=dict(full_query_steps=432000,support_rollout_steps=48000,retained_support_pairs=28800),
               goal_curves=json.loads((OUT/"design.json").read_text())))
    files=sorted(p for p in REPORT.iterdir() if p.is_file() and p.suffix not in (".zip",".tmp"))
    if SOURCES[0] in STATE_15S:
        files.append(OUT/SOURCES[0]/"teacher.json")
        if SOURCES[0] == REPLICA:
            files += [OUT/REPLICA/"protocol.json", OUT/REPLICA/"eval"/"selection.json"]
    with zipfile.ZipFile(REPORT/"bundle.tmp","w",compression=zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        for p in files:
            z.write(p,p.name)
    (REPORT/"bundle.tmp").replace(REPORT/"maniskill_icl_results.zip")
    publish_latest(REPORT/"maniskill_icl_figures.pdf","latest_matched_figures.pdf")
    publish_latest(REPORT/"maniskill_icl_results.zip","latest_matched_results.zip")
    print("Wrote",REPORT,flush=True)


if __name__=="__main__":
    args=sys.argv[1:]
    if args[:1] in (["--run-b"], ["--reproduction"]):
        SOURCES=(REPLICA if args[0]=="--reproduction" else JIMMY_15S, "camera", "script")
        REPORT=OUT/SOURCES[0]/"report"
        args=args[1:]
    if args==["geometry"]:
        REPORT.mkdir(parents=True,exist_ok=True)
        fig=picture_layout()
        fig.savefig(REPORT/"evaluation_curves.png",dpi=175)
        plt.close(fig)
    elif args==["first-seed"]:
        interim_figures(SEEDS[:1])
    elif args==["two-seeds"]:
        interim_figures(SEEDS[:2])
    elif not args:
        produce()
    else:
        raise SystemExit("Use fair_report.py [geometry|first-seed|two-seeds]")

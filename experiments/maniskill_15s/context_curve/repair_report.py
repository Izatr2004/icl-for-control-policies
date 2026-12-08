"""Audit paired queries, summarize frozen checkpoints, and draw the direct-script curves."""
import argparse
import csv
import json
import numpy as np
import torch
from protocol import ROOT, TIMES, groups, group_file, hidden, write_json
from repair_confirmation import BASE, STARTS, SUPPORT, fresh_groups, path as fresh_path
from repair_policy import LAGS, MotorTransformer, describe
from repair_schedule import REPAIR
from report import ci
from schedule import SEEDS

OUT = REPAIR/"reports"
NAMES = {"original":"Original motor transformer", "chunk":"Repair on CPU demonstrations",
         "native":"Repair on GPU demonstrations", "confirmation":"Fresh confirmation"}
COLORS = {"original":"#626a76","chunk":"#086598","native":"#087c53"}


def trial(variant,seed,split,k,condition):
    f=f"{condition}-{k:02d}.npz"
    if variant=="confirmation":
        return BASE/"test"/f"seed-{seed}"/split/f
    if variant=="original":
        return ROOT/"evaluation"/"native-fp32"/"script"/f"seed-{seed}"/split/f
    return REPAIR/variant/f"seed-{seed}"/"test"/split/f


def outcome(variant,split,k,cond):
    base_goals=list(g for g in (fresh_groups() if variant=="confirmation" else groups()) if g.split==split)
    gs=np.array([g.quadrant for g in base_goals])
    dist,finished,reached,overlap,start,seeds,orders=[],[],[],[],[],[],[]
    for seed in SEEDS:
        with np.load(trial(variant,seed,split,k,cond)) as d:
            g,s=d["goal_index"],d["support_goal_index"]
            np.testing.assert_array_equal(gs[g],gs[s])
            if k:
                assert np.all(s!=g) if cond=="wrong" else np.array_equal(s,g)
            n=STARTS if variant=="confirmation" else 16
            np.testing.assert_array_equal(g,np.repeat(np.arange(len(gs)),n))
            qstarts=SUPPORT if variant=="confirmation" else 24
            ref=np.concatenate([goal.seed+np.arange(qstarts,qstarts+n) for goal in base_goals])
            np.testing.assert_array_equal(d["query_seed"],ref)
            order=d["support_episode_order"]
            assert order.shape==(len(g),k) and (not k or np.all(np.diff(np.sort(order,axis=-1),axis=-1)>0))
            assert np.array_equal(d["finished"],d["overlap"]>=.9)
            if variant=="original":
                dist.append(100*d["finish_m"]);start.append(100*d["start_m"])
            else:
                dist.append(d["finish_cm"]);start.append(d["start_cm"])
            finished.append(d["finished"]);reached.append(d["reached"]);overlap.append(d["overlap"])
            seeds.append(d["query_seed"]);orders.append(order)
    reshape=lambda a:np.stack(a).reshape(len(SEEDS),len(gs),n)
    return dict(dist=reshape(dist),start=reshape(start),fin=reshape(finished).astype(float),
                reached=reshape(reached),overlap=reshape(overlap),seeds=np.stack(seeds),order=np.stack(orders))


def save_csv(name,rows):
    dest=OUT/name
    tmp=dest.with_suffix(".tmp")
    with tmp.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    tmp.replace(dest)


def paired_curves():
    rows,effects=[],[]
    for variant in NAMES:
        fresh=variant=="confirmation"
        for split in (("fresh-id","fresh-q4") if fresh else ("id","q4")):
            base=outcome(variant,split,0,"none")
            prev={"correct":base,"wrong":base}
            one=None
            for k in ((0,1,20) if fresh else range(21)):
                current={}
                for cond in (("correct","wrong") if k else ("none",)):
                    d=outcome(variant,split,k,cond) if k else base
                    np.testing.assert_array_equal(d["seeds"],base["seeds"])
                    np.testing.assert_allclose(d["start"],base["start"],atol=.001)
                    gain=base["dist"]-d["dist"]
                    marginal=prev[cond]["dist"]-d["dist"] if k else None
                    if k:
                        prefix=prev[cond]["order"]
                        np.testing.assert_array_equal(d["order"][...,:prefix.shape[-1]],prefix)
                        prev[cond]=d
                    rows.append(dict(variant=variant,split=split,demos=k,condition=cond,
                                unique_starts=d["dist"].size//len(SEEDS),training_seeds=len(SEEDS),rollouts=d["fin"].size,
                                reached=int(d["reached"].sum()),finished=int(d["fin"].sum()),
                                finish_pct=100*d["fin"].mean(),mean_overlap=d["overlap"].mean(),
                                start_cm=d["start"].mean(),finish_cm=d["dist"].mean(),median_finish_cm=np.median(d["dist"]),
                                gain_over_zero_cm=gain.mean(),gain_over_zero_per_demo_cm=gain.mean()/k if k else None,
                                progress_per_demo_cm=(d["start"]-d["dist"]).mean()/k if k else None,
                                marginal_gain_cm=marginal.mean() if k and (not fresh or k==1) else None))
                    current[cond]=d
                if not k:
                    continue
                right,wrong=current["correct"],current["wrong"]
                np.testing.assert_array_equal(right["order"],wrong["order"])
                if k==1:
                    one=right
                comparisons=[("wrong",wrong),("none",base)]
                if k>1:
                    comparisons.append(("one_correct",one))
                for label,control in comparisons:
                    ds=100*(right["fin"]-control["fin"])
                    dd=control["dist"]-right["dist"]
                    dl,du=ci(ds);ll,ul=ci(dd)
                    effects.append(dict(variant=variant,split=split,demos=k,control=label,
                        finish_gain_pp=ds.mean(),finish_ci_low=dl,finish_ci_high=du,
                        correct_only=int((ds>0).sum()),control_only=int((ds<0).sum()),
                        distance_gain_cm=dd.mean(),distance_ci_low=ll,distance_ci_high=ul))
    save_csv("distance-by-demo.csv",rows)
    save_csv("paired-effects.csv",effects)
    return rows,effects


@torch.inference_mode()
def audit():
    spec=json.loads((BASE/"selection.json").read_text())
    g=next(g for g in groups() if g.split=="train")
    with np.load(group_file("script",g)) as f:
        raw=f["obs"][:3].copy();act=f["action"][:2,TIMES]
    changed=raw.copy()
    changed[:,:,21:24]=np.array([.42,-.31,.78],dtype=np.float32)
    states=torch.from_numpy(hidden(raw))
    altered=torch.from_numpy(hidden(changed))
    assert torch.equal(states,altered)
    zero=0.
    for source in spec["candidates"].values():
        for selected in source:
            model=MotorTransformer().eval()
            ck=torch.load(selected["weights"],map_location="cpu",weights_only=True)
            model.load_state_dict(ck["model"])
            def predict(obs):
                tokens=describe(obs[:2,TIMES].unsqueeze(0),torch.from_numpy(act).unsqueeze(0))
                anchor=model.context(tokens)
                h=obs[2, 40-np.array(LAGS)].unsqueeze(0)
                return model.act(h,anchor,selected["validation"]["mode"])
            delta=(predict(states)-predict(altered)).abs().max().item()
            assert delta==0.
            zero=max(zero,delta)
    training=0;quiet=0; cpu_ok=0;gpu_ok=0
    for g in (g for g in groups() if g.split=="train"):
        with np.load(group_file("script",g)) as a,np.load(REPAIR/"gpu-feedback"/"data"/(g.key+".npz")) as b:
            np.testing.assert_array_equal(a["seed"],b["seed"])
            training+=a["action"].shape[0]*a["action"].shape[1]
            quiet+=int((np.linalg.norm(a["action"],axis=-1)<.05).sum())
            cpu_ok+=int((a["overlap"][:,-1]>=.9).sum());gpu_ok+=int((b["overlap"][:,-1]>=.9).sum())
    old_groups=groups()
    new_groups=fresh_groups()
    old_coords={g.xy for g in old_groups}
    new_coords={g.xy for g in new_groups}
    assert len(new_coords)==len(new_groups) and old_coords.isdisjoint(new_coords)
    old_seeds={g.seed+i for g in old_groups for i in range(g.episodes)}
    fresh_seeds={g.seed+i for g in new_groups for i in range(SUPPORT+STARTS)}
    assert old_seeds.isdisjoint(fresh_seeds) and len(fresh_seeds)==len(new_groups)*(SUPPORT+STARTS)
    ceilings={}
    for split in ("fresh-id","fresh-q4"):
        finished,total=0,0
        for g in (g for g in fresh_groups() if g.split==split):
            with np.load(fresh_path("data",g)) as f:
                success=f["overlap"][SUPPORT:,-1]>=.9
                finished+=int(success.sum());total+=len(success)
        ceilings[split]={"finished":finished,"n":total}
    write_json(OUT/"audit.json",dict(hidden_goal_action_max_difference=zero,
                distinct_fresh_goals=len(new_coords),distinct_fresh_seeds=len(fresh_seeds),
                train_frames=training,near_zero_frames=quiet,near_zero_fraction=quiet/training,
                matching_training_episodes=training//300,training_teacher_finishes_cpu=cpu_ok,
                training_teacher_finishes_gpu=gpu_ok,fresh_teacher_ceilings=ceilings))
    return ceilings


def draw(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    fig,axs=plt.subplots(2,2,figsize=(10,6.9),sharex=True,layout="constrained")
    for j,(split,label) in enumerate((("id","Unseen Q1–Q3 goals"),("q4","Held-out Q4 goals"))):
        for variant,color in COLORS.items():
            for cond,style in (("correct","-"),("wrong","--")):
                use=[r for r in rows if r["split"]==split and r["variant"]==variant and r["condition"] in ("none",cond)]
                ks=[r["demos"] for r in use]
                axs[0,j].plot(ks,[r["finish_pct"] for r in use],ls=style,color=color,linewidth=1.8)
                axs[1,j].plot(ks,[r["finish_cm"] for r in use],ls=style,color=color,linewidth=1.8)
        axs[0,j].set_title(label);axs[1,j].set_xlabel("Distinct demonstrations")
        for ax in axs[:,j]:
            ax.set_xticks([0,4,8,12,16,20]);ax.grid(alpha=.2)
    axs[0,0].set_ylabel("Successful finishes (%)");axs[1,0].set_ylabel("Mean final distance (cm)")
    for a,b in axs:
        mx=max(a.get_ylim()[1],b.get_ylim()[1]);a.set_ylim(0,mx);b.set_ylim(0,mx)
    handles=[Line2D([0],[0],color=c,label=NAMES[v]) for v,c in COLORS.items()]
    handles += [Line2D([0],[0],color="#202020",linestyle=s,label=l) for s,l in (("-","Correct goal"),("--","Wrong goal"))]
    fig.suptitle("ManiSkill Push-T · students trained directly on scripted demonstrations")
    fig.legend(handles=handles,loc="outside lower center",ncol=3,frameon=False,fontsize=9)
    fig.savefig(OUT/"context-curve.png",dpi=160)
    plt.close(fig)


def report():
    OUT.mkdir(parents=True,exist_ok=True)
    rows,effects=paired_curves()
    ceilings=audit()
    draw(rows)
    spec=json.loads((BASE/"selection.json").read_text())
    text=["# ManiSkill Push-T with direct scripted demonstrations","",
          "Each frozen student predicts seven native joint actions over 15 seconds. Success requires at least 90% T overlap at the deadline. Training and model selection use separate Q1–Q3 goals. The entries pool three training seeds on shared physical starts.","",
          "| Student and evaluation | Region | No demos | 20 wrong | 20 correct | Correct minus wrong, pp (paired 95% interval) |",
          "|---|---|---:|---:|---:|---:|"]
    for v in NAMES:
        for split in (("fresh-id","fresh-q4") if v=="confirmation" else ("id","q4")):
            selected=[r for r in rows if r["variant"]==v and r["split"]==split]
            table=[next(r for r in selected if r["demos"]==k and r["condition"]==c) for k,c in ((0,"none"),(20,"wrong"),(20,"correct"))]
            e=next(e for e in effects if e["variant"]==v and e["split"]==split and e["demos"]==20 and e["control"]=="wrong")
            counts=" | ".join(f"{r['finished']}/{r['rollouts']}" for r in table)
            text.append(f"| {NAMES[v]} | {'Q4' if 'q4' in split else 'Q1–Q3'} | {counts} | {e['finish_gain_pp']:+.1f} ({e['finish_ci_low']:.1f}, {e['finish_ci_high']:.1f}) |")
    text.extend(["","### One and twenty demonstrations on fresh targets","",
        "| Goals | Finishes with one correct | Finishes with 20 correct | Reaches with 20 correct | Mean final distance, empty / one / twenty (cm) | Gain from one to 20, pp (paired 95% interval) |",
        "|---|---:|---:|---:|---:|---:|"])
    for split in ("fresh-id","fresh-q4"):
        rr=[r for r in rows if r["variant"]=="confirmation" and r["split"]==split]
        zero,one,twenty=[next(r for r in rr if r["demos"]==k and r["condition"]==c)
                         for k,c in ((0,"none"),(1,"correct"),(20,"correct"))]
        e=next(e for e in effects if e["variant"]=="confirmation" and e["split"]==split and e["demos"]==20 and e["control"]=="one_correct")
        n=one["rollouts"]
        text.append(f"| {'Q4' if 'q4' in split else 'Q1–Q3'} | {one['finished']}/{n} | {twenty['finished']}/{n} | {twenty['reached']}/{n} | {zero['finish_cm']:.2f} / {one['finish_cm']:.2f} / {twenty['finish_cm']:.2f} | {e['finish_gain_pp']:+.1f} ({e['finish_ci_low']:.1f}, {e['finish_ci_high']:.1f}) |")
    replay=json.loads((REPAIR/"replay.json").read_text())
    feedback=json.loads((REPAIR/"gpu-feedback"/"validation.json").read_text())
    end=replay["replay_by_tick"]["300"]
    quiet=100*json.loads((OUT/"audit.json").read_text())["near_zero_fraction"]
    text.extend(["","### Motor imitation and simulator transfer","",
        f"The same 72 validation starts gave {end['cpu_above_threshold']} CPU-script finishes, {end['gpu_above_threshold']} finishes when replaying those commands open-loop on GPU, and {feedback['finished']} finishes when the script observed GPU physics and updated its command every tick. Actions with L2 norm below 0.05 accounted for {quiet:.1f}% of the original training frames. The repair changed the demonstrations' encoding, motor training and checkpoint selection together. [Replay](../replay.json) · [Live script](../gpu-feedback/validation.json)"])
    text.extend(["",f"The independent confirmation used {NAMES[spec['selected']]} and 24 newly sampled target locations. The live GPU script finished {ceilings['fresh-id']['finished']}/{ceilings['fresh-id']['n']} Q1–Q3 starts and {ceilings['fresh-q4']['finished']}/{ceilings['fresh-q4']['n']} Q4 starts with access to the goal. The confirmation used separate support trajectories and eight query starts per goal.","",
        "The repair uses an endpoint-aware transformer over demonstration traces, four causal query observations, extra sampling of moving commands, and joint-action and future-tip training targets. Validation selected the joint-action readout and checkpoint on 72 closed-loop starts for each seed. Both training datasets used the same 1,440 physical starts, script decisions with live feedback, and training budget. The original benchmark retained its CPU-script supports for both repairs. Fresh confirmation used live GPU-script supports. Cluster bootstrap intervals resample training seeds and entire goals together, preserving paired starts.","",
        "[All demo counts and distances](distance-by-demo.csv) · [Paired effects and uncertainty](paired-effects.csv) · [Context curves](context-curve.png) · [Goal-visibility and data audit](audit.json) · [Frozen selection](../confirmation/selection.json) · [Final queue status](../jobs/finish/status.json)"])
    (OUT/"results.md").write_text("\n".join(text)+"\n")


if __name__=="__main__":
    torch.set_num_threads(1)
    parser=argparse.ArgumentParser()
    parser.add_argument("--audit-only",action="store_true")
    if parser.parse_args().audit_only:
        OUT.mkdir(parents=True,exist_ok=True)
        audit()
    else:
        report()

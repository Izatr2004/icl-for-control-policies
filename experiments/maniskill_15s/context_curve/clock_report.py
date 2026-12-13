"""Paired analyses for the standardized students. Run from the project root."""
import csv
import subprocess
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

import approach_report as ar
from approach_data import matched_demos
from clock_eval import (ROOT, SOURCES, CLOCK, NEW, SPLITS, SEEDS, TIMES, path, nudge,
                        JIMMY_15S, OUT, audit, design)
from protocol import write_json

DEST = ROOT / "report"
BASE = OUT / JIMMY_15S
SCHEMES = ("clock","prefix","fixed","nudges")
DISPLAY = {JIMMY_15S:"State PPO · Run B", "camera":"Camera PPO", "script":"Direct script",
           "clock":"Full 15 seconds", "prefix":"Growing prefix", "fixed":"Fixed 12 pairs", "nudges":"Nudges"}
COLOR = {JIMMY_15S:"#2057A2", "camera":"#B34416", "script":"#00795D",
         "clock":"#5342A4", "prefix":"#027F89", "fixed":"#AF5210"}
REGION = {"id":"Q1–Q3   /   New targets", "q4":"Q4   /   Held-out targets"}
METRICS = ("reach_pct","finish_pct","distance_cm")
GAINS = ("reach_gain_pp","finish_gain_pp","distance_gain_cm")
TITLES = ("Reached at least once", "At goal after 15 seconds", "Final XY distance")
CONTRAST = ("reach_diff_pp","finish_diff_pp","distance_reduction_cm")


def condition(scheme, k):
    if scheme == "clock":
        return CLOCK[k]
    if scheme == "nudges":
        return f"matched-{k:02d}"
    return f"{scheme}-{k:02d}" if k else "zero"


def stats(x, keep, weights, keys):
    # ar.summary expects [finish, reach, distance] whereas this report leads with reach.
    values = ar.summary(x[:,[1,0,2]], keep, weights)
    return {name+s: values[metric+s] for name,metric in zip(keys,METRICS) for s in ("","_lo","_hi")}


def difference(a,b):
    diff = a-b
    diff[:,2] *= -1
    return diff


def load(src, split, keep, raw, index):
    keys = list(dict.fromkeys(condition(s,k) for s in SCHEMES for k in range(21)))
    assert len(keys)==74
    arrays = {}
    for key in keys:
        values = []
        standard = key.startswith("matched")
        for seed in SEEDS:
            f = nudge(src,seed,split,"matched",int(key[-2:])) if standard else path(src,seed,split,key)
            with np.load(f) as d:
                a = np.stack((d["reached"],d["finished"],d["finish_m"])).astype(float)*100
                assert np.isfinite(a).all() and np.all(a[1] <= a[0])
                values.append(a)
                ids,seeds,xy = d["goal_index"],d["query_seed"],d["goal_xy"]
                starts = d["start_m"]
                support = [""]*240 if standard else d["support_seed"]
                ok = keep if key.startswith(("prefix","fixed")) else np.ones(240,bool)
                for i in np.flatnonzero(ok):
                    raw.writerow((src,split,seed,key,ids[i],seeds[i],*xy[i],support[i],int(keep[i]),
                                  int(a[0,i]>0),int(a[1,i]>0),100.*starts[i],a[2,i]))
                index.append(dict(student=src,region=split,seed=seed,condition=key,
                                  source_file=str(f),sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
                                  query_sha256=str(d["query_state_sha256"]),
                                  prompt_sha256="" if standard else str(d["prompt_sha256"]),
                                  max_reset_error=float(d["reset_max_error"])))
        arrays[key] = np.stack(values)
    return arrays


def exposure():
    """Post-action overlap at t-1 describes the observed state in pair t."""
    rows = []
    for split in SPLITS:
        for src in SOURCES:
            demo = matched_demos(src, split)
            obs = demo["obs"][:,TIMES]
            dist = 100*np.linalg.norm(obs[...,21:23]-obs[...,24:26], axis=-1)
            # The physical resets are far from the goal. No post-action t=-1 index.
            assert dist[:,0].min() > 8
            aligned = np.column_stack((np.zeros(12,bool),demo["overlap"][:,TIMES[1:]-1] >= .9))
            for goal in range(12):
                for slot,t in enumerate(TIMES):
                    rows.append(dict(student=src, region=split, goal_index=goal, support_seed=demo["seed"][goal],
                                     slot=slot+1, tick=t, seconds=t/20, aligned=int(aligned[goal,slot]),
                                     xy_cm=dist[goal,slot]))
    ar.csv_file(DEST/"teacher_exposure.csv",rows)


def analyse():
    DEST.mkdir(parents=True, exist_ok=True)
    exposure()
    metrics, gains, comparisons, seeds, index, support = [],[],[],[],[],[]
    records = json.loads((ROOT/"validation.json").read_text())
    with (DEST/"raw_trials.csv").open("w", newline="") as out:
        raw = csv.writer(out)
        raw.writerow("student region seed condition goal_index query_seed goal_x_m goal_y_m support_seed common_eligible reached finished start_cm distance_cm".split())
        for split in SPLITS:
            _, query = design(split)
            gids = query["goal_index"]
            panels = [r for r in records if r["region"] == split]
            eligible = np.logical_and.reduce([r["eligible"] for r in panels])
            for goal, ok in enumerate(eligible):
                p = [r for r in panels if r["seed"] == SEEDS[0]]
                support.append(dict(region=split,goal_index=goal,common_eligible=int(ok),
                                    support_seed=p[0]["support_seed"][goal],
                                    **{r["student"]+"_first_hit":r["first_hit"][goal] for r in p}))
            cohorts = {"all":np.ones_like(gids, bool),"aligned":eligible[gids]}
            weights = {c:ar.bootstrap_weights(split,gids,mask) for c,mask in cohorts.items()}
            for src in SOURCES:
                arrays = load(src,split,cohorts["aligned"],raw,index)
                for scope,keep in cohorts.items():
                    w = weights[scope]
                    base = dict(student=src,region=split,sample=scope,targets=int(keep.sum()//20),
                                starts=int(keep.sum()),trials=int(keep.sum()*len(SEEDS)))
                    for scheme in (("clock","nudges") if scope=="all" else ("clock","prefix","fixed")):
                        zero = arrays[condition(scheme,0)]
                        for k in range(21):
                            key = condition(scheme,k)
                            x = arrays[key]
                            info = dict(**base,scheme=scheme,k=k,condition=key)
                            metrics.append(dict(**info,reaches=int(np.count_nonzero(x[:,0,keep])),
                                                finishes=int(np.count_nonzero(x[:,1,keep])),
                                                **stats(x,keep,w,METRICS)))
                            delta = difference(x,zero)
                            gains.append(dict(**info,**stats(delta,keep,w,GAINS)))
                            for i,seed in enumerate(SEEDS):
                                seeds.append(info | dict(seed=seed,trials=int(keep.sum())) |
                                             dict(zip(METRICS,x[i][:,keep].mean(1))) |
                                             dict(zip(GAINS,delta[i][:,keep].mean(1))))
                    if scope == "aligned":
                        for scheme in ("prefix","fixed"):
                            for k in range(21):
                                dx = difference(arrays[CLOCK[k]], arrays[condition(scheme,k)])
                                comparisons.append(dict(**base,scheme=scheme,k=k,**stats(dx,keep,w,CONTRAST)))
                print("Paired",src,split)
    assert len(metrics)==len(gains)==630 and len(comparisons)==252 and len(index)==1332
    for name,rows in (("metrics",metrics),("gains_vs_zero",gains),("clock_vs_approach",comparisons),
                      ("per_seed",seeds),("trial_manifest",index),("eligibility",support)):
        ar.csv_file(DEST/(name+".csv"),rows)
    ar.csv_file(DEST/"clock_mapping.csv", [dict(k=k,seconds=k*.75,cutoff_exclusive=k*15,
                condition=key,visible_pairs=int((TIMES<k*15).sum()),
                ticks=" ".join(map(str,TIMES[TIMES<k*15])),reused_control=key in ("zero","original"))
                for k,key in enumerate(CLOCK)])
    return metrics,gains,comparisons

INK, MUTED, GRID, ACCENT = "#152E42","#445D70","#DDE5EA","#006E69"


def page(pdf, fig, name):
    folder = DEST/"figures"
    folder.mkdir(exist_ok=True)
    pdf.savefig(fig)
    fig.savefig(folder/(name+".pdf"))
    fig.savefig(folder/(name+".png"), dpi=225)
    plt.close(fig)


def heading(fig, number, title, subtitle):
    fig.text(.072,.951,"MANISKILL PUSH-T     /     IN-CONTEXT CONTROL                                          ",
             color=ACCENT,weight="bold",size=9)
    fig.text(.952,.951,f"RUN B      /      {number:02d}",ha="right",color=MUTED,size=9,weight="bold")
    fig.text(.07,.899,title,size=21,weight="bold")
    fig.text(.072,.863,subtitle,color=MUTED,size=10.4)


def footer(fig, sentence):
    fig.add_artist(Line2D([.072,.953],[.083,.083],transform=fig.transFigure,color=GRID,lw=1))
    fig.text(.072,.053,sentence,color=INK,size=9.4)
    fig.text(.072,.028,"Pointwise 95% paired bootstrap intervals   /   3,000 draws of targets and training seeds   /   Rare events can give narrow intervals.",
             color=MUTED,size=8.6)


def endpoint_page(pdf, metrics, effects):
    fig = plt.figure(figsize=(12,9))
    heading(fig,1,"Does seeing the full episode improve final success?",
            "Final success at 20/20 on the same eligible starts. The growing prefix ends at first alignment. The full episode retains later behavior.")
    left = .072
    positions = [.35,.471,.591,.815]
    for x, label in zip([left]+positions,["STUDENT","FULL 15 S","GROWING","FIXED 12","FULL − GROWING   /   PP  [95% CI]"]):
        fig.text(x,.792,label,size=9,color=MUTED,weight="bold",ha="left" if x==left else "center")
    for j, split in enumerate(SPLITS):
        top = .739-.302*j
        first = next(r for r in effects if r["region"]==split)
        fig.add_artist(plt.Rectangle((left,top-.013),.88,.043,transform=fig.transFigure,fc="#EDF4F5",ec="none"))
        fig.text(left+.009,top,REGION[split],size=11,color=ACCENT,weight="bold")
        fig.text(.94,top,f'{first["targets"]} targets   /   {first["trials"]} trials per student and condition',
                 ha="right",size=9.3,color=MUTED)
        for i,src in enumerate(SOURCES):
            y = top-.067*(i+1)
            fig.text(left+.009,y,DISPLAY[src],weight="bold",size=11.5,color=COLOR[src])
            for x,scheme in zip(positions,SCHEMES[:3]):
                row = next(r for r in metrics if r["student"]==src and r["region"]==split and
                           r["scheme"]==scheme and r["sample"]=="aligned" and r["k"]==20)
                fig.text(x,y,f'{row["finish_pct"]:.2f}%',ha="center",size=12)
                fig.text(x,y-.021,f'{row["finishes"]} / {row["trials"]}',ha="center",size=8.5,color=MUTED)
            e = next(r for r in effects if r["student"]==src and r["region"]==split and r["scheme"]=="prefix" and r["k"]==20)
            fig.text(positions[3],y,f'{e["finish_diff_pp"]:.2f}   [{e["finish_diff_pp_lo"]:.2f}, {e["finish_diff_pp_hi"]:.2f}]',
                     ha="center",size=11.5)
    fig.text(left,.148,"Reading the figures",size=11,weight="bold",color=ACCENT)
    fig.text(left,.116,"Pages 2–11 compare students. Pages 12–20 compare the three continuous prompts within each student.",size=10.5)
    footer(fig,"Success requires ≥90% overlap at the deadline. A smaller XY gap alone does not establish alignment. PP means percentage points.")
    page(pdf,fig,"01_final_success")


def curves(pdf, number, rows, keys, title, subtitle, sample, scheme=None, student=None):
    fig, axes = plt.subplots(3,2,figsize=(12,9))
    fig.subplots_adjust(left=.093,right=.947,top=.721,bottom=.157,hspace=.39,wspace=.17)
    heading(fig, number, title, subtitle)
    lines = {}
    is_diff = keys == CONTRAST
    arms = SOURCES if scheme else (("prefix","fixed") if is_diff else SCHEMES[:3])
    for idx,arm in enumerate(arms):
        label = ("Full − " + DISPLAY[arm].lower()) if is_diff else DISPLAY[arm]
        lines[arm] = dict(label=label,color=COLOR[arm],ls=("-","--","-.")[idx],
                          marker=("o","s","^")[idx],lw=1.7,ms=(5.5,4,3.2)[idx],mew=.9,mfc="white")
    fig.legend(handles=[Line2D([],[],**style) for style in lines.values()],
               loc="center",bbox_to_anchor=(.51,.815),ncol=len(arms),frameon=False,
               handlelength=3,columnspacing=3,fontsize=10)
    for j,split in enumerate(SPLITS):
        ax = axes[0,j]
        right = ax.get_position().x1
        left = ax.get_position().x0
        for arm in arms:
            panel = [r for r in rows if r["student"]==(student or arm) and r["scheme"]==(scheme or arm)
                     and r["sample"]==sample and r["region"]==split]
            assert [r["k"] for r in panel] == list(range(21))
            for i,key in enumerate(keys):
                ax = axes[i,j]
                x = np.arange(21)
                vals = [[r[key+s] for r in panel] for s in ("","_lo","_hi")]
                ax.fill_between(x,vals[1],vals[2],color=COLOR[arm],alpha=.12,lw=0)
                ax.plot(x,vals[0],**lines[arm])
        fig.text(left,.764,REGION[split],color=INK,size=12,weight="bold")
        fig.text(right,.764,f'{panel[0]["targets"]} targets  ·  {panel[0]["trials"]} trials',ha="right",color=MUTED,size=9.2)
    for i,pair in enumerate(axes):
        lo = min(0,*(a.dataLim.ymin for a in pair))
        hi = max(0,*(a.dataLim.ymax for a in pair))
        span = max(hi-lo,.5)
        if hi-lo < .5:
            hi=lo+.5
        for j,ax in enumerate(pair):
            if keys==METRICS:
                ylabel = TITLES[i] + (" (%)" if i<2 else " (cm)")
            else:
                ylabel = ("Reach", "Finish", "XY")[i] + ((" difference" if is_diff else " gain")+" (pp)" if i<2 else " reduction (cm)")
            ax.set_ylabel(ylabel,fontsize=9.4,labelpad=8)
            ax.set_xlim(-.25,20.25)
            ax.set_ylim(lo-.055*span, hi+.085*span)
            ax.set_xticks(np.arange(0,21,2))
            ax.set_xticks(np.arange(21),minor=True)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5,steps=[1,2,2.5,5,10]))
            ax.tick_params(axis="both",colors=MUTED,labelsize=8.7,length=0,pad=4)
            ax.tick_params(axis="x",which="minor",length=2,color="#98ACBB")
            ax.grid(axis="y",lw=.65,c=GRID)
            ax.set_axisbelow(True)
            ax.axhline(0,color="#91A5B5",lw=.85,zorder=1)
            ax.spines[:].set_visible(False)
            if i!=2:
                ax.tick_params(labelbottom=False)
            else:
                ax.set_xlabel("Independent one-second clips" if scheme=="nudges" else "Demonstration fraction  (k / 20)",size=10,labelpad=5)
    sentence = {METRICS:"Higher success rates and smaller final XY distances indicate better performance. All 21 points are measured or reused from identical prompts.",
                GAINS:"Positive values indicate improvement over the same zero-context trials. Success gains are in percentage points (pp).",
                CONTRAST:"Positive values favor the full 15-second clock at the same fraction. The two clocks can expose different amounts of physical time."}
    footer(fig,sentence[keys])
    tag = scheme or student
    page(pdf,fig,f"{number:02d}_{tag}_{sample}_{keys[0]}")


def figures(metrics,gains,comparisons):
    plt.rcParams.update({"pdf.fonttype":42,"font.family":"DejaVu Sans","text.color":INK,"axes.labelcolor":INK})
    with PdfPages(DEST/"push_t_continuous_and_nudges.pdf",metadata={"Title":"ManiSkill Push-T | Run B · Context evaluation"}) as pdf:
        endpoint_page(pdf,metrics,comparisons)
        n = 2
        for scheme,scope,title,note in [
            ("clock","all","Full episode · All assignments","Each step reveals 0.75 s. Only original pairs strictly before the cutoff are visible. Holding behavior remains in the demonstration."),
            ("clock","aligned","Full episode · Matched targets","The same clock on targets with a visible first alignment for every teacher. Identical adjacent prompts reuse one rollout."),
            ("prefix","aligned","First alignment · Growing prefix","Each step adds one observation and action to the reset pair. The 20/20 prompt contains 21 pairs through first alignment."),
            ("fixed","aligned","First alignment · Fixed 12 pairs","After zero context, 12 pairs span the visible segment through the current cutoff. Early prompts can repeat frames."),
            ("nudges","all","Independent one-second nudges","Each additional clip starts nearer the goal on a standard waypoint curve. The horizontal axis counts separate clips.")]:
            for rows,keys,suffix in [(metrics,METRICS,""),(gains,GAINS," · Gains vs zero")]:
                curves(pdf,n,rows,keys,title+suffix,note,scope,scheme=scheme)
                n+=1
        for src in SOURCES:
            for rows,keys,suffix in [(metrics,METRICS,"Continuous prompts"),(gains,GAINS,"Gains vs zero"),(comparisons,CONTRAST,"Paired differences")]:
                curves(pdf,n,rows,keys,DISPLAY[src]+"   /   "+suffix,
                       "Same target, support reset, teacher trajectory, physical query and model seed. Each fraction uses its own stopping rule.",
                       "aligned",student=src)
                n+=1
        assert pdf.get_pagecount() == 20

def estimate(row,key):
    return f'{row[key]:.2f} [{row[key+"_lo"]:.2f}, {row[key+"_hi"]:.2f}]'


def document(metrics, gains, comparisons):
    parity = []
    for split in SPLITS:
        with (ROOT/f"parity-{split}.csv").open() as f:
            parity.extend(csv.DictReader(f))
    assert len(parity) == 18*52
    error = max(float(r["max_abs_error"]) for r in parity)
    assert error <= 1e-4
    ar.csv_file(DEST/"inference_parity.csv",parity)
    with (ROOT/"future_checks.csv").open() as f:
        checks = list(csv.DictReader(f))
        assert len(checks)==378 and all(r["original"]==r["after_replacing_future"] for r in checks)
    with (BASE/"continuous/replay_checks.csv").open() as f:
        replay = list(csv.DictReader(f))
        assert len(replay)==18 and all(r["equal_prompt_hash"]=="True" for r in replay)
    disagreements = sum(int(r["finish_disagreements"]) for r in replay)
    reach_disagreements = sum(int(r["reach_disagreements"]) for r in replay)
    replay_n = sum(int(r["aligned"]) for r in replay)
    with (DEST/"eligibility.csv").open() as f:
        exclusions = [r for r in csv.DictReader(f) if r["common_eligible"]=="0"]
    excluded = ", ".join(f'{r["region"]}/g{int(r["goal_index"]):03d} (support seed {r["support_seed"]})' for r in exclusions)
    summary = ["# Context and final alignment in ManiSkill Push-T", "",
        "All values describe frozen students. Intervals are paired, pointwise 95% bootstrap intervals. "
        "The full-episode clock and the two approach prompts use the same eligible targets in the first table for each region.",
        ""]
    full = [r for r in metrics if r["scheme"]=="clock" and r["sample"]=="all" and r["k"]==20]
    total, finishes = sum(r["trials"] for r in full), sum(r["finishes"] for r in full)
    summary += [f"Across all assignments, the full 15-second prompt yielded {finishes} finishes in {total:,} attempts. "
                "These three students trained on nudges, so this experiment does not establish why the historical result differed.", ""]
    for region in SPLITS:
        def select(rows, src, scheme, scope="aligned", k=20):
            return next(r for r in rows if r["student"]==src and r["region"]==region and
                        r["sample"]==scope and r["scheme"]==scheme and r["k"]==k)
        summary += ["## "+REGION[region], "", "### Final success at 20/20", "",
                    "| Student | Trials | Full episode % | Growing % | Fixed % | Full minus growing (pp) | Full minus fixed (pp) |",
                    "|---|---:|---:|---:|---:|---:|---:|"]
        for src in SOURCES:
            cells = [DISPLAY[src],str(select(metrics,src,"clock")["trials"])]
            cells += [estimate(select(metrics,src,s),"finish_pct") for s in SCHEMES[:3]]
            cells += [estimate(select(comparisons,src,s),"finish_diff_pp") for s in ("prefix","fixed")]
            summary.append("| "+" | ".join(cells)+" |")
        effect = select(comparisons,JIMMY_15S,"prefix")
        summary += ["", "For the state PPO student, the full episode reduced the final XY gap by "
                    + estimate(effect,"distance_reduction_cm") + " cm relative to the growing prompt.",
                    "","### Outcomes and gains at maximum context","",
                    "| Student | Context | Trials | Reach % | Finish % | XY cm | Reach gain pp | Finish gain pp | XY reduction cm |",
                    "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
        for src in SOURCES:
            for scheme,scope in [("clock","all"),("clock","aligned"),("prefix","aligned"),("fixed","aligned"),("nudges","all")]:
                r = select(metrics,src,scheme,scope)
                g = select(gains,src,scheme,scope)
                label = DISPLAY[scheme] + (" · "+scope if scheme=="clock" else "")
                cells = [DISPLAY[src],label,str(r["trials"])] + [estimate(r,x) for x in METRICS] + [estimate(g,x) for x in GAINS]
                summary.append("| "+" | ".join(cells)+" |")
        summary += [""]
    summary += ["The final XY gap can shrink without meeting the overlap threshold. "
                "A zero count gives a degenerate empirical bootstrap interval and leaves uncertainty about the population rate. "
                "Only three training seeds and one support trajectory per target were observed."]
    (DEST/"SUMMARY.md").write_text("\n".join(summary)+"\n")
    (DEST/"README.md").write_text(f"""# ManiSkill Push-T · Run B

Open push_t_continuous_and_nudges.pdf for the 20-page figure set and SUMMARY.md for paired endpoints. The figures folder contains individual vector PDFs and 225 dpi PNGs.

## Protocol

Each frozen student is a goal-blind 12-layer, 8-head GPT-2 transformer of width 256, trained for 24,000 updates on one source of one-second nudges. Sources are Jimmy’s 15-second simulator-state PPO Run B checkpoint 631, Clifford’s single-camera PPO, and direct synthetic OC-Bench-style demonstrations. The study uses the final checkpoints for seeds 11, 29 and 47. The state and script models see 28 fields after removal of target coordinates. The camera model sees 21 robot fields and 64 × 64 RGB with the target marker hidden. Teacher motion can still indicate the target. No weights were updated. The earlier full-episode-trained student is outside this comparison.

Q1–Q3 are new targets in the training quadrants. Q4 was held out from student training. The evaluation uses 12 targets per region, 20 fixed physical query starts per target and 3 frozen seeds. Every rollout lasts 300 steps at 20 Hz, with BF16 policy inference, native GPU PhysX and a 90% overlap criterion. Reach means at least one qualifying step. Finish requires success at step 300. Distance is final XY center separation in cm. Continuous demonstrations are outside the training context distribution.

- Full clock. The same single support trajectory per source and target is used throughout. Observation and action pairs at ticks {TIMES.tolist()} are visible strictly before 15k for k from 0 through 20. This includes post-alignment behavior. The 13 unique prompts comprise zero, 11 intermediate lengths and the original 12-pair control. Identical prompts reuse outcomes. The 198 new conditions cover 47,520 closed-loop attempts. The zero and full controls reuse their original files after checking physical resets, goals, checkpoint and teacher prompt hashes.
- First alignment. The first visible aligned observation has index h, one after the first action yielding 90% overlap. The existing growing prompt uses ticks floor(jh/20) for j from 0 through k at positive k. The fixed prompt rounds 12 evenly spaced ticks between 0 and floor(kh/20), inclusive. Both preserve the original pre-action pairs at the boundary, with no later frames. All schemes have empty context at k=0. The independent complete replay is a validation control. The plotted endpoint uses prefix-20.
- Nudges. The original separate one-second teacher clips follow the same far-to-near waypoint order for all students. Each contains 12 pairs. Each sweep uses its own measured zero baseline. The original wrong-target controls and report are included in the prior archive.
- Assignment. Support resets are shared across sources, distinct from the student starts and inherited from the earlier three-teacher success screen. Teacher trajectories and first-hit times can differ. One support was selected per target before Run B. The all cohort includes every one of these assignments, including Run B misses. Aligned requires 0 < h < 300 for all three teachers. The same mask applies to every direct contrast, including zero. Excluded from aligned only — {excluded}. The two cohorts overlap and should never be pooled.

## Inference and interpretation

metrics.csv gives counts, means and pointwise 95% limits. gains_vs_zero.csv gives within-start improvements. clock_vs_approach.csv compares the full clock against the named approach at each fraction on the same starts. Its success contrasts are full minus approach in percentage points. Its distance contrast is approach minus full in cm. Positive values favor the full clock. Normalized time is shared across schemes, while elapsed seconds, pair counts and sampling density may differ. This comparison cannot isolate a causal effect of holding behavior.

We use the original continuous estimator for all new figures. Each of 3,000 draws independently resamples training seeds and target clusters with replacement, preserving Q1–Q3 quadrant counts. All starts within a target remain together. The same draws and trial identities are used for paired differences. Ineligible outcomes have zero weight and the denominator uses eligible counts in each draw. Limits are the 2.5th and 97.5th percentiles. The original nudge archive used 2,000 draws, so those limits may differ slightly. The intervals are pointwise and can understate uncertainty for rare successes. Three seeds and few targets limit generalization.

## Validation and files

All 18 endpoint prompt comparisons matched for the independently built first-alignment controls. The original GPU replays disagreed on {disagreements} finish label and {reach_disagreements} reach labels across {replay_n:,} source-specific eligible trials. Equal prompts can still yield different GPU trajectories. Full-clock 20/20 is the saved original by construction, with an independent input digest check. In FP32, {len(parity)*240:,} first actions on restored query observations agreed within 1e-4 between incremental and full-prompt inference. The largest absolute difference was {error:.3g}. The fixed cache is rebuilt for each resampling. The 378 future checks corrupt all hidden fields beyond each prescribed cutoff while holding alignment times fixed. All visible prompt digests remained identical.

- raw_trials.csv has one row per unique condition, student, region, seed and physical query. Join by condition using metrics.csv or clock_mapping.csv for repeated fractions. Continuous keys are zero, original, clock-NN, prefix-NN and fixed-NN. Nudge keys are matched-NN. Only eligible approach outcomes appear. Nudges have multiple support resets, so their support_seed field is empty. Coordinates are in meters. Distances are in centimeters.
- per_seed.csv contains individual model-seed means and gains. teacher_exposure.csv records which of the 12 full-episode slots show an aligned pose, using post-action overlap at tick t−1 for observation t. All initial centers are over 8 cm from the goal. eligibility.csv records first hits by target. A zero hit denotes no alignment. trial_manifest.csv ties raw observations to file and query hashes. Archived nudge files lack continuous prompt digests. Original frozen inputs are covered by the handoff checksums.
- validation.json, future_checks.csv, inference_parity.csv, frozen.sha256 and protocol.json document the checks and sampling rules. The previous ZIP preserves original controls, graphs and interval estimates. The code directory contains the evaluation additions and the original protocol sources. Model weights and teacher trajectories remain private.
""")
    commit = (Path("GIT_COMMIT").read_text().strip() if Path("GIT_COMMIT").exists()
              else subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip())
    runtime = json.loads((ROOT/"runtime.json").read_text()) if (ROOT/"runtime.json").exists() else {}
    write_json(DEST/"protocol.json",dict(source_commit=commit,
        sources=SOURCES,training_seeds=SEEDS,teacher_checkpoint=631,steps=300,hz=20,threshold=.9,
        regions=SPLITS,targets_per_region=12,starts_per_target=20,clock_ticks=TIMES.tolist(),
        clock_cutoff="tick < 15*k",clock_keys=CLOCK,empty_at_zero=True,approach_eligible="0<hit<300 in every source",
        prefix="floor(j * hit / 20), j=0..k for k>0",fixed="round(linspace(0, floor(k * hit / 20), 12)) for k>0",
        nudges="first k independent clips in far-to-near order",new_conditions=198,
        bootstrap=dict(draws=3000,seeds=[312550,312551],percentiles=[2.5,97.5],clusters=["model seed","target within quadrant"]),
        max_abs_error=error,precision="BF16 online, FP32 parity",**runtime))


def package():
    target = ROOT/"PushT_RunB_all_evaluations.zip"
    temp = target.with_suffix(".part")
    here = Path(__file__).parent
    with zipfile.ZipFile(temp,"w",zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for f in sorted(DEST.rglob("*")):
            if f.is_file() and f.suffix in (".md",".csv",".json",".pdf",".png"):
                z.write(f,str(f.relative_to(DEST)))
        for name in ("frozen.sha256","validation.json","future_checks.csv"):
            z.write(ROOT/name,name)
        z.write(BASE/"standardized_and_continuous.zip","prior/standardized_and_continuous.zip")
        for name in ("approach_eval","approach_report","approach_state_report","approach_data","run_jimmy",
                     "cluster_run","clock_eval","clock_checks","clock_verify","clock_report","fair_eval","protocol"):
            z.write(here/(name+".py"),"code/"+name+".py")
        for name in ("run_clock.sh","snapshots/pusht-20261213/RUN_B.md"):
            z.write(name,"code/"+name)
    with zipfile.ZipFile(temp) as z:
        assert z.testzip() is None and len(z.namelist())==len(set(z.namelist()))
        assert sum(n.endswith(".pdf") for n in z.namelist())==21
        assert sum(n.endswith(".png") for n in z.namelist())==20
    from clock_verify import verify
    verify(temp)
    temp.replace(target)
    print(target,hashlib.sha256(target.read_bytes()).hexdigest())


if __name__ == "__main__":
    audit("final")
    results = analyse()
    document(*results)
    figures(*results)
    package()

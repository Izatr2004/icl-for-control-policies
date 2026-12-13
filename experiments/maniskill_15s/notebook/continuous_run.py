"""Evaluate three matched students and the earlier full-trajectory student."""
import argparse
from pathlib import Path
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
import numpy as np

from approach_data import matched_demos, ROOT, SPLITS
from fair_design import OUT, SEEDS, fingerprint
from protocol import ROOT as OLD
import approach_report as report

ARMS=("jimmy","camera","script")
ALL=(*ARMS,"historical")
MANIFEST=json.loads(Path("manifest.json").read_text())
TRIALS=ROOT/"evaluation"
EXPECTED={s:set(report.conditions(s=="historical")) for s in ALL}


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def copy(src,dest):
    dest.parent.mkdir(parents=True,exist_ok=True)
    temp=dest.with_suffix(dest.suffix+".part")
    shutil.copyfile(src,temp)
    temp.replace(dest)


def present(source,seed,split):
    return {p.stem for p in (TRIALS/source/f"seed-{seed}"/split).glob("*.npz")}


def validate_inputs():
    import torch
    import approach_eval as evaluator
    from fair_train import make_model
    torch.set_num_threads(1)
    for source in ALL:
        historical=source=="historical"
        for seed in SEEDS:
            file=(OLD/"models/jimmy"/f"seed-{seed}"/"best.pt" if historical else
                  OUT/"models"/source/f"seed-{seed}"/"final.pt")
            assert MANIFEST["model_sha256"][f"{source}-{seed}"]==digest(file)
            ck=torch.load(file,map_location="cpu",weights_only=True)
            assert historical or ck["step"]==24000
            state=ck["model"]
            model=make_model(source,state["mean"],state["scale"])
            model.load_state_dict(state,strict=True)
            del state, model, ck
        for split in SPLITS:
            if historical:
                demos,rows,xy,ids=evaluator.historical_bank(split)
                assert np.allclose(demos["obs"][:,0,21:23],xy,atol=2e-5)
                sid=fingerprint(rows)
                copies=1
            else:
                demos=matched_demos(source,split)
                copies=20
            specs,hit,valid=evaluator.prompts(demos["overlap"],historical)
            assert set(specs)==EXPECTED[source] and (historical or valid.all())
            for seed in SEEDS:
                reference=(OLD/"matched-context-0-8/rollouts/matched/jimmy"/f"seed-{seed}"/split/"correct-01.npz" if historical else
                           OUT/"evaluation"/source/f"seed-{seed}"/split/"matched-00.npz")
                with np.load(reference,allow_pickle=False) as base:
                    if historical:
                        assert np.array_equal(base["query_seed"],ids)
                        assert np.array_equal(base["goal_xy"],xy)
                        assert str(base["sha256"])==MANIFEST["model_sha256"][f"{source}-{seed}"]
                    else:
                        sid=str(base["query_state_sha256"])
                    for f in (TRIALS/source/f"seed-{seed}"/split).glob("*.npz"):
                        with np.load(f,allow_pickle=False) as z:
                            assert f.stem in specs and str(z["model_sha256"])==MANIFEST["model_sha256"][f"{source}-{seed}"]
                            assert np.array_equal(z["support_seed"],np.repeat(demos["seed"],copies))
                            assert np.array_equal(z["prompt_ticks"],np.repeat(specs[f.stem],copies,axis=0))
                            assert np.array_equal(z["first_hit"],np.repeat(hit,copies))
                            assert str(z["query_state_sha256"])==sid
                            assert np.array_equal(z["query_seed"],base["query_seed"])
                            assert np.array_equal(z["goal_xy"],base["goal_xy"])
        print("Verified",source,"checkpoints, starts and prior conditions.",flush=True)


def recover(backup,prec):
    if prec=="BF16":
        for name,expected in MANIFEST["clifford_trials"].items():
            assert digest(Path(name))==expected
    for source in ALL:
        for seed in SEEDS:
            for split in SPLITS:
                folder=Path(source)/f"seed-{seed}"/split
                for old in (backup/"trials"/folder).glob("*.npz"):
                    dest=TRIALS/folder/old.name
                    if dest.exists() or old.stem not in EXPECTED[source]:
                        continue
                    with np.load(old,allow_pickle=False) as trial:
                        assert str(trial["inference_precision"])==prec
                        assert str(trial["model_sha256"])==MANIFEST["model_sha256"][f"{source}-{seed}"]
                    copy(old,dest)
        total=len(EXPECTED[source])*len(SEEDS)*len(SPLITS)
        count=sum(len(present(source,n,d)) for n in SEEDS for d in SPLITS)
        print(f"{source}  restored {count} / {total} conditions",flush=True)


def publish(seeds,backup,prec,historical=False):
    sources=("historical",) if historical else ARMS
    latest="historical" if historical else ("final" if len(seeds)==3 else "seed-11")
    dest=Path("reports")/latest
    dest.mkdir(parents=True,exist_ok=True)
    report.REPORT=dest
    rows,effects,checks,per_seed,paired=report.aggregate(sources,{s:seeds for s in SPLITS})
    report.style()
    with report.PdfPages(dest/"comparison.pdf") as pdf:
        if historical:
            report.curves_page(rows,pdf,None)
        else:
            for group in ("prefix","fixed"):
                report.curves_page(rows,pdf,group,sources=ARMS)
            report.csv_file(dest/"paired_sources.csv",report.source_pairs(paired,ARMS))
    for name,data in (("metrics",rows),("effects",effects),("checks",checks),("per_seed",per_seed)):
        report.csv_file(dest/(name+".csv"),data)
    np.savez_compressed(dest/"paired_outcomes.npz",**paired)
    paths=sorted(p for s in sources for n in seeds for p in (TRIALS/s/f"seed-{n}").glob("*/*.npz"))
    assert len(paths)==sum(len(EXPECTED[s]) for s in sources)*len(SPLITS)*len(seeds)
    rows=[]
    for p in paths:
        with np.load(p,allow_pickle=False) as z:
            inherited=MANIFEST["clifford_trials"].get(str(p))==digest(p)
            assert (inherited and prec=="BF16") or str(z["inference_precision"])==prec
            rows.append(dict(file=str(p),origin="Clifford" if inherited else "Colab",
                             gpu="RTX 3090" if inherited else str(z["inference_gpu"]),
                             precision=prec,sha256=digest(p)))
    report.csv_file(dest/"trial_provenance.csv",rows)
    archived=sum(r["origin"]=="Clifford" for r in rows)
    study=("Earlier full-demonstration state student. Each region uses 24 targets and 8 starts per target. "
           "Prefix curves are limited to successful, visible alignments. The clock series includes all assigned demonstrations."
           if historical else
           "Matched state PPO, camera PPO and direct script students. Each region uses 12 targets and 20 starts per target. "
           "All three use the same support resets and independent query starts. Scripted examples are synthetic. "
           "The paired source table subtracts student B from student A.")
    (dest/"README.txt").write_text(f"""Continuous demonstration evaluation for ManiSkill Push-T

{study}

Training seeds {list(seeds)}. Jimmy's state teacher used a 5-second training horizon.
The separate 15-second Run B checkpoint was unavailable. Every query here is an
independent 15-second rollout at 20 Hz. A reach means at least 90% overlap once.
A finish requires that overlap after step 300. Distance is the final XY center gap in cm.

At zero the student receives no demo. Step k reveals k/20 of one demonstration up
to first alignment. Prefix grows from reset to k samples plus reset. Fixed uses
12 pairs at the same cutoff. The teacher sees the goal. Its coordinates and rendered
marker are hidden from the student.

Precision was {prec}. Of {len(paths)} conditions, {archived} came from Clifford.
See trial_provenance.csv for devices and hashes. Shading shows pointwise 95% paired
bootstrap intervals. With one training seed, the intervals cover only target variation.
The complete and prefix-20 inputs are checked for equality. Their rollouts can differ.
""")
    bundle=Path("reports")/("historical-full-demo.zip" if historical else latest+"-three-students.zip")
    with zipfile.ZipFile(bundle.with_suffix(".tmp"),"w",compression=zipfile.ZIP_DEFLATED,compresslevel=2) as z:
        for f in sorted(dest.glob("*")):
            z.write(f, f.name)
        for f in paths+[Path("runtime.json"),ROOT/"selected.json",Path("manifest.json")]:
            z.write(f)
    with zipfile.ZipFile(bundle.with_suffix(".tmp")) as z:
        assert z.testzip() is None
    bundle.with_suffix(".tmp").replace(bundle)
    copy(dest/"comparison.pdf",backup/(latest+"-comparison.pdf"))
    copy(bundle,backup/bundle.name)
    print("Saved",backup/bundle.name,flush=True)


def run(backup,prec):
    backup.mkdir(parents=True,exist_ok=True)
    recover(backup,prec)
    validate_inputs()
    os.environ["ICL_TRIAL_DIR"]=str(backup/"trials")
    os.environ["ICL_PRECISION"]=prec
    copy(Path("runtime.json"),backup/"runtime.json")
    stopped={}
    if os.environ.get("ICL_SKIP_CAMERA")=="1":
        stopped["camera"]="probe failed"
    start=time.monotonic()
    def evaluate(source,seed):
        if source in stopped:
            return
        for split in SPLITS:
            have=present(source,seed,split)
            if have==EXPECTED[source]:
                continue
            assert have<=EXPECTED[source]
            print(f"Starting {source}  seed {seed}  {split}  remaining {len(EXPECTED[source]-have)}/{len(EXPECTED[source])}",flush=True)
            result=subprocess.run([sys.executable,"-u","lib/approach_eval.py",source,str(seed),split])
            if result.returncode or present(source,seed,split)!=EXPECTED[source]:
                stopped[source]=(seed,split,result.returncode)
                print(f"{source} needs attention. Continuing other students.",flush=True)
                return
            print(f"Completed {source} {seed} {split} in session minute {(time.monotonic()-start)/60:.1f}",flush=True)
    for seed in SEEDS:
        for source in ("jimmy","script","camera"):
            evaluate(source,seed)
        if seed==11 and not stopped:
            publish((11,),backup,prec)
    if not stopped:
        publish(SEEDS,backup,prec)
    for seed in SEEDS:
        evaluate("historical",seed)
    if "historical" not in stopped:
        publish(SEEDS,backup,prec,historical=True)
    if stopped:
        raise RuntimeError(f"Partial results saved. Resolve the GPU error and run again. {stopped}")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("backup",type=Path)
    parser.add_argument("precision",choices=("BF16","FP32"))
    args=parser.parse_args()
    run(args.backup,args.precision)

"""Verify released tables directly from the ZIP and cross-check prior matched results."""
from collections import defaultdict
import csv
import io
import math
from pathlib import Path
import subprocess
import zipfile


def verify(archive):
    def table(file, key):
        with file.open(key) as handle:
            yield from csv.DictReader(io.TextIOWrapper(handle))

    def audit(z):
        assert z.testzip() is None
        assert not any(n.endswith((".pth",".pt",".bin",".ckpt",".safetensors")) for n in z.namelist())
        for n in z.namelist():
            if n.endswith(".zip"):
                with zipfile.ZipFile(io.BytesIO(z.read(n))) as nested:
                    audit(nested)

    def check(r,keys,values):
        for key,v in zip(keys,values):
            assert math.isclose(float(r[key]),v,abs_tol=1.e-5), (key,v,r)
            assert float(r[key+"_lo"]) <= float(r[key+"_hi"])

    main = ("reach_pct","finish_pct","distance_cm")
    changes = ("reach_gain_pp","finish_gain_pp","distance_gain_cm")
    contrast = ("reach_diff_pp","finish_diff_pp","distance_reduction_cm")
    def delta(x,y):
        return [x[0]-y[0],x[1]-y[1],y[2]-x[2]]

    with zipfile.ZipFile(archive) as z:
        audit(z)
        info = subprocess.check_output(["pdfinfo","-"], input=z.read("push_t_continuous_and_nudges.pdf")).decode()
        assert [int(x.split()[-1]) for x in info.splitlines() if x.startswith("Pages:")]==[20]
        sums = defaultdict(lambda:[0,0,0,0.])
        for row in table(z,"raw_trials.csv"):
            assert int(row["finished"]) <= int(row["reached"])
            for sample in (["all","aligned"] if int(row["common_eligible"]) else ["all"]):
                acc = sums[row["student"],row["region"],sample,row["condition"]]
                acc[0]+=1
                acc[1]+=int(row["reached"])
                acc[2]+=int(row["finished"])
                acc[3]+=float(row["distance_cm"])
        means = {}
        def index(r):
            return (r["student"],r["region"],r["sample"],r["scheme"],r["k"])
        for row in table(z,"metrics.csv"):
            i = index(row)
            total,r,f,d = sums[i[:3]+(row["condition"],)]
            assert [total,r,f]==[int(row[k]) for k in ("trials","reaches","finishes")]
            means[i] = (100*r/total,100*f/total,d/total)
            check(row,main,means[i])
        assert len(means)==630
        for row in table(z,"gains_vs_zero.csv"):
            i = index(row)
            check(row,changes,delta(means[i],means[i[:4]+("0",)]))
        for row in table(z,"clock_vs_approach.csv"):
            i = index(row)
            check(row,contrast,delta(means[i[:3]+("clock",i[-1])],means[i]))
        with zipfile.ZipFile(io.BytesIO(z.read("prior/standardized_and_continuous.zip"))) as old:
            group = 0
            for row in table(old,"continuous/metrics.csv"):
                if row["sample"]=="aligned" and row["scheme"] in ("prefix","fixed"):
                    key = row["student"],row["region"],"aligned",row["scheme"],row["fraction"]
                    check(row,main,means[key])
                    group+=1
            assert group==252
            with zipfile.ZipFile(io.BytesIO(old.read("maniskill_icl_results.zip"))) as baseline:
                names = ["reached_percent","finished_percent","finish_cm"]
                group = 0
                for row in table(baseline,"student_metrics.csv"):
                    if row["condition"]=="matched" and row["metric"] in names:
                        key = row["source"],row["split"],"all","nudges",row["demonstrations"]
                        assert math.isclose(means[key][names.index(row["metric"])],float(row["mean"]),abs_tol=1e-5)
                        group+=1
                assert group==378
        print("Verified archive, 20 PDF pages, raw trial aggregates, paired effects, original approach and nudge means")


if __name__ == "__main__":
    import sys
    verify(Path(sys.argv[1]) if len(sys.argv)>1 else Path("runs/run-b-clock/PushT_RunB_all_evaluations.zip"))

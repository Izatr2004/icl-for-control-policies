"""Prioritize already trained camera BC checkpoints on the common public development seeds."""
import argparse
import json
from pathlib import Path

ROOT = Path("runs/mujoco-pusht/direct15/direct-teachers-v2")
FAMILIES = {"rest": "bc-camera-rest", "mixture": "bc-camera", "diffusion": "bc-camera-diffusion"}


def choose():
    active_path = ROOT / "bc-camera" / "active-development.json"
    if active_path.exists():
        active = json.loads(active_path.read_text())
        report = Path(active["report"])
        if not report.exists() or json.loads(report.read_text())["n"] < 12:
            print(active["family"], active["per_q"], active["step"], flush=True)
            return
        (active_path.parent / "first-stock-score-complete").touch()
    options = []
    awaiting_large_cohort = any(not (ROOT/name/"q256"/"trained.json").exists() for name in FAMILIES.values())
    for priority, (name, folder) in enumerate(FAMILIES.items()):
        for cohort in (ROOT/folder).glob("q*"):
            cuts = sorted(int(p.stem.split("-")[1]) for p in cohort.glob("step-*.pt"))
            for step in cuts:
                report = cohort/f"development-{step}.json"
                scored = json.loads(report.read_text())["n"] if report.exists() else 0
                if scored < 12:
                    n = int(cohort.name[1:])
                    final = (cohort/"trained.json").exists() and step == max(cuts)
                    if awaiting_large_cohort and (n < 64 or not final):
                        continue
                    options.append((final, n, -priority, step, name, str(report)))
    if options:
        _, n, _, step, family, report = max(options)
        active = dict(family=family, per_q=n, step=step, report=report)
        temp = active_path.with_suffix(".tmp")
        temp.write_text(json.dumps(active,indent=2))
        temp.replace(active_path)
        print(family,n,step,flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("next","score"))
    p.add_argument("family",nargs="?",choices=FAMILIES)
    p.add_argument("per_q",nargs="?",type=int)
    p.add_argument("step",nargs="?",type=int)
    p.add_argument("--block",type=int,default=2)
    a=p.parse_args()
    if a.stage=="next":
        choose()
    else:
        import torch
        from motor_bc import score_checkpoint
        torch.set_num_threads(1)
        cohort=ROOT/FAMILIES[a.family]/f"q{a.per_q}"
        score_checkpoint(cohort/f"step-{a.step}.pt",cohort/f"development-{a.step}.json","camera",block=a.block)

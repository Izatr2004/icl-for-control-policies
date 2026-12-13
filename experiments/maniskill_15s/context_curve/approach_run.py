"""Resume the paired continuous-demonstration test under the Clifford resource guard."""
import argparse

from approach_data import ROOT, SPLITS
from fair_design import OUT, SEEDS, SOURCES
from schedule import main


def data_jobs():
    jobs = [("starts", False, [], ["approach_data", "prepare"])]
    collectors = []
    for source in ("script", "camera", "jimmy"):
        name = "collect-" + source
        jobs.append((name, True, ["starts"], ["fair_data", source, "approach", "0", "1"]))
        collectors.append(name)
    jobs.append(("screen", False, collectors, ["approach_data", "screen"]))
    jobs.append(("extra", False, ["screen"], ["approach_data", "extra"]))
    more = []
    for source in SOURCES:
        name = "collect-extra-" + source
        jobs.append((name, True, ["extra"], ["fair_data", source, "approach_extra", "0", "1"]))
        more.append(name)
    jobs.append(("select", False, more, ["approach_data", "select"]))
    return jobs


def plan():
    jobs = data_jobs()
    evaluated = []
    # Finish replaying the original observation spike first, then complete
    # matched seed blocks in order when idle hardware is scarce.
    order = [("historical", s) for s in SEEDS]
    order += [(source, s) for s in SEEDS for source in ("camera", "jimmy", "script")]
    for source, seed in order:
        for split in SPLITS:
            name = f"eval-{source}-{seed}-{split}"
            deps = [] if source == "historical" else ["select"]
            jobs.append((name, True, deps, ["approach_eval", source, str(seed), split]))
            evaluated.append(name)
    jobs.append(("report", False, evaluated, ["approach_report"]))
    return jobs


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-only", action="store_true")
    args = parser.parse_args()
    main(run_root=ROOT, plan=data_jobs if args.data_only else plan, wait_for_neil=False,
         max_devices=5, adapt_to_occupied_devices=True, priority_status=OUT / "status.json")

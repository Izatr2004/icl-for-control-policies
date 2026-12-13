"""Supplement the standardized nudge report with single-trajectory controls."""
import argparse
import zipfile
from pathlib import Path

import numpy as np
import approach_report as report
from fair_design import OUT, REPLICA, SEEDS, STATE_15S
from jimmy_15s_teacher import pinned


def produce(source):
    record = pinned(source)
    folder = OUT / source
    dest = folder / "continuous"
    dest.mkdir(parents=True, exist_ok=True)
    previous = ("camera", "script")
    ready = all((report.ROOT / "done" / f"eval-{s}-{seed}-{split}").exists()
                for s in previous for seed in SEEDS for split in report.SPLITS)
    sources = (source, *previous) if ready else (source,)
    rows, effects, checks, seeds, paired = report.aggregate(sources, pair_to_first=True)
    report.REPORT = dest
    report.LABELS[source] = "State PPO · 15 s reproduction" if source == REPLICA else "State PPO · Jimmy’s Run B"
    report.COLORS[source] = report.TEAL
    report.style()
    with report.PdfPages(dest / "continuous.pdf") as pdf:
        for scheme in ("prefix", "fixed"):
            report.curves_page(rows, pdf, scheme, sources=sources)
    tables = {"metrics": rows, "paired_effects": effects, "replay_checks": checks, "per_seed": seeds}
    if ready:
        tables["paired_sources"] = report.source_pairs(paired, sources=sources)
    for name, table in tables.items():
        report.csv_file(dest / (name+".csv"), table)
    np.savez_compressed(dest / "paired_outcomes.npz", **paired)
    labels = ", ".join(report.LABELS[s] for s in sources)
    counts = [int(paired[f"{source}_{s}_aligned"].sum()) // 20 for s in report.SPLITS]
    (dest / "README.txt").write_text(f"""Continuous single-demo follow-up for {labels}

The state teacher uses {record['origin']} selected at {record['selected_checkpoint']}.
The teacher fingerprint is {record['sha256']}.
The standardized nudge experiment is in the adjacent maniskill_icl_results.zip.
Its student weights, physical query starts and 15-second attempts are preserved.

This supplementary test uses the previous continuous-demo experiment's resets.
Only prompts with a visible first alignment are eligible for the approach curves.
The same subset is applied across all plotted students. There are {counts[0]}/12
eligible Q1–Q3 targets and {counts[1]}/12 Q4 targets. Teacher paths can differ.
The camera and script controls use existing measurements when both have completed.

Each step reveals 5% more of the time through the teacher's first alignment.
The growing prefix includes reset and one observation/action pair per step.
The fixed version resamples the visible part into 12 pairs. All students trained
on one-second nudges. Using a continuous trajectory changes their input distribution.
A separate full replay verifies the 20/20 teacher prompt digest. Simulations
can still diverge after restoring the same recorded query states.

All rates describe students. A reach requires at least 90% T overlap at any
step. A finish requires it after 300 control steps at 20 Hz. Distance measures
the XY center gap in centimeters. The teacher sees the target. Its coordinates
and rendered marker are hidden from the student. The aligned subset is used
for the curves and cross-source contrasts. The all subset includes misses in
the control conditions. Each goal uses 20 independent starts and three seeds.
Intervals use paired resampling of goals and seeds. Repeated observation controls
zero out actions. Original denotes 12 pairs across the full 15-second support.
""")
    primary = folder / "report" / "maniskill_icl_results.zip"
    result = folder / "standardized_and_continuous.zip"
    temporary = result.with_suffix(".part")
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.write(primary, primary.name)
        archive.write(folder / "report" / "maniskill_icl_figures.pdf", "standardized.pdf")
        for file in sorted(dest.iterdir()):
            if file.is_file():
                archive.write(file, "continuous/" + file.name)
    with zipfile.ZipFile(temporary) as archive:
        assert archive.testzip() is None
    temporary.replace(result)
    print("Saved", result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", choices=STATE_15S)
    produce(parser.parse_args().source)

"""Supplement the standardized nudge report with single-trajectory controls."""
import argparse
import zipfile

import numpy as np
import approach_report as report
from fair_design import OUT, REPLICA, SEEDS, STATE_15S
from jimmy_15s_teacher import pinned


def complete(sources):
    return all((report.ROOT / "evaluation" / s / f"seed-{seed}" / split / (name + ".npz")).is_file()
               for s in sources for seed in SEEDS for split in report.SPLITS
               for name in report.conditions(False))


def gains(paired, sources):
    """Contrast each prefix with its own zero-context rollout on identical starts."""
    rows = []
    for source in sources:
        for split in report.SPLITS:
            p = f"{source}_{split}_"
            keys, values = paired[p+"keys"], paired[p+"outcomes"]
            keep, seeds = paired[p+"aligned"], paired[p+"seeds"]
            w = report.bootstrap_weights(split, paired[p+"goal_index"], keep, seeds)
            for scheme in ("prefix", "fixed"):
                for k in range(report.PARTS + 1):
                    key = f"{scheme}-{k:02d}" if k else "zero"
                    delta = values[keys.index(key)] - values[keys.index("zero")]
                    delta[:, 2] *= -1  # A smaller gap is an improvement.
                    stats = report.summary(delta, keep, w)
                    row = dict(student=source, region=split, scheme=scheme, fraction=k,
                               trials=int(keep.sum()) * len(seeds))
                    for metric, column in zip(report.MEASURES, ("finish_gain_pp", "reach_gain_pp", "distance_gain_cm")):
                        for suffix in ("", "_lo", "_hi"):
                            row[column+suffix] = stats[metric+suffix]
                    rows.append(row)
    return rows


def produce(source, require_matched=False):
    record = pinned(source)
    folder = OUT / source
    dest = folder / "continuous"
    dest.mkdir(parents=True, exist_ok=True)
    previous = ("camera", "script")
    ready = complete(previous)
    if require_matched and (not ready or not complete((source,))):
        raise RuntimeError("All three students need complete continuous trials for every seed and split.")
    sources = (source, *previous) if ready else (source,)
    rows, effects, checks, seeds, paired = report.aggregate(sources, pair_to_first=True)
    report.REPORT = dest
    report.LABELS[source] = "State PPO · 15 s reproduction" if source == REPLICA else "State PPO · Jimmy’s Run B"
    report.COLORS[source] = report.TEAL
    report.style()
    with report.PdfPages(dest / "continuous.pdf") as pdf:
        for scheme in ("prefix", "fixed"):
            report.curves_page(rows, pdf, scheme, sources=sources)
    tables = {"metrics": rows, "paired_effects": effects, "replay_checks": checks, "per_seed": seeds,
              "gains_vs_zero": gains(paired, sources)}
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
gains_vs_zero.csv compares each point with zero context on the same eligible
starts. Positive gains mean more successes in percentage points or a smaller
final gap in centimeters. The lower and upper bounds are pointwise 95% intervals.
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
    parser.add_argument("--require-matched", action="store_true")
    args = parser.parse_args()
    produce(args.source, args.require_matched)

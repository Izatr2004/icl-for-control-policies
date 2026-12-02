"""Aggregate fixed-query and rollout metrics across held-out teachers and learner seeds."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean


def summarize(run):
    groups = defaultdict(list)
    for result_path in sorted(run.glob("seed-*/results.json")):
        result = json.loads(result_path.read_text())
        for section in ("fixed_queries", "closed_loop"):
            for row in result[section]:
                key = section, row.get("split", "test"), row["type"], row["snippets"], row["condition"]
                groups[key].append(row)
    with (run / "summary.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("evaluation", "split", "teacher_type", "snippets", "context", "metric",
                         "observations", "mean"))
        for key, rows in sorted(groups.items()):
            metrics = ("mse",) if key[0] == "fixed_queries" else (
                "success_once", "success_end", "peak_overlap",
            )
            for metric in metrics:
                writer.writerow((*key, metric, len(rows), mean(row[metric] for row in rows)))
            if key[0] == "closed_loop":
                for metric, reference in (
                    ("success_once", "teacher_once"), ("success_end", "teacher_end"),
                ):
                    writer.writerow((*key, f"{metric}_gap_to_teacher", len(rows),
                                     mean(row[reference] - row[metric] for row in rows)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    summarize(parser.parse_args().run)

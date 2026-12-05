"""Rebuild the ICL summary from complete, paired closed-loop query records."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np

from data import ROOT, groups, group_path, episode_seed

CONDITIONS = ("none", "one", "correct", "wrong")
SOURCES = ("state-ppo", "state-bc", "camera-ppo", "camera-bc")


def read(path):
    return json.loads(path.read_text())


def student_logs(source, split):
    if source.startswith("state"):
        for name, folder in (("12-layer motor", "full"), ("2-layer motor", "matched")):
            yield name, ROOT/"student"/source/folder/f"{split}.json"
    else:
        yield "2-layer paired numerical motor", ROOT/"student"/source/"matched"/f"{split}.json"
        count = 4 if split == "test-in" else 12
        yield "2-layer visual motor", ROOT/"students"/source/"full"/f"{split}-{count}perq-rollouts.json"
    folder = ROOT/"stroke-student"/source
    lock = folder/"selection.json"
    if lock.is_file():
        yield "2-layer stroke", folder/f"{split}-{Path(read(lock)['checkpoint']).stem}.json"


def paired(rows, expected):
    table = {c: {} for c in CONDITIONS}
    for row in rows:
        c = "one" if row["condition"] in ("one", "one-correct", "correct1") else row["condition"]
        if c not in table:
            continue
        seed = int(row["seed"])
        if seed not in expected or seed in table[c]:
            raise ValueError("Unexpected or duplicated rollout seed")
        table[c][seed] = row
    if any(x.keys() != expected for x in table.values()):
        return None
    counts = {c: {m: sum(bool(row[m]) for row in samples.values()) for m in ("reached","finished")}
              for c,samples in table.items()}
    deltas = {}
    for c in ("none","wrong","one"):
        deltas[c] = {}
        for m in ("reached","finished"):
            differences = [int(table["correct"][s][m])-int(table[c][s][m]) for s in sorted(expected)]
            deltas[c][m] = dict(gained=differences.count(1),lost=differences.count(-1),
                                net_percentage_points=100*sum(differences)/len(expected))
    return dict(n=len(expected),counts=counts,two_correct_minus=deltas)


def benchmark_counts(folder, sources):
    expected = {319_000_000 + 10_000*q + i for q in (1, 2, 3, 4) for i in range(10)}
    counts = {}
    for source in sources:
        path = folder / f"{source}.json"
        if path.is_file():
            rows = read(path)["rows"]
            if len(rows) == len(expected) and {r["seed"] for r in rows} == expected:
                counts[source] = (sum(r["reached"] for r in rows), sum(r["finished"] for r in rows))
    return counts


def confirmation_table(folder_name, title):
    folder = ROOT / folder_name
    if not (folder / "summary.json").is_file():
        return []
    summary = read(folder / "summary.json")
    if hashlib.sha256((folder / "manifest.json").read_bytes()).hexdigest() != summary["manifest_sha256"]:
        raise ValueError("The confirmation summary and frozen manifest disagree")
    section = ["", f"## {title} on 48 fresh goals", "",
               "For each goal, both stroke students received the same pair of unfiltered demonstrations "
               "from their own teacher and faced the same new query start. The revised model selects support "
               "frames around contacts and changes in motion. Its training targets are estimated from "
               "training demonstrations using the known controller. At deployment it receives only "
               "observed motion and actions. Both students use the same stroke executor.", "",
               "| Source | Split | Student | Empty | One correct | Two correct | Two wrong | Change vs. empty | Teacher with true goal |",
               "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for source, splits in summary["reports"].items():
        for split, result in splits.items():
            cells = result["cells"]
            for model, label in (("old","Uniformly sampled"),("new","Contact and motion frames")):
                row = [cells[f"{model}/{c}"] for c in CONDITIONS]
                teacher = cells["teacher/true-goal"]
                if any(s["n"] != 24 for s in [*row, teacher]):
                    raise ValueError("Incomplete confirmation cohort")
                counts = " | ".join(f"{s['finished']}/24" for s in row)
                delta = result["paired_finishes"][f"{model}/correct vs {model}/none"]["first_minus_second_pp"]
                section.append(f"| {source} | {split.upper()} | {label} | {counts} | {delta:+.1f} pp | {teacher['finished']}/24 |")
    section.extend(["", f"The [registered protocol]({folder_name}/manifest.json) lists all goals, query seeds "
                    f"and frozen checkpoints. The [paired confirmation results]({folder_name}/summary.json) "
                    "include per-contrast gains, losses and reaches."])
    return section


def camera_source_overlap():
    compared = identical = paired_digests = identical_digests = 0
    for q, i in groups("train"):
        paths = [group_path(source, "train", q, i) for source in ("camera-ppo", "camera-bc")]
        if not all(p.is_file() for p in paths):
            return None
        with np.load(paths[0]) as ppo, np.load(paths[1]) as bc:
            for field in ("goal_xy", "seeds"):
                np.testing.assert_array_equal(ppo[field], bc[field])
            match = np.all(ppo["action"] == bc["action"], axis=(1, 2))
            identical += int(match.sum())
            compared += len(match)
            if "exact_action_sha256" in ppo and "exact_action_sha256" in bc:
                a, b = ppo["exact_action_sha256"], bc["exact_action_sha256"]
                known = (a != "") & (b != "")
                paired_digests += int(known.sum())
                identical_digests += int(((a == b) & known).sum())
    return (f"The two camera sources had identical float32 training labels for all 150 actions on "
            f"{identical}/{compared} shared starts. Both sources recorded full-precision command "
            f"digests on {paired_digests} starts, and {identical_digests} of those digests matched. "
            "Each recorded rollout used the stock renderer specified in its dataset provenance when available.")


def main():
    stats = []
    for source in SOURCES:
        for split in ("test-in","test-q4"):
            expected = {episode_seed(split,q,i,3) for q,i in groups(split)}
            for name, path in student_logs(source,split):
                if path.is_file():
                    summary = paired(read(path)["rows"],expected)
                    if summary:
                        stats.append(dict(source=source, split=split, student=name,
                                          file=str(path.relative_to(ROOT)), **summary))
    teacher_root = ROOT.parent / "shared-xy-15s" / "repair26" / "matched-bc"
    original = benchmark_counts(teacher_root / "test", SOURCES)
    corrected = benchmark_counts(teacher_root / "camera-crop-guard", ("camera-ppo", "camera-bc"))
    text = ["# MuJoCo hidden-goal transformer evaluation with model-assisted teachers", "",
            "All four demonstration sources use shared geometric contact planning and stroke execution. "
            "The positive stroke-student results measure the effect of demonstrations with that controller "
            "available. The direct-action student rows report motor imitation from the same assisted teachers.", ""]
    text.extend(confirmation_table("confirmation-numerical-actions-v1", "Independent numerical confirmation"))
    text.extend(confirmation_table("confirmation-camera-actions-v1", "Model-assisted camera confirmation"))
    if len(text) > 2:
        text.append("")
    if original or corrected:
        text.extend(["## Teacher benchmark", "", "The held-out teacher benchmark gives each teacher the true goal on the same "
                     "40 randomized starts across all four quadrants.", "",
                     "| Teacher | Tracking version | Reached | Finished |", "|---|---|---:|---:|"])
        for version, counts in (("Original", original), ("Corrected camera crop", corrected)):
            for source, (reached, finished) in counts.items():
                text.append(f"| {source} | {version} | {reached}/40 | {finished}/40 |")
        text.extend(["", "The original camera tracker could throw an exception when a proposed T pose "
                     "fell outside the image. The original benchmark scores these as failures. "
                     "The corrected tracker rejects off-image candidates. Both versions use the same actor weights.", ""])
    text.extend([
            "## Original student evaluation", "", "Each cell gives successful finishes at 15 seconds, with a 90% overlap threshold. "
            "The four conditions for a student use the same 12 fresh query starts in each split. "
            "Training used Q1–Q3 goals. ID uses new Q1–Q3 goals. Q4 measures held-out-region performance.", "",
            "| Teacher source | Student | Split | No demo | One correct | Two correct | Two wrong | Two correct minus empty |",
            "|---|---|---|---:|---:|---:|---:|---:|"])
    for s in stats:
        counts,n = s["counts"],s["n"]
        cells = " | ".join(f"{counts[c]['finished']}/{n}" for c in CONDITIONS)
        diff=s["two_correct_minus"]["none"]["finished"]["net_percentage_points"]
        split="ID" if s["split"]=="test-in" else "Q4"
        text.append(f"| {s['source']} | {s['student']} | {split} | {cells} | {diff:+.1f} pp |")
    prior=ROOT/"state-training-source-overlap.json"
    if prior.is_file():
        d=read(prior)
        text.extend(["", f"The state PPO and scripted-data BC sources have identical recorded float32 commands for "
                     f"all 150 ticks on {d['bitwise_identical_action_episodes']} of {d['episodes']} "
                     "matched training trajectories. They share a planner and executor. This overlap "
                     "limits conclusions about distinct demonstration styles."])
    overlap = camera_source_overlap()
    if overlap:
        text.extend(["", overlap])
    ceilings=[]
    endpoint_control=[]
    for s in SOURCES:
        for split in ("test-in","test-q4"):
            if s.startswith("state"):
                f=ROOT/"goal-baseline"/s/f"{split}.json"
                if f.is_file():
                    logged=read(f)["rows"]
                    rows=[r for r in logged if r["condition"]=="true"]
                    expected={episode_seed(split,q,i,3) for q,i in groups(split)}
                    subsets=[[r for r in logged if r["condition"]==c] for c in ("none","correct","wrong")]
                    if all(len(part)==len(expected) and {r["seed"] for r in part}==expected for part in subsets):
                        cells=" | ".join(f"{sum(r['finished'] for r in part)}/{len(part)}" for part in subsets)
                        endpoint_control.append(f"| {s} | {'ID' if split=='test-in' else 'Q4'} | {cells} |")
                else:
                    continue
            else:
                count=4 if split=="test-in" else 12
                f=ROOT/"students"/s/"full"/f"{split}-{count}perq-rollouts.json"
                rows=[r for r in read(f)["rows"] if r["condition"]=="teacher-ceiling"] if f.is_file() else []
            expected={episode_seed(split,q,i,3) for q,i in groups(split)}
            if len(rows)==len(expected) and {r["seed"] for r in rows}==expected:
                ceilings.append(f"| {s} | {'ID' if split=='test-in' else 'Q4'} | "
                                f"{sum(r['reached'] for r in rows)}/{len(rows)} | "
                                f"{sum(r['finished'] for r in rows)}/{len(rows)} |")
    if ceilings:
        text.extend(["","### True-goal teacher ceilings on the student queries","",
                     "| Teacher | Split | Reached | Finished |","|---|---|---:|---:|",*ceilings])
    if endpoint_control:
        text.extend(["","### Inferring the goal by averaging the final demonstrated T positions","",
                     "This baseline sends the average of the two observed endpoints to the frozen teacher. "
                     "The empty condition uses the mean training goal. Counts are 15-second finishes.","",
                     "| Teacher | Split | Empty | Two correct | Two wrong |","|---|---|---:|---:|---:|", *endpoint_control])
    diagnosis=[]
    for s in ("state-ppo","state-bc"):
        f=ROOT/"diagnostics"/f"{s}-development-goal-selector.json"
        if f.is_file():
            d=read(f)["conditions"]
            cells=" | ".join(f"{d[c]['finished']}/{d[c]['n']}" for c in
                             ("estimated-student","estimated-teacher","true-student","true-teacher"))
            diagnosis.append(f"| {s} | {d['estimated-student']['median_target_error_mm']:.1f} mm | {cells} |")
    if diagnosis:
        text.extend(["","### State stroke students on six development starts","",
                     "The two-by-two check varies the goal and face selector independently, using the same "
                     "six starts and the same frozen weights. Each cell counts 15-second finishes.","",
                     "| Source | Median inferred goal error | Inferred goal, student selector | "
                     "Inferred goal, teacher selector | True goal, student selector | True goal, teacher selector |",
                     "|---|---:|---:|---:|---:|---:|", *diagnosis])
    text.extend(["", "Motor students predict XY and lift from the prompt and robot observations. "
                 "The stroke student predicts a goal and contact preferences from the prompt, then uses the "
                 "shared geometric planner and stroke executor. Its location training labels come from the "
                 "movable T's observed position in separate successful demonstrations. It runs without "
                 "teacher weights or a visible query goal.", "",
                 "Each split has twelve distinct target locations and one fresh start per target. "
                 "The paired report records reaches as well as finishes and gives gains and losses on "
                 "individual starts. A source appears here once all four context conditions are complete. "
                 "The scripted-data BC sources describe simulated demonstration data.", "",
                 "[Paired outcomes and individual-run file paths](paired-effects.json)", ""])
    for path, content in [(ROOT/"results.md","\n".join(text)),(ROOT/"paired-effects.json",json.dumps(stats,indent=2)+"\n")]:
        tmp=path.with_name(f".{path.name}.{os.getpid()}.tmp")
        tmp.write_text(content)
        tmp.replace(path)
    # Each source has three student interfaces and two original evaluation splits.
    return (len(stats) == len(SOURCES)*3*2 and len(original) == 4 and len(corrected) == 2 and
            all((ROOT / f"confirmation-{name}-actions-v1" / "summary.json").is_file()
                for name in ("numerical","camera")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", action="store_true", help="Refresh completed cohorts until all registered results are available")
    if parser.parse_args().watch:
        with (ROOT / "report-writer.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            while not main():
                time.sleep(60)
    else:
        main()

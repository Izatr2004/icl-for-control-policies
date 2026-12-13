"""Read direct teacher checkpoints and compare completed evaluations on identical starts."""
import argparse
import json
from pathlib import Path


ROOT = Path("runs/mujoco-pusht/direct15")
ARMS = ROOT / "direct-teachers-v2"


def read(path):
    return json.loads(path.read_text())


def cohort(path, base, per_quadrant):
    if not path.is_file():
        return None
    rows = read(path).get("rows", [])
    expected = {base + 10_000*q + i for q in range(1, 5) for i in range(per_quadrant)}
    seeds = [row["seed"] for row in rows]
    if len(set(seeds)) != len(rows) or set(seeds) - expected:
        raise ValueError(f"Unexpected or repeated query seed in {path}")
    if set(seeds) != expected:
        return None
    return (sum(r["finished"] for r in rows), sum(r["reached"] for r in rows),
            sum(r["peak"] for r in rows) / len(rows))


def describe(label, folder, candidates, progress, test_file, test_base=1_330_000_000, paired_replication=False):
    completed = [(result, p) for p in candidates
                 if (result := cohort(p, 1_320_000_000, 3)) is not None]
    dev = "pending"
    replication = "pending" if paired_replication else "—"
    if completed:
        metric, path = max(completed, key=lambda item: (item[0], str(item[1])))
        dev = f"{metric[0]}/12 ({path.relative_to(folder)})"
        if paired_replication:
            pair = cohort(path.with_name(path.name.replace("development-", "replication-", 1)), 1_325_000_000, 5)
            if pair is not None:
                replication = f"{pair[0]}/20"
    result = cohort(folder / test_file, test_base, 10)
    test = f"{result[0]}/40" if result is not None else "pending"
    gate = folder / "development-complete.json"
    if result is None and gate.exists() and read(gate).get("qualified") is False:
        test = "sealed (development gate missed)"
    print(f"| {label} | {progress} | {dev} | {replication} | {test} |")


def current_ppo():
    print("| PPO teacher | Saved decisions | In current rollout | Last complete evaluation | Contact | Reached 90% | Finished | Mean peak | Mean final | Qualification |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    lessons=[]
    for mode in ("state","camera"):
        curriculum=ROOT/"ppo-repair"/f"{mode}-curriculum"
        folder=curriculum if (curriculum/"progress.json").is_file() else ROOT/"ppo-repair"/f"{mode}-contact"
        precision = next((ROOT/'ppo-repair'/name for name in ('state-achieved-motion', 'state-rotation-restarts', 'state-rotation', 'state-precision')
                          if mode == 'state' and (ROOT/'ppo-repair'/name/'protocol.json').is_file()), None)
        if precision is not None:
            folder = precision
            steps = max((int(p.stem) for p in (folder/'updates').glob('*.json')), default=0)
            progress = dict(steps=steps, phase='training')
            parent_steps = read(folder/'protocol.json')['parent_training_decisions']
            lessons.append(f"{folder.name} shows additional decisions from the {parent_steps:,}-decision state PPO.")
        elif (folder/"progress.json").exists():
            progress=read(folder/"progress.json")
        else:
            print(f"| {mode} | 0 | — | pending | — | — | — | — | — | pending |")
            continue
        if folder==curriculum:
            level=progress["level"]
            plan=read(folder/"protocol.json")
            name=plan["levels"][level][0]
            reports=[p for p in folder.glob(f"lesson-{level}-*.json") if read(p)["episodes"]==8]
            detail=""
            if reports:
                last=read(max(reports,key=lambda p:int(p.stem.rsplit("-",1)[1])))
                detail=f", most recent lesson check {last['finished']}/8 finishes"
            lessons.append(f"{mode} reset curriculum, {name}, {progress['additional_decisions']:,} new decisions{detail}.")
        inflight="—"
        if (folder/"rollout-progress.json").exists():
            live=read(folder/"rollout-progress.json")
            if live["checkpoint_steps"]==progress["steps"] and progress["phase"]=="training":
                inflight=f"{live['sampled']:,}/{live['update_size']:,}"
        test_report=folder/"qualification.json"
        qualified=cohort(test_report,1_330_000_000,10)
        if qualified is not None:
            test=f"{qualified[0]}/40"
        elif test_report.exists():
            test=f"{len(read(test_report)['rows'])}/40 scored"
        elif (folder/"done.json").exists() and read(folder/"done.json").get("qualified") is False:
            test="development gate missed"
        else:
            test="pending"
        complete=[p for p in folder.glob("development-*.json") if cohort(p,1_320_000_000,3) is not None]
        if not complete:
            print(f"| {mode} | {progress['steps']:,} | {inflight} | pending | — | — | — | — | — | {test} |")
            continue
        latest=read(max(complete,key=lambda p:int(p.stem.split("-")[1])))
        if precision is not None:
            best=max((read(p) for p in complete), key=lambda x:(x['finished'], x['reached'], x['mean_final']))
            lessons.append(f"Best completed native check in {folder.name} finished {best['finished']}/12 at {best['steps']:,} additional decisions.")
        print(f"| {mode} | {progress['steps']:,} | {inflight} | {latest['steps']:,} | {latest['contact']}/12 | "
              f"{latest['reached']}/12 | {latest['finished']}/12 | {latest['mean_peak']:.1%} | "
              f"{latest['mean_final']:.1%} | {test} |")
    repair = ROOT/'ppo-repair'
    for name in ('state-rotation-restarts', 'state-achieved-motion', 'state-native-revisit', 'state-native-revisit/lift-ppo'):
        for path in sorted((repair/name/'diagnostics').glob('native-replication-candidate-*/candidate/replication.json')):
            score = cohort(path, 1_389_000_000, 12)
            if score is not None:
                report = read(path)
                lessons.append(f"{name} at {report['steps']:,} additional decisions finished {score[0]}/48 on the paired original starts.")
    if lessons:
        print("\n"+"\n".join(lessons))


def main():
    print("| Direct teacher | Training progress | Best completed development finishes | Same checkpoint, additional starts | Held-out finishes |")
    print("|---|---|---|---|---|")
    for mode in ("state", "camera", "state-relative", "camera-relative", "state-contact", "camera-contact",
                 "state-curriculum", "camera-curriculum"):
        folder = ROOT/"ppo-repair"/mode
        if (folder/"progress.json").is_file():
            current = read(folder/"progress.json")
            describe(f"ppo-{mode} (bounded XY and binary lift)", folder, folder.glob("development-*.json"),
                     f"{current['steps']:,} decisions, {current['phase']}", "qualification.json")
    for name in ('state-precision', 'state-rotation', 'state-rotation-restarts', 'state-achieved-motion'):
        folder = ROOT/'ppo-repair'/name
        if (folder/'protocol.json').is_file():
            steps = max((int(p.stem) for p in (folder/'updates').glob('*.json')), default=0)
            describe(f'ppo-{name}', folder, folder.glob('development-*.json'),
                     f'{steps:,} additional decisions', 'qualification.json')
    for state in sorted(ARMS.glob("ppo-state*")):
        name = state.name
        if not state.is_dir():
            continue
        steps = max((read(p)["step"] for p in state.glob("training-*.json")), default=0)
        describe(name, state, state.glob("development-*.json"), f"{steps:,} decisions", "qualification.json")
    for camera in sorted(ROOT.glob("ppo-camera*")):
        progress = camera / "progress.json"
        if progress.is_file():
            steps = read(progress)["steps"]
            describe(camera.name, camera, camera.glob("dev-[0-9]*.json"), f"{steps:,} decisions", "test.json")
    for modality in ("state", "camera"):
        source = ARMS / f"bc-{modality}"
        candidates = list(ARMS.glob(f"bc-{modality}*/q*/development-*.json"))
        sizes = [4*int(d.parent.name[1:]) for d in ARMS.glob(f"bc-{modality}*/q*/trained.json")]
        progress = f"{max(sizes):,} demos in largest completed fit" if sizes else "training"
        describe(f"bc-{modality} (neural)", ARMS, candidates, progress, source.relative_to(ARMS) / "qualification.json")
    memory = ROOT / "memory-bc"
    files = list(memory.glob("development-*.json")) + list(memory.glob("registered-*-development.json"))
    finished_fits = [len(read(p).get("training_paths", [])) for p in files]
    if (memory / "frozen-1024.json").exists():
        finished_fits.append(1024)
    describe("bc-state (retrieval)", memory, files, f"{max(finished_fits, default=0):,} demos",
             "registered-1024-qualification.json", test_base=1_340_000_000)
    for name, test_seed in (("sequence-bc", 1_341_000_000), ("sequence-bc-scale", 1_342_000_000)):
        sequence = ROOT / name
        files = list(sequence.glob("development-*-k*.json"))
        if files:
            count = max(read(p)["training_count"] for p in files)
            describe(f"bc-state ({name})", sequence, files, f"{count:,} demos",
                     "qualification.json", test_base=test_seed, paired_replication=True)
    recovery = ROOT / "recovery-bc"
    files = list(recovery.glob("development-attempts*.json"))
    if files:
        attempts = max(read(p)["attempted_recoveries"] for p in files)
        describe("bc-state (recovery demonstration study)", recovery, files, f"{attempts} attempted recoveries",
                 "qualification.json", paired_replication=True)
    target = ROOT / "target-bc"
    files = list(target.glob("development-*.json"))
    if files:
        count = max(read(p)["training_count"] for p in files)
        describe("bc-state (motor targets)", target, files, f"{count:,} demos", "qualification.json",
                 paired_replication=True)
    intent = ROOT / "intent-bc"
    for count, base in ((1024, 1_346_000_000), (2048, 1_347_000_000), (4096, 1_348_000_000)):
        dev = intent / f"development-{count}.json"
        if dev.exists():
            describe("bc-state (lift-cycle retrieval)", intent, [dev], f"{count:,} demos",
                     f"independent-{count}.json", base, paired_replication=True)
    for n in (64, 256):
        pixels = ROOT / "pixel-intent-bc" / f"q{n}"
        if (pixels / "frozen.json").exists():
            dev = cohort(pixels / "dev.json", 1_320_000_000, 3)
            rep = cohort(pixels / "replication.json", 1_325_000_000, 5)
            test = cohort(pixels / "test.json", 1_350_000_000, 10)
            rates = [f"{r[0]}/{total}" if r is not None else "pending" for r,total in ((dev,12),(rep,20),(test,40))]
            print(f"| bc-camera (learned visual features, lift-cycle retrieval) | {4*n:,} demos | " + " | ".join(rates) + " |")
    summary = intent / "independent-80-summary.json"
    if summary.exists():
        paired = read(summary)
        print(f"\nAcross two fresh 40-start cohorts, the same frozen 1,024-demo state BC finished "
              f"{paired['actor']['finished']}/80 and its source script finished {paired['script']['finished']}/80.")
    study = ROOT / "teacher-icl"
    source = "direct-state-bc-1024"
    data = study / "data" / source
    if data.exists():
        groups = sum(len(list((data / k).glob("q*.npz"))) for k in ("train", "validation", "test-in", "test-q4"))
        pilot = study / "student" / source / "pilot"
        steps = max((int(p.stem.split("-")[-1]) for p in pilot.glob("optimizer-*.json")), default=0)
        print(f"\nDirect state BC student: {groups}/108 goal groups collected. "
              f"Pilot training {steps:,}/1,000 optimizer updates.")
        arms = (
            ("Original GPT with balanced lift transitions", "transition-balanced", 2000, ""),
            ("Neural motor transformer, one action per tick", "context-motor-chunks", 10000, "-one"),
            ("Neural motor transformer, three actions per decision", "context-motor-chunks", 10000, ""),
            ("Neural motor transformer with frozen demonstration encoder", "context-motor-refit", 3200, ""),
            ("Neural motor transformer with teacher recovery labels", "context-motor-corrections", 2400, ""),
        )
        for label, name, budget, suffix in arms:
            folder = pilot.parent / name
            progress = folder / "progress.json"
            if not progress.exists():
                continue
            step = read(progress)["step"]
            files = [p for p in folder.glob(f"development{suffix}-*.json")
                     if p.stem.removeprefix(f"development{suffix}-").isdigit()]
            print(f"{label} completed {step:,}/{budget:,} optimizer updates.")
            if files:
                latest = max(files, key=lambda p: int(p.stem.split("-")[-1]))
                s = read(latest)["summary"]
                print(f"  At update {latest.stem.split('-')[-1]} on {s['episodes']} validation starts, "
                      f"{s['contact']} made contact, {s['reached']} reached, and {s['finished']} finished.")
            for split in ("test-in","test-q4"):
                result = folder / f"{split}{suffix}.json"
                if result.exists():
                    s = read(result)["summary"]
                    print(f"  {split} finishes out of {s['correct']['episodes']} per condition: "
                          f"correct {s['correct']['finished']}, wrong {s['wrong']['finished']}, empty {s['none']['finished']}.")
        for label, folder in (
            ("Original direct GPT pilot", pilot/"confirmation"),
            ("Demonstration encoder with retrieval motor", pilot.parent/"context-encoder-motor-memory"/"confirmation"),
            ("Frozen encoder with retrained neural motor", pilot.parent/"context-motor-refit"/"confirmation"),
            ("Neural motor with learned contact-position readout", pilot.parent/"context-contact-readout"/"confirmation"),
            ("Validation-selected neural motor", pilot.parent/"confirmation"),
        ):
            for split in ("fresh-in","fresh-q4"):
                file=folder/f"{split}.json"
                if file.exists():
                    result=read(file)
                    s=result["summary"]
                    print(f"{label}, {split}, finishes out of {s['correct']['episodes']}: "
                          f"correct {s['correct']['finished']}, wrong {s['wrong']['finished']}, empty {s['none']['finished']}, "
                          f"true-goal teacher {result['teacher_finished']}.")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ppo",action="store_true",help="Show only the two current direct PPO teachers")
    if parser.parse_args().ppo:
        current_ppo()
    else:
        main()

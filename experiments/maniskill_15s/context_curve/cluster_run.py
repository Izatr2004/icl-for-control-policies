"""Run the archived experiment inside a cluster allocation, without the Clifford scheduler."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from approach_data import ROOT, SPLITS, matched_demos
from approach_report import conditions, read_panel
from fair_design import OUT, SEEDS, SOURCES
from protocol import ROOT as OLD

HERE = Path(__file__).resolve().parent
# Stable IDs across restarts, even when another shard has completed more panels.
PANELS = [(s, seed, split) for seed in SEEDS for s in ("camera", "jimmy", "script", "historical")
          for split in SPLITS]


def files(source, seed, split):
    folder = ROOT / "evaluation" / source / f"seed-{seed}" / split
    return {k: folder / (k + ".npz") for k in conditions(source == "historical")}


def checkpoint(source, seed):
    if source == "historical":
        return OLD / "models" / "jimmy" / f"seed-{seed}" / "best.pt"
    return OUT / "models" / source / f"seed-{seed}" / "final.pt"


def existing(panel):
    return [name for name, path in files(*panel).items() if path.is_file()]


def pending(panel):
    return len(files(*panel)) - len(existing(panel))


def status():
    total = left = 0
    for i, panel in enumerate(PANELS):
        n = len(files(*panel))
        missing = pending(panel)
        print(f"{i:2} {panel[0]:10} {panel[1]} {panel[2]}   {n-missing:2}/{n}")
        left += missing
        total += n
    print(f"Continuous {total-left}/{total} saved. {left} missing across "
          f"{sum(pending(x) > 0 for x in PANELS)} panels.")


def run(entry, *args):
    cmd = [sys.executable, str(HERE / (entry + ".py")), *map(str, args)]
    print("Running", *cmd[1:], flush=True)
    subprocess.run(cmd, check=True)


def check_panel(panel, shared):
    source, seed, split = panel
    keys = existing(panel)
    if not keys:
        return
    checks = []
    read_panel(source, split, checks, shared, seeds=(seed,), subset=keys if pending(panel) else None)
    actual = hashlib.sha256(checkpoint(source, seed).read_bytes()).hexdigest()
    if checks[0]["model_sha256"] != actual:
        raise RuntimeError(f"Saved outcomes use a different checkpoint for {panel}")


def validate():
    import torch
    from approach_parity import archived_inputs
    from fair_report import training_manifest
    from fair_train import make_model
    from model_training import IndependentQueries

    torch.set_num_threads(1)
    training_manifest(SEEDS)
    for source in (*SOURCES, "historical"):
        for split in SPLITS:
            if source == "historical":
                archived_inputs(split)
            else:
                matched_demos(source, split)
        for seed in SEEDS:
            ck = torch.load(checkpoint(source, seed), map_location="cpu", weights_only=True)
            x = ck["model"]
            if source == "historical":
                model = IndependentQueries(x["mean"], x["scale"])
            else:
                assert ck["step"] == 24000
                model = make_model(source, x["mean"], x["scale"])
            model.load_state_dict(x, strict=True)
            del model, x, ck
        print("Loaded all seeds and both support splits for", source)
    shared = {}
    for panel in PANELS:
        check_panel(panel, shared)
    status()
    print("Verified saved continuous trials, model hashes, query starts and prompt boundaries.")


def continuous(args):
    if not 0 <= args.shard_index < args.shards:
        raise SystemExit("Use 0 <= shard-index < shards.")
    chosen = [p for i, p in enumerate(PANELS) if i % args.shards == args.shard_index
              and (not args.source or p[0] == args.source) and pending(p)]
    print(len(chosen), "panels with", sum(map(pending, chosen)), "conditions left on this shard")
    if args.dry_run or not chosen:
        for p in chosen:
            print(*p, pending(p))
        return
    import torch
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability(0)[0] < 8:
        raise SystemExit("Expose exactly one assigned NVIDIA GPU with native BF16 per worker.")
    print("GPU", torch.cuda.get_device_name(0), "CUDA_VISIBLE_DEVICES", os.getenv("CUDA_VISIBLE_DEVICES"))
    for p in chosen:
        check_panel(p, {})
        run("approach_eval", *p)
        if pending(p):
            raise RuntimeError(f"Unfinished panel {p}")
        check_panel(p, {})
        done = ROOT / "done" / ("eval-%s-%s-%s" % p)
        done.parent.mkdir(parents=True, exist_ok=True)
        done.touch()


def main():
    if not __debug__:
        raise SystemExit("Run without -O so that the experiment assertions are enabled.")
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for name in ("status", "validate", "report"):
        sub.add_parser(name)
    worker = sub.add_parser("continuous")
    worker.add_argument("--shards", type=int, default=1)
    worker.add_argument("--shard-index", type=int, default=0)
    worker.add_argument("--source", choices=(*SOURCES, "historical"))
    worker.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.action == "status":
        status()
    elif args.action == "validate":
        validate()
    elif args.action == "continuous":
        continuous(args)
    else:
        if any(map(pending, PANELS)):
            raise SystemExit("The final report requires all panels. Run cluster_run status to see gaps.")
        validate()
        run("approach_report")


if __name__ == "__main__":
    main()

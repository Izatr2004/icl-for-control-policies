"""Independent fixed-size estimate for the clean state lift-cycle BC actor."""
import argparse
import json
from pathlib import Path
import time

from bc_data import successful
from intent_memory import IntentMemory
from memory_bc import score
from qualify_memory_bc import digest, freeze


def load_frozen(manifest):
    """Reconstruct this teacher from its verified files, with the checkout as the working directory."""
    spec = json.loads(Path(manifest).read_text())
    for file, expected in {**spec["source_files"], **spec["demonstrations"]}.items():
        if digest(Path(file)) != expected:
            raise RuntimeError(f"Frozen teacher input changed: {file}")
    return IntentMemory([Path(f) for f in spec["demonstrations"]])


def run(count):
    folder = Path("runs/mujoco-pusht/direct15/intent-bc")
    base = {256: 1_346_000_000, 512: 1_347_000_000, 1024: 1_348_000_000}[count]
    groups = successful("train", count)
    while any(len(g) != count for g in groups):
        time.sleep(55)
        groups = successful("train", count)
    paths = [p for g in groups for p in g]
    sources = [Path("experiments/mujoco_push_t/direct15") / f for f in ("memory_bc.py", "sequence_memory.py", "intent_memory.py")]
    manifest = folder / f"frozen-{4*count}.json"
    freeze(manifest, dict(method="clean demonstration lift-cycle BC", training_per_quadrant=count,
                          independent_base=base, independent_starts_per_quadrant=10,
                          rule="report all forty starts for this fixed actor, including if development replication is weak",
                          strong_finishes=32, source_files={str(p): digest(p) for p in sources},
                          demonstrations={str(p): digest(p) for p in paths}))
    out = folder / f"independent-{4*count}.json"
    summary = json.loads(out.read_text()) if out.is_file() else {}
    if summary and summary["manifest_sha256"] != digest(manifest):
        raise RuntimeError("Independent score belongs to a different frozen actor")
    if len(summary.get("rows", [])) != 40:
        actor = load_frozen(manifest)
        if count != 256:
            for name, dev_seed, n in (("development", 1_320_000_000, 3), ("replication", 1_325_000_000, 5)):
                score(actor, dev_seed, n, folder / f"{name}-{4*count}.json",
                      dict(method="demonstrated lift-cycle intent BC", training_count=4*count))
        score(actor, base, 10, out,
              dict(method="fixed clean state lift-cycle BC", manifest_sha256=digest(manifest)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-quadrant", type=int, choices=(256, 512, 1024), default=256)
    run(parser.parse_args().per_quadrant)

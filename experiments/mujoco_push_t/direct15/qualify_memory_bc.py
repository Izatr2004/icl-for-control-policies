"""Freeze and score the independent state retrieval BC teacher on original Push-T."""
import argparse
import hashlib
import json
from pathlib import Path
import time

from bc_data import successful
from benchmark import write
from memory_bc import MemoryBC, score


FOLDER = Path("runs/mujoco-pusht/direct15/memory-bc")
PROTOCOL = dict(training_successes_per_quadrant=256, commit=3, affine=False, position_labels=False, rest_mode=True,
                development_base=1_320_000_000, development_per_quadrant=3, development_min_finishes=9,
                qualification_base=1_340_000_000, qualification_per_quadrant=10, target_finishes=32)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(path, payload):
    if path.exists():
        if json.loads(path.read_text()) != payload:
            raise RuntimeError(f"Frozen artifact differs from the current setup: {path}")
    else:
        write(path, payload)


def from_manifest(path):
    """Rebuild the frozen teacher from the exact demonstrated actions, starting at the checkout root."""
    manifest = json.loads(path.read_text())
    paths = [Path(p) for p in manifest["demonstrations"]]
    for f, expected in {**manifest["source_files"], **manifest["demonstrations"]}.items():
        if digest(Path(f)) != expected:
            raise ValueError(f"Frozen teacher artifact changed: {f}")
    return MemoryBC(paths, **manifest["policy_options"])


def main():
    FOLDER.mkdir(exist_ok=True, parents=True)
    registration = FOLDER / "protocol-1024.json"
    freeze(registration, PROTOCOL)
    count = PROTOCOL["training_successes_per_quadrant"]
    groups = successful("train", count)
    while any(len(g) != count for g in groups):
        time.sleep(30)
        groups = successful("train", count)
    paths = [p for g in groups for p in g]
    manifest = FOLDER / "frozen-1024.json"
    source = Path("experiments/mujoco_push_t/direct15/memory_bc.py")
    freeze(manifest, dict(policy_options={k: PROTOCOL[k] for k in ("commit", "affine", "position_labels", "rest_mode")},
                          source_files={str(source): digest(source)}, demonstrations={str(p): digest(p) for p in paths}))
    policy = from_manifest(manifest)
    metadata = dict(method="nearest-neighbor motor BC", model_manifest=str(manifest),
                    manifest_sha256=digest(manifest), protocol_sha256=digest(registration), teacher="state")
    for split in ("development", "qualification"):
        base = PROTOCOL[split + "_base"]
        n = PROTOCOL[split + "_per_quadrant"]
        out = FOLDER / f"registered-1024-{split}.json"
        existing = json.loads(out.read_text()) if out.exists() else {}
        rows = existing.get("rows", [])
        if existing and any(existing[k] != v for k, v in metadata.items()):
            raise RuntimeError(f"Existing scores came from another teacher: {out}")
        if len(rows) != 4*n:
            rows = score(policy, base, n, out, metadata)
        if sorted(r["seed"] for r in rows) != sorted(base + 10000*q + i for q in range(1, 5) for i in range(n)):
            raise RuntimeError(f"Unexpected seed set in {out}")
        if split == "development" and sum(r["finished"] for r in rows) < PROTOCOL["development_min_finishes"]:
            break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register", action="store_true", help="write the protocol and exit before reading any trajectories")
    if parser.parse_args().register:
        freeze(FOLDER / "protocol-1024.json", PROTOCOL)
    else:
        main()

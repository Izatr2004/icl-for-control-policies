"""Select the first registered direct-action retrieval clone to pass both development cohorts."""
import argparse
import fcntl
import json
from pathlib import Path
import time

from bc_data import successful
from benchmark import write
from memory_bc import score
from qualify_memory_bc import digest, freeze
from sequence_memory import SequenceMemory


FOLDER = Path("runs/mujoco-pusht/direct15/sequence-bc")
DESIGNS = [(128, 3, 0., False), (256, 3, .5, False), (256, 3, 1., True),
           (256, 6, 1., True), (256, 2, .4, True)]
PROTOCOL = dict(candidates=DESIGNS, development_required=[9, 12], replication_required=[15, 20],
                qualification_base=1_341_000_000, qualification_per_quadrant=10, strong_finishes=32,
                selection="first candidate in listed order meeting both development thresholds",
                timing="specified after initial development began, before replication or qualification was read")
SCALE = {**PROTOCOL, "candidates": [(512, 3, 1., True), (1024, 3, 1., True)],
         "qualification_base": 1_342_000_000,
         "timing": "fixed after 1024-demo initial development scores, before fitting larger cohorts"}


def passes(path, base, num_per_q, min_success):
    needed = {base + q*10000 + i for q in range(1, 5) for i in range(num_per_q)}
    while True:
        if path.exists():
            r = json.loads(path.read_text())["rows"]
            if len(r) == len(needed):
                if {x["seed"] for x in r} != needed:
                    raise RuntimeError(f"Development seed mismatch in {path}")
                return sum(x["finished"] for x in r) >= min_success
        time.sleep(8)


def load_teacher(manifest):
    data = json.loads(manifest.read_text())
    for f, expected in {**data["source_files"], **data["demonstrations"]}.items():
        if digest(Path(f)) != expected:
            raise RuntimeError(f"Frozen artifact changed: {f}")
    return SequenceMemory([Path(f) for f in data["demonstrations"]], **data["options"])


def main(folder, protocol):
    # JSON has lists rather than tuples. Canonicalize before verifying on resume.
    freeze(folder / "selection-protocol.json", json.loads(json.dumps(protocol)))
    for per_q, commit, continuity, detail in protocol["candidates"]:
        name = f"{4*per_q}-k{commit}-continuity{continuity}-detail{int(detail)}"
        if not passes(folder / f"development-{name}.json", 1_320_000_000, 3, 9):
            continue
        if not passes(folder / f"replication-{name}.json", 1_325_000_000, 5, 15):
            continue
        paths = [p for g in successful("train", per_q) for p in g]
        if len(paths) != 4*per_q:
            raise RuntimeError("Incomplete selected training set")
        sources = [Path("experiments/mujoco_push_t/direct15") / f for f in ("memory_bc.py", "sequence_memory.py")]
        manifest = folder / "selected.json"
        freeze(manifest, dict(candidate=name, options=dict(commit=commit, continuity=continuity, detail=detail),
                              demonstrations={str(p): digest(p) for p in paths},
                              source_files={str(p): digest(p) for p in sources}))
        teacher = load_teacher(manifest)
        result = folder / "qualification.json"
        if result.exists() and len(json.loads(result.read_text())["rows"]) == 40:
            return
        score(teacher, protocol["qualification_base"], protocol["qualification_per_quadrant"], result,
              dict(method="sequence retrieval BC", candidate=name, manifest_sha256=digest(manifest)))
        return
    write(folder / "development-complete.json", dict(qualified=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", action="store_true")
    scale = parser.parse_args().scale
    folder = FOLDER.with_name("sequence-bc-scale") if scale else FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "qualification.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        main(folder, SCALE if scale else PROTOCOL)

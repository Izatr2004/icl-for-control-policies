"""Restore the December 2026 Push-T snapshot using only Python, curl and zstd."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
URL = "https://github.com/Izatr2004/icl-for-control-policies/releases/download/izat-pusht-20261213/"
CATALOG = json.loads((HERE / "assets.json").read_text())
CHUNK = 1024 * 1024


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for buf in iter(lambda: f.read(CHUNK), b""):
            h.update(buf)
    return h.hexdigest()


def matches(path, size, expected):
    return (path.is_file() and not path.is_symlink() and
            path.stat().st_size == size and sha256(path) == expected)


def obtain(part, cache, offline):
    dest = cache / part["name"]
    if not dest.exists():
        if offline:
            raise SystemExit(f"Missing offline asset {dest}")
        cache.mkdir(exist_ok=True, parents=True)
        tmp = dest.with_suffix(dest.suffix + ".partial")
        print("Downloading", dest.name, flush=True)
        subprocess.run(["curl", "--fail", "--location", "--silent", "--show-error",
                        "--retry", "4", "--continue-at", "-", "--output", str(tmp),
                        URL + dest.name], check=True)
        if not matches(tmp, part["bytes"], part["sha256"]):
            raise SystemExit(f"Checksum mismatch. Move {tmp} aside and retry.")
        tmp.replace(dest)
    elif not matches(dest, part["bytes"], part["sha256"]):
        raise SystemExit(f"Damaged asset {dest}. Move it aside and retry.")
    return str(dest)


def selected(name, mode):
    """Select original inputs for the requested comparison or independent rerun."""
    if mode == "resume":
        return True
    if mode == "run-b":
        # Restore just the fixed comparison inputs. Exclude regenerated reports,
        # worker flags, previous Jimmy students and their query labels.
        if name.startswith("runs/maniskill-fair-curve20/"):
            parts = name.split("/")
            return (parts[2] in ("design", "design.json", "camera_goal_mask_audit.json")
                    or (parts[2] in ("clips", "query", "models", "evaluation")
                        and parts[3] in ("camera", "script")))
        if name.startswith("runs/maniskill-continuous-approach/"):
            parts = name.split("/")
            return (parts[2] in ("selected.json", "support_counts.json", "all_support_counts.json")
                    or (parts[2] in ("demos", "evaluation") and parts[3] in ("starts", "camera", "script")))
        return name.startswith(("runs/maniskill-context20/data/starts/train/",
                                "runs/maniskill-context20/data/starts/val/",
                                "runs/maniskill-branch-ppo/jimmy-reference/",
                                "runs/maniskill-neil-camera-repair/action-diagnostic/"))
    if name.startswith("runs/maniskill-continuous-approach/"):
        return name.split("/")[2] in ("demos", "all_support_counts.json", "support_counts.json",
                                     "selected.json", "first_action_parity.csv")
    if name.startswith("runs/maniskill-fair-curve20/"):
        key = name.split("/")[2]
        if key == "models":
            return mode == "rerun"
        return key in ("design", "design.json", "clips", "query", "camera_goal_mask_audit.json",
                       "evaluation_curves.json")
    return True


def index(groups, mode):
    out = {g: {} for g in groups}
    with gzip.open(HERE / "files.tsv.gz", "rt") as f:
        for line in f:
            group, digest, size, name = line.rstrip("\n").split("\t")
            if group not in out or not selected(name, mode):
                continue
            rel = Path(name)
            if rel.parts[0] not in ("runs", "data") or ".." in rel.parts or rel.is_absolute():
                raise ValueError(name)
            out[group][name] = (int(size), digest)
    return out


def restore(group, entries, args):
    missing = set()
    for name, (size, digest) in entries.items():
        dest = ROOT / name
        if dest.resolve() != dest:
            raise SystemExit(f"Refusing symlink in {dest}")
        if dest.exists():
            if not matches(dest, size, digest):
                raise SystemExit(f"Local content differs at {dest}. Restore into a clean clone.")
        else:
            missing.add(name)
    if args.verify and missing:
        raise SystemExit(f"{group} missing {len(missing)} files including {min(missing)}")
    if missing:
        parts = [obtain(p, args.cache, args.offline) for p in CATALOG[group]["parts"]]
        print(f"Restoring {len(missing)} files for {group}", flush=True)
        with subprocess.Popen(["cat", *parts], stdout=subprocess.PIPE) as join:
            with subprocess.Popen(["zstd", "-qdc"], stdin=join.stdout, stdout=subprocess.PIPE) as dec:
                join.stdout.close()
                with tarfile.open(fileobj=dec.stdout, mode="r|", bufsize=CHUNK) as tar:
                    for member in tar:
                        if member.name not in missing:
                            continue
                        size, digest = entries[member.name]
                        if not member.isfile() or member.size != size:
                            raise ValueError(member.name)
                        dest = ROOT / member.name
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        with tempfile.NamedTemporaryFile(dir=dest.parent) as tmp:
                            with tar.extractfile(member) as source:
                                shutil.copyfileobj(source, tmp, CHUNK)
                            tmp.flush()
                            if not matches(Path(tmp.name), size, digest):
                                raise ValueError(f"Bad file hash for {member.name}")
                            if member.name.endswith(".sh"):
                                os.fchmod(tmp.fileno(), 0o700)
                            # Atomic, even if another process wrote the path during extraction.
                            os.link(tmp.name, dest)
                        missing.remove(member.name)
                while dec.stdout.read(CHUNK):
                    pass
                if dec.wait() or join.wait():
                    raise SystemExit("Failed to decompress " + group)
        if missing:
            raise SystemExit(f"{group} incomplete. Missing {min(missing)}")
    print(f"{group} verified {len(entries)} files", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("groups", nargs="*", help="Default evaluation. Use --list or all for the full archive.")
    ap.add_argument("--cache", type=Path, default=ROOT / ".local" / "pusht-release")
    ap.add_argument("--verify", action="store_true", help="Check restored files without writing or downloading")
    ap.add_argument("--offline", action="store_true", help="Read only the local archive cache")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--mode", choices=("resume", "rerun", "retrain", "run-b"), default="resume",
                    help="run-b restores paired inputs and comparison arms. rerun and retrain need fresh clones.")
    args = ap.parse_args()
    if args.list:
        for name, g in CATALOG.items():
            mb = sum(p["bytes"] for p in g["parts"]) / 2**20
            print(f'{name:24} {g["files"]:6d} files   {mb:9.1f} MiB download   {g["bytes"]/2**20:9.1f} MiB extracted')
        return
    groups = args.groups or (["evaluation", "training"] if args.mode == "retrain" else ["evaluation"])
    if groups == ["all"]:
        groups = ["evaluation"] + [g for g in CATALOG if g != "evaluation"]
    if set(groups) - CATALOG.keys():
        ap.error("Unknown group. Use --list.")
    if args.mode == "run-b" and groups != ["evaluation"]:
        ap.error("Run B uses the evaluation archive only.")
    if args.mode in ("rerun", "retrain"):
        if set(groups) - {"evaluation", "training"}:
            ap.error("Fresh experiments accept evaluation and training only.")
        if not args.verify and any((ROOT / "runs" / d).exists() for d in
                                   ("maniskill-fair-curve20", "maniskill-continuous-approach")):
            ap.error("Use a clean checkout for rerun or retrain. Existing runs will be preserved.")
    for group, entries in index(groups, args.mode).items():
        restore(group, entries, args)


if __name__ == "__main__":
    main()

"""Identify the controller that actually executed a direct-motor ICL dataset."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path


ROOT = Path("runs/mujoco-pusht/direct15/teacher-icl")
MANIFEST = Path("runs/mujoco-pusht/direct15/intent-bc/frozen-1024.json")
SCRIPT_NAME = "direct-script"
SCRIPT_FILES = ("env.py", "scripted.py", "shared_xy/control.py", "direct15/delta_control.py")


@dataclass(frozen=True)
class Source:
    name: str
    sha256: str

    @property
    def base(self):
        return ROOT / "data" / self.name

    @property
    def student(self):
        return ROOT / "student" / self.name


BC = Source("direct-state-bc-1024", "a836354d04556d6a67a9d3b6d07490082dda54a1431b78274b869ebaf26cbdca")


def script_files():
    root = Path(__file__).resolve().parents[1]
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in SCRIPT_FILES}


def resolve(name):
    if name == BC.name:
        return BC
    if name == SCRIPT_NAME:
        fingerprint = json.dumps(script_files(), sort_keys=True).encode()
        return Source(name, hashlib.sha256(fingerprint).hexdigest())
    raise ValueError(f"Unknown direct motor demonstration source {name!r}")


def load_teacher(source):
    if source.name == SCRIPT_NAME and source == resolve(SCRIPT_NAME):
        from control import Script
        return Script
    if source == BC and hashlib.sha256(MANIFEST.read_bytes()).hexdigest() == BC.sha256:
        from validate_intent import load_frozen
        return load_frozen(MANIFEST)
    raise ValueError(f"Controller source changed for {source.name}")

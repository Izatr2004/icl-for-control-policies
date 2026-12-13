"""Preset goals, independent starts, nested context and durable files for the 15 s study."""
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path("runs/maniskill-context20")
STEPS, HZ, EPISODES, QUERY_STARTS = 300, 20, 24, 16
IMAGE_SIZE = 64
DOSES = tuple(range(21))
# Twelve phase-independent observations span each entire 15 s episode.
TIMES = np.rint(np.linspace(0, STEPS - 1, 12)).astype(int)
SOURCES = ("jimmy", "script", "script_bc", "neil")
JIMMY = Path("runs/maniskill-branch-ppo/jimmy-reference/reference.pt")
NEIL_DIR = "rgb_vargoal_goalobs_100step_50m_cont6_lr3e-5_noreset"
NEIL = ROOT / "inputs" / NEIL_DIR / "ckpt_171.pt"
COUNTS = {"train": 60, "val": 9, "id": 12, "q4": 12, "bc_q4": 12}


@dataclass(frozen=True)
class Group:
    split: str
    index: int
    quadrant: int
    xy: tuple
    seed: int

    @property
    def key(self):
        return f"{self.split}/g{self.index:03d}"

    @property
    def episodes(self):
        return EPISODES + (QUERY_STARTS if self.split in ("id", "q4") else 0)


def groups():
    from pusht_vargoal import AXIS_GAP, GOAL_HALF, QUAD_ORIGIN, _QUAD_SIGNS
    result = []
    for split_id, (split, count) in enumerate(COUNTS.items()):
        rng = np.random.default_rng(812300 + split_id)
        for i in range(count):
            q = 4 if split in ("q4", "bc_q4") else i % 3 + 1
            xy = np.array(QUAD_ORIGIN) + np.array(_QUAD_SIGNS[q]) * rng.uniform(AXIS_GAP, GOAL_HALF)
            result.append(Group(split, i, q, tuple(xy.tolist()), 28000000 + split_id*100000 + i*100))
    return result


def group_file(source, g):
    return ROOT / "data" / source / (g.key + ".npz")


def feedback_file(group):
    """Read archived script queries without importing the optional OC-Bench simulator."""
    return ROOT / "direct-script-repair" / "gpu-feedback" / "data" / (group.key + ".npz")


def episode_file(g, i):
    return ROOT / "script_episodes" / g.key / f"e{i:02d}.npz"


def write_npz(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    with temp.open("wb") as f:
        np.savez(f, **arrays)
    temp.replace(path)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def hidden(x):
    if x.shape[-1] != 31:
        raise ValueError("Expected the native 31-state contract")
    if isinstance(x, np.ndarray):
        return np.concatenate((x[..., :21], x[..., 24:]), axis=-1)
    import torch
    return torch.cat((x[..., :21], x[..., 24:]), dim=-1)

"""Retrieve coherent demonstrated motor segments using current and recent physical observations."""
import argparse
from pathlib import Path
import time

import numpy as np
from scipy.spatial import cKDTree

from bc_data import successful
from memory_bc import MemoryBC, key, placement, score, world


class SequenceMemory(MemoryBC):
    def __init__(self, paths, commit, continuity, detail):
        super().__init__(paths, commit, affine=False, position_labels=False, rest_mode=True)
        self.continuity = continuity
        self.detail = detail
        keys, ends = [], []
        offset = 0
        for path in paths:
            with np.load(path) as sample:
                s, a = sample["obs_state"], sample["action"]
            prev_s = np.concatenate((s[:1], s[:-1]))
            prev_a = np.concatenate((np.zeros_like(a[:1]), a[:-1]))
            n = len(a) - commit + 1
            keys.append(key(s, prev_s, prev_a, detail)[:n])
            ends.extend([offset + n] * n)
            offset += n
        self.features = np.concatenate(keys)
        self.ends = np.array(ends)
        self.modes = np.zeros(len(ends), dtype=bool)
        self.tables = []
        for mode, (_, ids) in enumerate(self.mode_neighborhoods):
            self.modes[ids] = bool(mode)
            self.tables.append((cKDTree(self.features[ids]), ids))
        self.reset()

    def reset(self):
        super().reset()
        self.last_index = None

    def act(self, state):
        if not self.pending:
            prior = self.previous_state if self.previous_state is not None else state
            q = key(state, prior, self.previous_action, self.detail)
            dist, ids = self.gate.query(placement(state), k=17)
            rest = np.average(self.gate_labels[ids], weights=1/np.maximum(dist, .02)) >= .60
            tree, mapping = self.tables[int(rest)]
            distance, i = tree.query(q)
            index = mapping[i]
            if self.last_index is not None:
                nxt = self.last_index + self.commit
                if nxt < self.ends[self.last_index] and self.modes[nxt] == rest:
                    error = np.linalg.norm(self.features[nxt] - q)
                    if error <= distance + self.continuity:
                        index = nxt
            self.last_index = index
            commands = self.chunks[index].copy()
            commands[:, :2] = np.clip(world(commands[:, :2], state[-2:]), -1., 1.)
            self.pending.extend(commands)
        a = self.pending.pop(0)
        self.previous_state, self.previous_action = state, a
        return a


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--per-quadrant", type=int, default=256)
    p.add_argument("--commit", type=int, default=3)
    p.add_argument("--continuity", type=float, default=.5)
    p.add_argument("--detail", action="store_true")
    p.add_argument("--replicate", action="store_true", help="use the larger fixed second development cohort")
    p.add_argument("--scale", action="store_true", help="wait for larger data cohorts and save the separate scaling study")
    args = p.parse_args()
    groups = successful("train", args.per_quadrant)
    while any(len(g) != args.per_quadrant for g in groups):
        if not args.scale:
            raise RuntimeError("Requested training cohort is incomplete")
        time.sleep(50)
        groups = successful("train", args.per_quadrant)
    paths = [p for group in groups for p in group]
    actor = SequenceMemory(paths, args.commit, args.continuity, args.detail)
    folder = Path("runs/mujoco-pusht/direct15") / ("sequence-bc-scale" if args.scale else "sequence-bc")
    name = f"{len(paths)}-k{args.commit}-continuity{args.continuity}-detail{int(args.detail)}"
    cohort = "replication" if args.replicate else "development"
    score(actor, 1_325_000_000 if args.replicate else 1_320_000_000, 5 if args.replicate else 3,
          folder / f"{cohort}-{name}.json", dict(method="sequence retrieval BC", training_count=len(paths),
          commit=args.commit, continuity=args.continuity, detail=args.detail))

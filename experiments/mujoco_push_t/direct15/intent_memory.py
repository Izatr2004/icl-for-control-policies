"""Direct motor BC with an intent inferred from the observed lift/press cycles of the demonstrations."""
import argparse
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from bc_data import successful
from delta_control import DELTA_XY_METERS
from memory_bc import key, local, placement, score, world
from sequence_memory import SequenceMemory


def segment_key(state):
    yaw = state[..., -2:]
    goal = local(state[..., -4:-2]/5, yaw)
    tip = local(state[..., -7:-5]/5, yaw)
    return np.concatenate((np.arcsinh(goal/.04)*1.5, goal/.10, yaw/.35, tip/.18), axis=-1)


class IntentMemory(SequenceMemory):
    def __init__(self, paths):
        super().__init__(paths, 3, 1., True)
        intent, starts, values, durations, targets = [], [], [], [], []
        for path in paths:
            with np.load(path) as d:
                s, a = d["obs_state"], d["action"]
            low = a[:, 2] <= 0.
            changes = np.diff(np.r_[False, low, False].astype(int))
            start, stop = np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)
            phase = np.zeros((len(a), 4))
            beginning = 0
            for down, end in zip(start, stop):
                xy = local(s[down, -7:-5]/5, s[down, -2:]) / .035
                direction = local(np.mean(a[down:end, :2], axis=0), s[down, -2:])
                feature = np.r_[xy, 1.5 * direction]
                phase[beginning:end] = feature
                starts.append(segment_key(s[beginning]))
                values.append(feature)
                durations.append(end - beginning)
                beginning = end
            n = len(a)-self.commit+1
            intent.append(phase[:n])
            tip = local(s[:, -7:-5]/5 + DELTA_XY_METERS*a[:, :2], s[:, -2:])
            targets.append(tip[np.arange(n)[:, None] + np.arange(self.commit)])
        self.chooser = cKDTree(np.stack(starts))
        self.intent_values = np.stack(values)
        self.durations = np.array(durations)
        self.targets = np.concatenate(targets)
        self.keys = np.column_stack((self.features, np.concatenate(intent)))
        self.intent_tables = []
        for _, ids in self.tables:
            self.intent_tables.append((cKDTree(self.keys[ids]), ids))
        self.reset()

    def reset(self):
        super().reset()
        self.intent = None
        self.remaining = 0
        self.block_was_down = False

    def act(self, s):
        if not self.pending:
            prior = self.previous_state if self.previous_state is not None else s
            delta, ids = self.gate.query(placement(s), k=17)
            rest = np.average(self.gate_labels[ids], weights=1/np.maximum(.02, delta)) >= .60
            if rest:
                self.intent = None
                descriptor = np.zeros(4)
            else:
                if self.intent is None or self.remaining <= 0:
                    _, j = self.chooser.query(segment_key(s))
                    self.intent = self.intent_values[j]
                    self.remaining = self.durations[j] + self.commit
                descriptor = self.intent
            q = np.r_[key(s, prior, self.previous_action, True), descriptor]
            tree, mapping = self.intent_tables[int(rest)]
            dist, i = tree.query(q)
            index = mapping[i]
            if self.last_index is not None:
                nxt = self.last_index + self.commit
                if nxt < self.ends[self.last_index] and self.modes[nxt] == rest:
                    if np.linalg.norm(self.keys[nxt] - q) <= dist + .6:
                        index = nxt
            self.last_index = index
            commands = self.chunks[index].copy()
            commands[:, :2] = world(commands[:, :2], s[-2:])
            self.pending.extend(commands)
        action = self.pending.pop(0).copy()
        offset = self.commit - 1 - len(self.pending)
        target = world(self.targets[self.last_index, offset], s[-2:])
        delta = (target - s[-7:-5]/5) / DELTA_XY_METERS
        action[:2] = np.clip((action[:2] + delta)/2., -1., 1.)
        if self.block_was_down and action[2] > 0.:
            self.intent = None
        self.block_was_down = action[2] <= 0.
        self.remaining -= 1
        self.previous_state, self.previous_action = s, action
        return action


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--per-quadrant", type=int, default=256)
    args = p.parse_args()
    groups = successful("train", args.per_quadrant)
    if any(len(g) != args.per_quadrant for g in groups):
        raise RuntimeError("Requested data cohort is incomplete")
    paths = [p for g in groups for p in g]
    agent = IntentMemory(paths)
    folder = Path("runs/mujoco-pusht/direct15/intent-bc")
    for name, base, n in (("development", 1_320_000_000, 3), ("replication", 1_325_000_000, 5)):
        score(agent, base, n, folder / f"{name}-{len(paths)}.json",
              dict(method="demonstrated lift-cycle intent BC", training_count=len(paths)))

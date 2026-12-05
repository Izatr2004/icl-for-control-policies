"""Study behavior cloning of commanded motor targets under closed-loop position errors."""
import argparse
from pathlib import Path

import numpy as np

from bc_data import successful
from delta_control import DELTA_XY_METERS
from memory_bc import local, score, world
from sequence_memory import SequenceMemory


class MotorTargetMemory(SequenceMemory):
    def __init__(self, paths, feedback):
        super().__init__(paths, 3, 1., True)
        self.feedback = feedback
        labels = []
        for path in paths:
            with np.load(path) as d:
                s, a = d["obs_state"], d["action"]
            commanded_tip = s[:, -7:-5]/5. + DELTA_XY_METERS*a[:, :2]
            target = local(commanded_tip, s[:, -2:])
            ix = np.arange(len(a)-self.commit+1)[:, None] + np.arange(self.commit)
            labels.append(target[ix])
        self.commanded_tip = np.concatenate(labels)

    def act(self, state):
        a = super().act(state).copy()
        offset = self.commit - 1 - len(self.pending)
        goal = world(self.commanded_tip[self.last_index, offset], state[-2:])
        delta = (goal - state[-7:-5]/5.) / DELTA_XY_METERS
        a[:2] = np.clip((1.-self.feedback)*a[:2] + self.feedback*delta, -1., 1.)
        self.previous_action = a
        return a


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--per-quadrant", type=int, default=256)
    p.add_argument("--feedback", type=float, required=True, choices=(.4, 1.))
    args = p.parse_args()
    groups = successful("train", args.per_quadrant)
    if any(len(g) != args.per_quadrant for g in groups):
        raise RuntimeError("Requested cohort is incomplete")
    paths = [p for group in groups for p in group]
    actor = MotorTargetMemory(paths, args.feedback)
    folder = Path("runs/mujoco-pusht/direct15/target-bc")
    for name, base, n in (("development", 1_320_000_000, 3), ("replication", 1_325_000_000, 5)):
        score(actor, base, n, folder / f"{name}-{len(paths)}-feedback{args.feedback}.json",
              dict(method="demonstrated motor target BC", feedback=args.feedback, training_count=len(paths)))

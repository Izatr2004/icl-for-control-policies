"""State behavior cloning by retrieving short sequences of demonstrated motor commands."""
import argparse
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from bc_data import successful
from benchmark import write
from delta_control import DELTA_XY_METERS, DeltaXY
from env import TARGET_YAW


def local(xy, yaw):
    s, c = yaw[..., 0], yaw[..., 1]
    x, y = xy[..., 0], xy[..., 1]
    return np.stack((c*x+s*y, -s*x+c*y), axis=-1)


def world(xy, yaw):
    return local(xy, yaw * np.array([-1., 1.]))


def placement(state):
    return np.concatenate((state[..., -4:-2] / .04, state[..., -2:] / .10), axis=-1)


def key(state, previous_state, previous_action, multiscale):
    # The numerical policy already observes each of these quantities. Express
    # positions and motion in the object's axes to share examples across poses.
    tail = state[..., -7:]
    yaw = tail[..., -2:]
    tip = tail[..., :2] / 5
    movement = (tail[..., :2] - previous_state[..., -7:-5]) / 5
    features = [
        local(tip, yaw) / .04,
        local(tail[..., 3:5] / 5, yaw) / .08,
        tail[..., 2:3] / .25,
        yaw / .55,
        local(movement, yaw) / .025,
        local(previous_action[..., :2], yaw) * .40,
        previous_action[..., 2:3] * .85,
    ]
    if multiscale:
        # Give small observed pose differences representation at the scale of
        # the final placement. The same transform is applied to examples and queries.
        goal = local(tail[..., 3:5] / 5, yaw)
        relative_sin = yaw[..., 0]*np.cos(TARGET_YAW) - yaw[..., 1]*np.sin(TARGET_YAW)
        relative_cos = yaw[..., 1]*np.cos(TARGET_YAW) + yaw[..., 0]*np.sin(TARGET_YAW)
        features.extend((np.arcsinh(goal/.01)*.85, np.arcsinh(relative_sin[..., None]/.08)*.70,
                         (1-relative_cos[..., None])*.7))
    return np.concatenate(features, axis=-1)


class MemoryBC:
    def __init__(self, paths, commit, affine, position_labels, rest_mode=False):
        features, chunks = [], []
        resting, gate_x, gate_y = [], [], []
        self.commit = commit
        self.affine = affine
        self.position_labels = position_labels
        self.rest_mode = rest_mode
        for path in paths:
            with np.load(path) as d:
                states, actions = d["obs_state"], d["action"]
            prior_states = np.concatenate((states[:1], states[:-1]))
            prior_actions = np.concatenate((np.zeros_like(actions[:1]), actions[:-1]))
            times = np.arange(len(states) - commit + 1)
            features.append(key(states, prior_states, prior_actions, affine)[times])
            if rest_mode:
                # Label the final uninterrupted lifted segment from recorded
                # motor commands alone. Compress repeated poses per episode so a
                # long parked demonstration does not dominate the mode classifier.
                low_ticks = np.flatnonzero(actions[:, 2] <= 0.)
                rest = times > (low_ticks[-1] if len(low_ticks) else -1)
                poses = placement(states[times])
                values = np.column_stack((np.round(poses / .06), rest))
                ids = np.unique(values, axis=0, return_index=True)[1]
                resting.append(rest)
                gate_x.append(poses[ids])
                gate_y.append(rest[ids])
            indices = times[:, None] + np.arange(commit)
            window = actions[indices].copy()
            if position_labels:
                # Exactly invertible using the same measured state as the action.
                # The labels are the actual commanded motor targets, in metres.
                commanded_tip = states[indices, -7:-5] / 5 + DELTA_XY_METERS*window[..., :2]
                window[..., :2] = local(commanded_tip, states[indices, -2:])
            else:
                window[..., :2] = local(window[..., :2], states[times, None, -2:])
            chunks.append(window)
        self.tree = cKDTree(np.concatenate(features))
        self.chunks = np.concatenate(chunks)
        if rest_mode:
            self.gate = cKDTree(np.concatenate(gate_x))
            self.gate_labels = np.concatenate(gate_y)
            labels = np.concatenate(resting)
            self.mode_neighborhoods = []
            for mode in (False, True):
                ids = np.flatnonzero(labels == mode)
                self.mode_neighborhoods.append((cKDTree(self.tree.data[ids]), ids))
        self.reset()

    def interpolate(self, query, tree, mapping):
        distance, neighbors = tree.query(query, k=32)
        ids = mapping[neighbors] if mapping is not None else neighbors
        candidates = self.chunks[ids]
        weight = np.exp(-2*(distance / max(distance[-1], 1e-6))**2)
        # Select the most supported command sequence before interpolating. Near
        # different faces, neighboring state samples can prescribe opposite moves.
        difference = candidates[:, None] - candidates[None, :]
        disagreement = np.square(difference).sum(axis=-1).mean(axis=-1)
        affinity = np.exp(-disagreement / .40)
        medoid = int((affinity @ weight).argmax())
        center = candidates[medoid]
        w = weight * affinity[medoid]
        w /= w.sum()
        x = self.tree.data[ids] - query
        y = candidates[..., :2].reshape(len(ids), -1)
        mx, my = w @ x, w @ y
        xc = x - mx
        gram = xc.T @ (w[:, None] * xc)
        gram.flat[::gram.shape[0]+1] += .025
        slope = np.linalg.solve(gram, xc.T @ (w[:, None] * (y-my)))
        result = center.copy()
        result[:, :2] = (my - mx @ slope).reshape(self.commit, 2)
        return result

    def reset(self):
        self.previous_state = None
        self.previous_action = np.zeros(3, np.float32)
        self.pending = []

    def act(self, state):
        if not self.pending:
            prior = self.previous_state if self.previous_state is not None else state
            query = key(state, prior, self.previous_action, self.affine)
            tree, mapping = self.tree, None
            if self.rest_mode:
                distances, ids = self.gate.query(placement(state), k=17)
                weights = 1 / np.maximum(distances, .02)
                rest = np.average(self.gate_labels[ids], weights=weights) >= .60
                tree, mapping = self.mode_neighborhoods[int(rest)]
            if self.affine:
                commands = self.interpolate(query, tree, mapping)
            else:
                _, index = tree.query(query)
                if mapping is not None:
                    index = mapping[index]
                commands = self.chunks[index].copy()
            if not self.position_labels:
                commands[:, :2] = np.clip(world(commands[:, :2], state[-2:]), -1., 1.)
            self.pending.extend(commands)
        action = self.pending.pop(0)
        if self.position_labels:
            target = world(action[:2], state[-2:])
            action[:2] = np.clip((target - state[-7:-5]/5)/DELTA_XY_METERS, -1., 1.)
        self.previous_state, self.previous_action = state, action
        return action


def score(policy, base, starts_per_quadrant, out, metadata):
    env = DeltaXY("state", "full")
    rows = []
    try:
        for i in range(starts_per_quadrant):
            for q in range(1, 5):
                seed = base + 10_000*q + i
                env.unwrapped.quadrants = (q,)
                obs, _ = env.reset(seed=seed)
                policy.reset()
                peak, move, contact = 0., 0., False
                for t in range(150):
                    obs, _, term, trunc, info = env.step(policy.act(obs))
                    if bool(term or trunc) != (t == 149):
                        raise RuntimeError("Unexpected direct motor episode length")
                    peak = max(peak, float(info["peak"]))
                    move = max(move, float(info["displacement"]))
                    contact |= bool(info["contact"])
                rows.append(dict(seed=seed, quadrant=q, peak=peak, final=float(info["overlap"]),
                                 reached=peak >= .9, finished=bool(info["success"]), contact=contact, moved=move > .02))
                write(out, dict(**metadata, episodes=len(rows), rows=rows,
                    **{k:sum(r[k] for r in rows) for k in ("contact", "moved", "reached", "finished")}))
        print(out, "finishes", sum(r["finished"] for r in rows), "/", len(rows), flush=True)
        return rows
    finally:
        env.close()


def main(per_quadrant, commit, affine, position_labels, rest_mode):
    groups = successful("train", per_quadrant)
    if any(len(g) < per_quadrant for g in groups):
        raise ValueError(f"Awaiting {per_quadrant} successful training trajectories in each quadrant")
    paths = [p for g in groups for p in g]
    policy = MemoryBC(paths, commit, affine, position_labels, rest_mode)
    suffix = "-affine" if affine else ""
    if position_labels:
        suffix += "-position"
    if rest_mode:
        suffix += "-rest"
    out = Path("runs/mujoco-pusht/direct15/memory-bc") / f"development-{len(paths)}-k{commit}{suffix}.json"
    metadata = dict(teacher="state", method="nearest-neighbor motor BC", training_paths=[str(p) for p in paths],
                    actions_per_query=commit, local_affine=affine, position_labels=position_labels, rest_mode=rest_mode)
    score(policy, 1_320_000_000, 3, out, metadata)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-quadrant", type=int, required=True)
    parser.add_argument("--commit", type=int, default=3, choices=range(1, 9))
    parser.add_argument("--affine", action="store_true")
    parser.add_argument("--position-labels", action="store_true")
    parser.add_argument("--rest-mode", action="store_true")
    args = parser.parse_args()
    main(args.per_quadrant, args.commit, args.affine, args.position_labels, args.rest_mode)

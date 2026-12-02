"""Convert successful scripted Push-T rollouts to Nathan's numerical BC format."""
import argparse
import json
from pathlib import Path

import numpy as np


def pack(source, output, selection):
    states, actions, ids = [], [], []
    episode = 0
    quadrants = {}
    for batch in sorted(source.glob("q*-batch-*.npz")):
        with np.load(batch) as data:
            keep = data[selection].astype(bool)
            obs, act = data["state"][keep], data["action"][keep]
            if obs.shape[:2] != act.shape[:2] or obs.shape[-1] != 31 or act.shape[-1] != 7:
                raise ValueError(f"Unexpected state/action layout in {batch}")
            if not np.isfinite(obs).all() or not np.isfinite(act).all() or (np.abs(act) > 1).any():
                raise ValueError(f"Invalid state or joint command in {batch}")
            if len(obs):
                states.append(obs.reshape(-1, 31))
                actions.append(act.reshape(-1, 7))
                ids.append(np.repeat(np.arange(episode, episode + len(obs)), obs.shape[1]))
                episode += len(obs)
                key = batch.name.split("-")[0]
                quadrants[key] = quadrants.get(key, 0) + len(obs)
    if not episode:
        raise ValueError(f"No episodes in {source} matched {selection}")
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, obs=np.concatenate(states), actions=np.concatenate(actions),
                        episode_ids=np.concatenate(ids))
    metadata = dict(source="scripted", source_path=str(source), selection=selection,
                    episodes=episode, transitions=sum(len(x) for x in states),
                    episodes_by_quadrant=quadrants)
    output.with_suffix(".json").write_text(json.dumps(metadata, indent=2))
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--selection", choices=("success_once", "success_end"), default="success_end")
    args = parser.parse_args()
    pack(args.source, args.output, args.selection)

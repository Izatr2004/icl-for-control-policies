"""Check one full prompt against 20 incremental reveals at identical query states."""
import csv
import hashlib
import json
import numpy as np
import torch

from approach_data import ROOT, SPLITS, PARTS
from fair_design import SEEDS
from model_training import IndependentQueries, experiment_dir
from protocol import ROOT as ORIGINAL, STEPS, TIMES, hidden


def archived_inputs(split):
    old = ORIGINAL / "matched-context-0-8"
    with np.load(old / "rollouts/matched/jimmy/seed-11" / split / "correct-01.npz") as d:
        order = d["support_episode_order"][:, 0].reshape(-1, 8)
        query = d["query_seed"].reshape(order.shape)
    demos, actions, hits, starts = [], [], [], []
    for i, ix in enumerate(order):
        key = f"new-{split}/g{i:03d}.npz"
        with np.load(old / "jimmy-demonstrations" / key) as bank:
            assert np.array_equal(bank["seed"][20:28], query[i])
            demos.append(hidden(bank["obs"][ix]))
            actions.append(bank["action"][ix])
            ok = bank["overlap"][ix] >= .90
            hits.append(np.where(ok.any(1), ok.argmax(1)+1, 0))
        with np.load(ORIGINAL / "direct-script-refit/starts" / key) as d:
            starts.append(hidden(d["obs"][20:28]))
    return tuple(np.concatenate(a) for a in (demos, actions, hits, starts))


def compare(model, data, scheme):
    obs, action, hit, q = data
    if scheme == "approach":
        rows = np.flatnonzero((hit > 0) & (hit < STEPS))
        ticks = hit[rows, None] * np.arange(PARTS+1) // PARTS
        ends = range(2, PARTS+2)
    else:
        rows = np.arange(len(q))
        ticks = np.broadcast_to(TIMES, (len(rows), len(TIMES)))
        ends = np.searchsorted(TIMES, STEPS * np.arange(1, PARTS+1) // PARTS)
    ix = (rows[:, None], ticks)
    s, a, query = map(torch.from_numpy, (obs[ix], action[ix], q[rows]))
    full = model.online(model.context(s, a), query)
    cache, pos = None, 0
    for end in ends:
        end = int(end)
        if pos == end:
            continue
        encoded = model.state_encoder((s[:, pos:end] - model.mean)/model.scale)
        pairs = torch.stack((encoded, model.action_encoder(a[:, pos:end])), 2).flatten(1, 2)
        cache = model.backbone(inputs_embeds=pairs, past_key_values=cache, use_cache=True).past_key_values
        pos = end
    assert pos == s.shape[1]
    incremental = model.online(cache, query)
    torch.testing.assert_close(incremental, full, rtol=0, atol=1e-4)
    return len(q[rows]), float((incremental - full).abs().max())


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    old = ORIGINAL / "matched-context-0-8"
    archive = json.loads((old / "protocol.json").read_text())["weights"]["jimmy"]
    data = {split: archived_inputs(split) for split in SPLITS}
    rows = []
    for seed in SEEDS:
        path = experiment_dir("jimmy", seed)/"best.pt"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == archive[str(seed)]["sha256"]
        weights = torch.load(path, map_location="cpu", weights_only=True)["model"]
        model = IndependentQueries(weights["mean"], weights["scale"])
        model.load_state_dict(weights)
        model.eval()
        for split in SPLITS:
            for scheme in ("approach", "clock"):
                n, error = compare(model, data[split], scheme)
                rows.append(dict(seed=seed, region=split, scheme=scheme, trials=n, max_action_error=error))
                print(rows[-1], flush=True)
    with (ROOT / "first_action_parity.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()

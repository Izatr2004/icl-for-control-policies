"""Independent, shared support starts for the continuous Push-T approach test."""
import argparse
import json
from dataclasses import replace
import numpy as np

from fair_design import (N_QUERY, OUT, SOURCES, STATE_15S, all_groups, designs, fingerprint,
                         physical_row, stack_rows)
from protocol import STEPS, write_json, write_npz


ROOT = OUT.parent / "maniskill-continuous-approach"
SPLITS = ("id", "q4")
CANDIDATES = 12
EXTRA = 60
PARTS = 20


def test_groups():
    return [g for g in all_groups() if g.split in SPLITS]


def extra_groups():
    counts = json.loads((ROOT / "support_counts.json").read_text())
    return [replace(g, split="extra-" + g.split) for g in test_groups() if not counts[g.key]]


def path(kind, group):
    return ROOT / "demos" / kind / (group.key + ".npz")


def starts(group):
    with np.load(path("starts", group)) as d:
        return {k: d[k] for k in d.files if k != "seed"}, d["seed"]


def prepare(extra=False):
    from collect import headless_env
    groups = extra_groups() if extra else test_groups()
    if not groups:
        return
    env = headless_env()
    try:
        for group in groups:
            dest = path("starts", group)
            if dest.exists():
                continue
            slots = CANDIDATES + np.arange(EXTRA) if extra else np.arange(CANDIDATES)
            seeds = group.seed + 1000000 + slots
            with np.load(designs(replace(group, split=group.split.removeprefix("extra-")))) as design:
                assert len(design["query_seed"]) == N_QUERY
                assert not np.intersect1d(seeds, design["query_seed"]).size
                assert np.allclose(group.xy, design["goal"])
            rows = stack_rows([physical_row(env, group, seed) for seed in seeds])
            write_npz(dest, seed=seeds, **rows)
            print("Independent resets", group.key, flush=True)
    finally:
        env.close()


def select(preliminary=False):
    chosen = {}
    counts = {}
    candidates = test_groups() if preliminary else test_groups() + extra_groups()
    for group in candidates:
        reset, seeds = starts(group)
        ref = fingerprint(reset)
        first = {}
        for source in SOURCES:
            with np.load(path(source, group)) as data:
                assert str(data["physical_start_sha256"]) == ref
                assert np.array_equal(seeds, data["seed"])
                success = data["overlap"] >= .90
                assert success.shape == (len(seeds), STEPS)
                assert np.array_equal(data["reached"], success.any(1))
                # overlap[t] is measured immediately after action t. The matching
                # visible state is obs[t+1], and obs[300] has no recorded action.
                first[source] = np.where(success.any(1), success.argmax(1) + 1, 0)
        eligible = np.logical_and.reduce([(t > 0) & (t < STEPS) for t in first.values()])
        counts[group.key] = int(eligible.sum())
        if not eligible.any():
            print("No common successful support", group.key, flush=True)
            continue
        index = int(np.flatnonzero(eligible)[0])
        chosen[group.key.removeprefix("extra-")] = dict(index=index, seed=int(seeds[index]), start_sha256=ref,
                          split=group.split, hit={s: int(t[index]) for s, t in first.items()})
    if preliminary:
        write_json(ROOT / "support_counts.json", counts)
        return
    write_json(ROOT / "all_support_counts.json", counts)
    if len(chosen) != len(test_groups()):
        raise RuntimeError("Missing matched successful demonstrations, see support_counts.json")
    write_json(ROOT / "selected.json", chosen)
    print("Shared successful starts", len(chosen), flush=True)


def matched_demos(source, split):
    record = json.loads((ROOT / "selected.json").read_text())
    groups = [g for g in test_groups() if g.split == split]
    keys = ["obs", "action", "overlap", "seed"]
    if source == "camera":
        keys.append("rgb")
    if source in STATE_15S:
        from jimmy_15s_teacher import pinned
        expected = pinned(source)["sha256"]
    rows = []
    for group in groups:
        chosen = record[group.key]
        with np.load(path(source, replace(group, split=chosen["split"]))) as data:
            assert str(data["physical_start_sha256"]) == chosen["start_sha256"]
            if source in STATE_15S:
                assert str(data["teacher_sha256"]) == expected
            row = {k: data[k][chosen["index"]].copy() for k in keys}
        assert row["seed"] == chosen["seed"]
        if source not in STATE_15S:
            assert int(np.argmax(row["overlap"] >= .90) + 1) == chosen["hit"][source]
        rows.append(row)
    return stack_rows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("prepare", "screen", "extra", "select"))
    args = parser.parse_args()
    if args.stage in ("prepare", "extra"):
        prepare(extra=args.stage == "extra")
    else:
        select(preliminary=args.stage == "screen")

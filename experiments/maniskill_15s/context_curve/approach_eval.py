"""Closed-loop evaluation of increasing fractions of a single teacher demonstration."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from approach_data import PARTS, ROOT, SPLITS, matched_demos, test_groups
from collect import hidden_frame, numerical, restore, sim_env
from fair_design import N_QUERY, SEEDS, SOURCES, STATE_15S, fingerprint, read_design
from fair_train import directory, features, load_model, student_state
from model_training import load_student
from protocol import STEPS, TIMES, hidden, write_npz


def historical_data(seed, split):
    from matched_context import OUT, cohort_groups, cohort_starts, teacher_bank, trial_path
    from repair_eval import Cohort
    groups, n_support, n_query = cohort_groups("matched", split)
    cohort = Cohort(split, group_list=groups, starts_archive=lambda g: cohort_starts("matched", g),
                    support_size=n_support, query_count=n_query)
    weights = json.loads((OUT / "protocol.json").read_text())["weights"]["jimmy"][str(seed)]
    assert hashlib.sha256(Path(weights["path"]).read_bytes()).hexdigest() == weights["sha256"]
    with np.load(trial_path("matched", "jimmy", seed, split, 1, "correct")) as archive:
        assert str(archive["sha256"]) == weights["sha256"]
        assert np.array_equal(archive["query_seed"], cohort.seeds)
        assert np.array_equal(archive["support_episode_order"], cohort.order[:, :1])
        assert np.allclose(archive["goal_xy"], cohort.xy)
    support = []
    for i, group in enumerate(groups):
        order = cohort.order[cohort.gid == i, 0]
        with np.load(teacher_bank("matched", "jimmy", group)) as bank:
            support.append({k: bank[k][order] for k in ("obs", "action", "overlap", "seed")})
    demos = {k: np.concatenate([row[k] for row in support]) for k in support[0]}
    return (load_student("jimmy", seed), weights["sha256"], demos, np.arange(cohort.n),
            cohort.rows, cohort.xy, cohort.gid, cohort.seeds)


def standard_data(source, seed, split):
    groups = [g for g in test_groups() if g.split == split]
    blocks = [read_design(g, "q_") for g in groups]
    rows = {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
    gid = np.repeat(np.arange(len(groups)), N_QUERY)
    xy = np.array([g.xy for g in groups], dtype=np.float32)[gid]
    seeds = np.concatenate([g.seed + np.arange(N_QUERY) for g in groups])
    weights = directory(source, seed) / "final.pt"
    return (load_model(source, seed), hashlib.sha256(weights.read_bytes()).hexdigest(),
            matched_demos(source, split), gid, rows, xy, gid, seeds)


def prompts(overlap, historical):
    """All times index pre-action observations, so a hit on action i is state i+1."""
    ok = overlap >= .90
    hit = np.where(ok.any(1), ok.argmax(1) + 1, 0)
    valid = (hit > 0) & (hit < STEPS)
    # Keep historical misses in their original rollout control. Their placeholder
    # fractions are excluded from every first-hit statistic, including baseline.
    end = np.where(valid, hit, STEPS - 1)
    boundary = end[:, None] * np.arange(PARTS + 1) // PARTS
    original = np.broadcast_to(TIMES, (len(end), len(TIMES)))
    result = {"zero": original[:, :0], "original": original}
    for label, positions in (("first", original[:, :1]), ("hit", end[:, None]), ("last", original[:, -1:])):
        result[label] = positions
        result[label + "_repeat"] = np.repeat(positions, len(TIMES), axis=1)
    result["original_zero_actions"] = original
    # Independent construction of one full demo, including the observation of
    # the first successful state. This is also a separate closed-loop replay.
    result["complete"] = np.array([[i * int(t) // PARTS for i in range(PARTS + 1)] for t in end])
    for k in range(1, PARTS + 1):
        result[f"prefix-{k:02d}"] = boundary[:, :k+1]
        # Same time cutoff, always 12 samples, including both endpoints.
        # Very short prefixes may repeat an already visible observation.
        result[f"fixed-{k:02d}"] = np.rint(boundary[:, k, None] * np.linspace(0, 1, len(TIMES))).astype(int)
    if historical:
        for n in range(1, len(TIMES)):
            result[f"clock-{n:02d}"] = original[:, :n]
    assert np.array_equal(result["complete"], result["prefix-20"])
    assert np.all(boundary[:, -1] == end)
    assert np.all(boundary[:, :-1] < end[:, None])
    return result, hit, valid


def trial(source, seed, split, name):
    return ROOT / "evaluation" / source / f"seed-{seed}" / split / (name + ".npz")


def masked_actions(name):
    return name.split("_")[0] in ("first", "hit", "last") or name == "original_zero_actions"


def prepare_context(model, demo, indices, name, times, camera):
    """Cache only visible states and actions. The target and stopping time stay outside the model."""
    if times.shape[1] == 0:
        return None, hashlib.sha256(b"").hexdigest()
    ix = (np.arange(len(times))[:, None], times)
    states = student_state(demo["obs"][ix], camera)
    actions = demo["action"][ix]
    if masked_actions(name):
        actions = np.zeros_like(actions)
    pixels = demo["rgb"][ix] if camera else None
    payload = dict(states=states, actions=actions, assignment=indices)
    if camera:
        payload["pixels"] = pixels
    x = features(torch.as_tensor(states, device="cuda"),
                 torch.as_tensor(pixels, device="cuda") if camera else None)
    a = torch.as_tensor(actions, device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        cache = model.context(x, a)
    if len(indices) != len(times):
        select = torch.as_tensor(indices, device="cuda")
        cache = tuple(tuple(t.index_select(0, select) for t in layer) for layer in cache)
    return cache, fingerprint(payload)


def query_policy(model, caches, initial):
    """Capture independent calls together, with each prefix at its real token length."""
    static = initial.clone()

    def forward():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return torch.cat([model.online(cache, q) for cache, q in zip(caches, static.chunk(len(caches)))])

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            expected = forward()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        output = forward()

    def act(q):
        static.copy_(q)
        graph.replay()
        return output

    torch.testing.assert_close(act(initial), expected, rtol=1e-4, atol=1e-5)
    return act


@torch.inference_mode()
def evaluate(source, seed, split, *, inputs=None, output=None, include_clock=False):
    historical = source == "historical"
    camera = source == "camera"
    if inputs is None:
        inputs = historical_data(seed, split) if historical else standard_data(source, seed, split)
    model, model_hash, demo, indices, rows, xy, gids, query_seeds = inputs
    n = len(xy)
    assert np.allclose(demo["obs"][indices, 0, 21:23], xy, atol=2e-5)
    assert not np.intersect1d(demo["seed"], query_seeds).size
    specs, hit, valid = prompts(demo["overlap"], historical or include_clock)
    # Preserve the previous shared resets. New-teacher misses have no
    # first-hit prefix and are flagged for exclusion in that comparison.
    assert historical or source in STATE_15S or valid.all()
    state_hash = fingerprint(rows)
    batch = 3 if camera else 6
    path = output or (lambda key: trial(source, seed, split, key))
    # Keep the full and 20/20 replays in different batches, with their own restores.
    names = list(specs)
    batches = [names[i:i+batch] for i in range(0, len(names), batch)]
    env = sim_env(n * batch, "neil" if camera else "jimmy")
    try:
        resets = {k: np.concatenate([v] * batch) for k, v in rows.items()}
        goals = np.concatenate([xy] * batch)
        for keys in batches:
            if all(path(key).exists() for key in keys):
                continue
            then = time.monotonic()
            prepared = [prepare_context(model, demo, indices, key, specs[key], camera) for key in keys]
            caches = [p[0] for p in prepared]
            caches += [caches[-1]] * (batch - len(keys))
            ob, err = restore(env, resets, goals, camera)
            base = env.unwrapped
            state = numerical(base) if camera else ob
            start = (state[:, 24:26] - state[:, 21:23]).norm(dim=-1)
            seen = torch.zeros(batch * n, device="cuda", dtype=torch.bool)
            for t in range(STEPS):
                q = features(numerical(base)[:, :21], hidden_frame(env)) if camera else hidden(ob)
                if t == 0:
                    policy = query_policy(model, caches, q)
                cmd = policy(q)
                if t == 0:
                    first_action = cmd.clone()
                ob, _, _, truncated, info = env.step(cmd)
                seen |= info["success"]
            final = numerical(base)
            overlap = base.pseudo_render_intersection()
            assert truncated.all() and torch.equal(overlap >= .90, info["success"])
            assert torch.isfinite(final).all()
            results = dict(start_m=start, finish_m=(final[:, 24:26]-final[:, 21:23]).norm(dim=-1),
                           reached=seen, finished=info["success"], final_overlap=overlap,
                           final_xy=final[:, 24:26], first_action=first_action)
            results = {k: v.cpu().numpy() for k, v in results.items()}
            for i, name in enumerate(keys):
                # Partial GPU batches can survive preemption. Keep the original trials.
                if path(name).exists():
                    continue
                sl = slice(i*n, (i+1)*n)
                tick = specs[name]
                last = tick[:, -1] if tick.shape[1] else np.zeros(len(hit), dtype=int)
                visible = demo["obs"][np.arange(len(hit)), last, 24:26]
                write_npz(path(name), **{k: v[sl] for k, v in results.items()}, goal_index=gids, goal_xy=xy,
                          query_seed=query_seeds, query_state_sha256=state_hash, reset_max_error=err,
                          model_sha256=model_hash, prompt_sha256=prepared[i][1], prompt_ticks=tick[indices],
                          support_seed=demo["seed"][indices], aligned=valid[indices], first_hit=hit[indices],
                          last_visible_m=np.linalg.norm(visible[indices]-xy, axis=-1),
                          zero_action_placeholder=masked_actions(name))
            print(source, seed, split, keys, "finishes", results["finished"].reshape(batch, n).sum(1)[:len(keys)],
                  round(time.monotonic()-then, 1), "s", flush=True)
            del policy, caches, prepared
    finally:
        env.close()
    with np.load(path("complete")) as control, np.load(path("prefix-20")) as full:
        assert str(control["prompt_sha256"]) == str(full["prompt_sha256"])
        assert np.array_equal(control["query_seed"], full["query_seed"])
        print("20/20 input parity verified, finish disagreements",
              int(np.count_nonzero(control["finished"] != full["finished"])), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", choices=("historical", *SOURCES, *STATE_15S))
    parser.add_argument("seed", type=int, choices=SEEDS)
    parser.add_argument("split", choices=SPLITS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    evaluate(args.source, args.seed, args.split)

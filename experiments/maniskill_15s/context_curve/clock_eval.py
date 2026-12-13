"""Supplement the frozen Run B trials. Never writes to the original trial trees."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from itertools import groupby
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

import approach_eval as ae
import approach_report as ar
from approach_data import matched_demos, test_groups, SPLITS, PARTS
from fair_design import JIMMY_15S, SEEDS, N_QUERY, OUT, read_design, fingerprint
from fair_eval import trial as nudge
from fair_train import directory, features, load_model, student_state
from protocol import TIMES, HZ, STEPS, hidden, write_npz, write_json

ROOT = Path("runs/run-b-clock")
SOURCES = (JIMMY_15S, "camera", "script")
CLOCK = tuple(ar.clock_condition(k) for k in range(PARTS + 1))
NEW = tuple(dict.fromkeys(CLOCK[1:-1]))
HERE = Path(__file__).resolve()
if not __debug__:
    raise SystemExit("Clock checks require assertions. Run without -O.")
assert (PARTS, STEPS, HZ, N_QUERY, SEEDS) == (20, 300, 20, 20, (11, 29, 47))
assert TIMES.tolist() == [0,27,54,82,109,136,163,190,217,245,272,299]
assert NEW == tuple(f"clock-{n:02d}" for n in range(1, 12))


def path(src, seed, split, name):
    if name in NEW:
        return ROOT / "evaluation" / src / f"seed-{seed}" / split / (name + ".npz")
    return ae.trial(src, seed, split, name)


def design(split):
    groups = [g for g in test_groups() if g.split == split]
    rows = [read_design(g, "q_") for g in groups]
    states = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
    ids = np.repeat(np.arange(12), N_QUERY)
    xy = np.array([g.xy for g in groups], dtype=np.float32)[ids]
    seeds = np.concatenate([g.seed + np.arange(N_QUERY) for g in groups])
    assert len(np.unique(seeds)) == 240
    return states, dict(goal_index=ids, goal_xy=xy, query_seed=seeds, query_state_sha256=fingerprint(states))


def digest(demo, ids, tick):
    if not tick.shape[1]:
        return hashlib.sha256(b"").hexdigest()
    ix = np.arange(len(tick))[:, None], tick
    data = dict(states=student_state(demo["obs"][ix], "rgb" in demo),
                actions=demo["action"][ix], assignment=ids)
    if "rgb" in demo:
        data["pixels"] = demo["rgb"][ix]
    return fingerprint(data)


def prompts(demo):
    # Reuse the exact historical time sampler, including the original unmasked actions.
    specs, hit, valid = ae.prompts(demo["overlap"], True)
    assert CLOCK[0] == "zero" and CLOCK[-1] == "original"
    for k, key in enumerate(CLOCK):
        expected = TIMES[TIMES < 15*k]
        np.testing.assert_array_equal(specs[key], np.tile(expected, (12, 1)))
        assert not ae.masked_actions(key)
        if k:
            end = hit[valid] * k // PARTS
            for scheme in ("prefix", "fixed"):
                ticks = specs[f"{scheme}-{k:02d}"][valid]
                assert (ticks <= end[:, None]).all() and (ticks >= 0).all()
                np.testing.assert_array_equal(ticks[:, -1], end)
                assert ticks.shape[1] == (k+1 if scheme == "prefix" else 12)
    np.testing.assert_array_equal(specs["prefix-20"], specs["complete"])
    assert (specs["complete"][valid, -1] == hit[valid]).all()
    return specs, hit, valid


def check_trial(file, expected):
    with np.load(file) as d:
        for key, value in expected.items():
            assert np.array_equal(d[key], value), (file, key)
        assert float(d["reset_max_error"]) <= 5e-4
        assert np.array_equal(d["finished"], d["final_overlap"] >= .9)
        assert (d["reached"] | ~d["finished"]).all()
        assert np.isfinite(d["finish_m"]).all()
        assert np.allclose(d["finish_m"], np.linalg.norm(d["final_xy"]-d["goal_xy"], axis=1), atol=5e-5)


def audit(stage):
    strict = stage != "preview"
    hashes = {p: h for h, p in (line.split() for line in (ROOT/"frozen.sha256").read_text().splitlines())}
    records = []
    for split in SPLITS:
        states, query = design(split)
        ids = query["goal_index"]
        support = None
        common = np.ones(12, bool)
        for src in SOURCES:
            demo = matched_demos(src, split)
            specs, hit, valid = prompts(demo)
            common &= valid
            if support is None:
                support = demo["seed"]
            np.testing.assert_array_equal(demo["seed"], support)
            assert not np.intersect1d(support, query["query_seed"]).size
            assert np.allclose(demo["obs"][:, :, 21:23], query["goal_xy"][::N_QUERY, None], atol=2e-5)
            changed = demo["obs"].copy()
            changed[..., 21:24] += 1.
            assert np.array_equal(student_state(changed, src=="camera"), student_state(demo["obs"], src=="camera"))
            names = ["zero", "original", "complete", *NEW] + [
                f"{scheme}-{k:02d}" for scheme in ("prefix", "fixed") for k in range(1, 21)]
            prompts_sha = {key: digest(demo, ids, specs[key]) for key in names}
            assert prompts_sha["complete"] == prompts_sha["prefix-20"]
            for seed in SEEDS:
                model = directory(src, seed)/"final.pt"
                sha = hashlib.sha256(model.read_bytes()).hexdigest()
                assert hashes[str(model)] == sha
                cfg = json.loads(model.with_name("config.json").read_text())
                assert (cfg["seed"],cfg["updates"],cfg["transformer_layers"],cfg["heads"],cfg["width"]) == (seed,24000,12,8,256)
                for key in names:
                    file = path(src, seed, split, key)
                    if not file.is_file() and (not strict or (key in NEW and stage != "final")):
                        continue
                    check_trial(file, dict(**query, support_seed=support[ids], aligned=valid[ids],
                                           first_hit=hit[ids], model_sha256=sha, prompt_sha256=prompts_sha[key],
                                           prompt_ticks=specs[key][ids], zero_action_placeholder=False))
                for k in range(21):
                    file = nudge(src, seed, split, "matched", k)
                    with np.load(file) as d:
                        for key, value in query.items():
                            assert np.array_equal(value, d[key]), (file, key)
                        if "model_sha256" in d:
                            assert str(d["model_sha256"]) == sha
                        assert np.array_equal(d["support_waypoints"], np.arange(k))
                        assert np.array_equal(d["support_goal_index"], ids)
                records.append(dict(student=src, seed=seed, region=split, model_sha256=sha,
                                    query_sha256=query["query_state_sha256"], demo_sha256=fingerprint(demo),
                                    prompt_sha256=prompts_sha, first_hit=hit.tolist(),
                                    support_seed=support.tolist(), eligible=valid.tolist()))
            print("Checked", split, src, "eligible", valid.sum(), "/ 12", flush=True)
        assert common.any()
    if strict:
        if stage == "final":
            assert json.loads((ROOT/"validation.json").read_text()) == records
        else:
            write_json(ROOT/"validation.json", records)
    return records


def expand(cache, ids):
    return tuple(tuple(x.index_select(0, ids) for x in layer) for layer in cache)


@torch.inference_mode()
def parity(split, *, sources=SOURCES, seeds=SEEDS, loader=load_model, dest=ROOT):
    """Use real restored query states, with the camera marker hidden, in FP32."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if split == SPLITS[0] and not (dest/"runtime.json").exists():
        write_json(dest/"runtime.json", dict(gpu=torch.cuda.get_device_name(0), torch=str(torch.__version__)))
    rows, query = design(split)
    env = ae.sim_env(240, "neil")
    try:
        _, err = ae.restore(env, rows, query["goal_xy"], True)
        rgb = ae.hidden_frame(env)
        state = ae.numerical(env.unwrapped).clone()
        pixel_query = features(state[:, :21], rgb)
    finally:
        env.close()
    gids = torch.as_tensor(query["goal_index"], device="cuda")
    checks = []
    for src in sources:
        camera = src == "camera"
        demo = matched_demos(src, split)
        specs, hit, valid = prompts(demo)
        q = pixel_query if camera else hidden(state)
        for seed in seeds:
            model = loader(src, seed).requires_grad_(False)
            for scheme, keys in (("clock", (*NEW,"original")),
                                 ("prefix", [f"prefix-{k:02d}" for k in range(1,21)]),
                                 ("fixed", [f"fixed-{k:02d}" for k in range(1,21)])):
                inc, prev = None, 0
                for key in keys:
                    # Fixed resampling can replace earlier slots, so rebuild its cache.
                    ticks = specs[key]
                    ix = np.arange(12)[:, None], ticks
                    s = torch.as_tensor(student_state(demo["obs"][ix], camera), device="cuda")
                    a = torch.as_tensor(demo["action"][ix], device="cuda")
                    pixels = torch.as_tensor(demo["rgb"][ix], device="cuda") if camera else None
                    x = features(s, pixels)
                    full = model.online(expand(model.context(x,a), gids), q)
                    if scheme == "fixed":
                        inc, prev = None, 0
                    if prev:
                        assert np.array_equal(ticks[:, :prev], old)
                    for i in range(prev, ticks.shape[1]):
                        enc = model.state_encoder((x[:, i:i+1]-model.mean)/model.scale)
                        pairs = torch.cat((enc, model.action_encoder(a[:, i:i+1])), dim=1)
                        inc = model.backbone(inputs_embeds=pairs, past_key_values=inc, use_cache=True).past_key_values
                    old, prev = ticks, ticks.shape[1]
                    streamed = model.online(expand(inc, gids), q)
                    torch.testing.assert_close(streamed, full, rtol=0, atol=1e-4)
                    checks.append(dict(student=src, seed=seed, region=split, scheme=scheme, condition=key,
                                       queries=len(q), reset_error=err,
                                       max_abs_error=float((streamed-full).abs().max())))
            print("FP32 parity", split, src, seed, max(c["max_abs_error"] for c in checks[-52:]))
    ar.csv_file(dest/f"parity-{split}.csv", checks)


def batches(split, camera):
    sources = ["camera"] if camera else [JIMMY_15S, "script"]
    todo = [(src, seed, name) for src in sources for seed in SEEDS for name in NEW
            if not path(src, seed, split, name).exists()]
    batch = 3 if camera else 6
    for j in range(0, len(todo), batch):
        yield todo[j:j+batch]


@torch.inference_mode()
def simulate(split, camera):
    """Run the original BF16 control loop. Pack unique prompts across seed boundaries."""
    rows, query = design(split)
    xy, gids = query["goal_xy"], query["goal_index"]
    n = len(gids)
    models, banks = {}, {}
    validation = {(r["student"], r["seed"]):r for r in json.loads((ROOT/"validation.json").read_text())
                  if r["region"] == split}
    env, size = None, 0
    try:
        for jobs in batches(split, camera):
            start_time = time.monotonic()
            if size != len(jobs):
                if env is not None:
                    env.close()
                    env = None
                size = len(jobs)
                env = ae.sim_env(n*size, "neil" if camera else "jimmy")
                resets = {k: np.concatenate([v]*size) for k,v in rows.items()}
                goals = np.concatenate([xy]*size)
            policies, prepared = [], []
            for (src, seed), group in groupby(jobs, lambda item: item[:2]):
                record = validation[src,seed]
                assert record["query_sha256"] == query["query_state_sha256"]
                if src not in banks:
                    demo = matched_demos(src, split)
                    assert fingerprint(demo) == record["demo_sha256"]
                    banks[src] = demo, *prompts(demo)
                demo, specs, hit, valid = banks[src]
                if (src,seed) not in models:
                    assert hashlib.sha256((directory(src,seed)/"final.pt").read_bytes()).hexdigest() == record["model_sha256"]
                    models[src,seed] = load_model(src,seed).requires_grad_(False)
                model = models[src,seed]
                caches = []
                for _, _, key in group:
                    cache, sha = ae.prepare_context(model, demo, gids, key, specs[key], camera)
                    assert sha == record["prompt_sha256"][key]
                    caches.append(cache)
                    prepared.append(dict(model_sha256=record["model_sha256"], prompt_sha256=sha,
                                         prompt_ticks=specs[key][gids], support_seed=demo["seed"][gids],
                                         first_hit=hit[gids], aligned=valid[gids], zero_action_placeholder=False))
                policies.append((model,caches))
            ob, err = ae.restore(env, resets, goals, camera)
            base = env.unwrapped
            state = ae.numerical(base) if camera else ob
            start = (state[:,24:26]-state[:,21:23]).norm(dim=-1)
            seen = torch.zeros(size*n, device="cuda", dtype=torch.bool)
            widths = [len(caches)*n for model,caches in policies]
            for t in range(STEPS):
                q = features(ae.numerical(base)[:,:21], ae.hidden_frame(env)) if camera else hidden(ob)
                chunks = q.split(widths)
                if t == 0:
                    calls = [ae.query_policy(m, c, x) for (m,c),x in zip(policies,chunks)]
                cmd = torch.cat([call(x) for call,x in zip(calls,chunks)])
                if t == 0:
                    first = cmd.clone()
                ob, _, _, truncated, info = env.step(cmd)
                seen |= info["success"]
            final = ae.numerical(base)
            overlap = base.pseudo_render_intersection()
            assert truncated.all() and torch.equal(overlap >= .90, info["success"]) and torch.isfinite(final).all()
            results = dict(start_m=start, finish_m=(final[:,24:26]-final[:,21:23]).norm(dim=-1),
                           reached=seen, finished=info["success"], final_overlap=overlap,
                           final_xy=final[:,24:26], first_action=first)
            values = {k:v.cpu().numpy() for k,v in results.items()}
            for j,(src,seed,key) in enumerate(jobs):
                dest = path(src,seed,split,key)
                assert not dest.exists()
                write_npz(dest, **query, **prepared[j], reset_max_error=err,
                          **{k:v[j*n:(j+1)*n] for k,v in values.items()})
            print(time.strftime("%T"), split, jobs, round(time.monotonic()-start_time,2), "s")
            del calls, policies, caches, cache
    finally:
        if env is not None:
            env.close()


def launch():
    if not os.getenv("CUDA_VISIBLE_DEVICES"):
        raise SystemExit("Set CUDA_VISIBLE_DEVICES to one or two assigned GPU IDs.")
    ids = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    assert 1 <= len(ids) <= 2 and len(set(ids)) == len(ids) and all(x.isdigit() for x in ids)
    subprocess.run([sys.executable, str(HERE.with_name("clock_checks.py"))], check=True,
                   env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
    audit("preflight")
    def worker(item):
        i, gpu = item
        for split in SPLITS[i::len(ids)]:
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
            subprocess.run([sys.executable,str(HERE),stage,split],check=True,env=env)
    for stage in ("parity","numeric","camera"):
        print(time.strftime("%T"), "Starting", stage, ids)
        with ThreadPoolExecutor(max_workers=len(ids)) as pool:
            list(pool.map(worker,enumerate(ids)))
    print(time.strftime("%T"), "Checking all panels and building the paired report")
    subprocess.run([sys.executable, str(HERE.with_name("clock_report.py"))], check=True,
                   env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["preview","preflight","run","final","parity","numeric","camera"])
    parser.add_argument("region", nargs="?", choices=SPLITS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.stage == "run":
        launch()
    elif args.stage in ("preview","preflight","final"):
        audit(args.stage)
    else:
        assert args.region and torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported()
        if args.stage == "parity":
            parity(args.region)
        else:
            simulate(args.region, args.stage == "camera")

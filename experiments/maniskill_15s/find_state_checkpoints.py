"""Search existing sim-state PPO weights using full 15-second ManiSkill rollouts."""
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import torch
from mani_skill.utils import gym_utils
from pusht_state_ppo import load_actor

from compare_script_state_ppo import SCRIPT, wait_for_headroom
from ocbench_script import STEPS, make_env, save_summary


STATE = Path("runs/maniskill-15s/state")
OUT = STATE / "checkpoint-search"
BRANCH = Path("runs/maniskill-branch-ppo/state")
ORIGINAL = Path("runs/variable-goal-ppo-seed21")
SCREEN_BASE = 8150000
VALIDATION_BASE = 8250000


def training_scores(logs):
    scores = {}
    for log in logs:
        metrics = {}
        for line in log.read_text().splitlines():
            match = re.fullmatch(r"eval_(success_once|success_at_end)_mean=([0-9.]+)", line)
            if match:
                metrics[match[1]] = float(match[2])
            elif line.startswith("model saved to "):
                if len(metrics) == 2:
                    scores[Path(line.removeprefix("model saved to "))] = (
                        metrics["success_at_end"], metrics["success_once"])
                metrics = {}
    return scores


def actor_fingerprint(path):
    digest = hashlib.sha256()
    weights = torch.load(path, map_location="cpu", weights_only=True)
    for name in sorted(k for k in weights if k.startswith("actor_mean.")):
        digest.update(name.encode())
        digest.update(weights[name].contiguous().numpy().tobytes())
    return digest.hexdigest()


def inventory():
    scores = training_scores(sorted(STATE.glob("block-*/train.log")))
    files = sorted(STATE.glob("block-*/*.pt"))
    policies = {}
    for path in files:
        actor = actor_fingerprint(path)
        policies.setdefault(actor, []).append(path)
    entries = []
    for paths in policies.values():
        measured = [p for p in paths if p in scores]
        path = max(measured, key=scores.get) if measured else paths[0]
        entries.append((path, paths))
    entries.sort(key=lambda item: (
        int(item[0].parent.name.removeprefix("block-")),
        int(item[0].stem.split("_")[1]) if item[0].stem.startswith("ckpt_") else 1000))
    save_summary(OUT / "inventory.json", dict(
        saved_files=len(files), distinct_actors=len(entries), logged_checkpoints=len(scores),
        checkpoints=[dict(representative=str(p), aliases=list(map(str, aliases)),
                          training_eval_finish_reach=scores.get(p)) for p, aliases in entries]))
    return [p for p, _ in entries], scores


def balanced_starts(base, per_quadrant):
    return [(q, base + 10000*q + i) for i in range(per_quadrant) for q in range(1, 5)]


def archived_starts():
    archive = json.loads((SCRIPT / "summary.json").read_text())
    starts, references = [], {}
    for row in archive["trials"]:
        q, seed = row["quadrant"], row["seed"]
        idx = seed - archive["seed_base"] - 10000*q
        with np.load(SCRIPT / f"q{q}-batch-{idx:04d}.npz", allow_pickle=False) as episode:
            assert int(episode["seed"][0]) == seed
            references[seed] = episode["state"][0, 0].copy()
        starts.append((q, seed))
    assert len(starts) == len(references) == 100
    return starts, references


@torch.inference_mode()
def score(env, path, label, starts, references):
    file_key = str(path.relative_to("runs")).replace("/", "_")
    target = OUT / label / Path(file_key).with_suffix(".json")
    target.parent.mkdir(parents=True, exist_ok=True)
    file_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    if target.exists():
        cached = json.loads(target.read_text())
        assert cached["sha256"] == file_hash
        assert [(t["quadrant"], t["seed"]) for t in cached["trials"]] == starts
        for row in cached["trials"]:
            initial = np.array(row["initial_state"], dtype=np.float32)
            np.testing.assert_array_equal(initial, references.setdefault(row["seed"], initial))
        return cached
    actor = load_actor(path, device="cpu")
    trials = []
    for q, seed in starts:
        wait_for_headroom()
        env.unwrapped.goal_quadrants = (q,)
        obs, _ = env.reset(seed=seed)
        initial = obs[0].numpy().copy()
        assert initial.shape == (31,) and int(env.unwrapped.goal_quadrant.item()) == q
        np.testing.assert_array_equal(initial, references.setdefault(seed, initial))
        first = None
        for step in range(1, STEPS + 1):
            obs, _, _, truncated, info = env.step(actor.act(obs.float()))
            if first is None and info["success"].item():
                first = step
            if bool(truncated.item()) != (step == STEPS):
                raise RuntimeError(f"Unexpected time limit for {path} on seed {seed}")
        finish = bool(info["success"].item())
        overlap = float(env.unwrapped.pseudo_render_intersection().item())
        assert (overlap >= .9) == finish and np.isfinite(obs.numpy()).all()
        trials.append(dict(quadrant=q, seed=seed, first_reach_step=first,
                           finished=finish, final_overlap=overlap, initial_state=initial.tolist()))
    result = dict(checkpoint=str(path), sha256=file_hash, episodes=len(trials),
                  reached=sum(t["first_reach_step"] is not None for t in trials),
                  finished=sum(t["finished"] for t in trials), trials=trials)
    save_summary(target, result)
    return result


def compact(result):
    return {key: value for key, value in result.items() if key != "trials"}


def strongest(results):
    # Finish is the primary metric. Reach breaks ties.
    return max(results, key=lambda row: (row["finished"], row["reached"]))


def five_second_sources():
    branch_rows = json.loads((BRANCH / "evaluation.json").read_text())["validation"]
    branch_best = max(branch_rows, key=lambda r: (r["overall"]["finished_5s"], r["overall"]["reached_5s"]))
    original_rows = json.loads(Path("runs/variable-goal/ppo-selection/val_results.json").read_text())

    def original_totals(row):
        quadrants = [row[f"Q{q}"] for q in range(1, 5)]
        return tuple(sum(round(v["episodes"] * v[metric]) for v in quadrants)
                     for metric in ("success_at_end", "success_once"))

    original_best = max(original_rows, key=original_totals)
    return [
        ("local-seed1-5s", BRANCH, BRANCH.parent / "pipeline.log", Path(branch_best["checkpoint"])),
        ("local-seed21-5s", ORIGINAL, Path("runs/variable-goal/ppo-train.log"), Path(original_best["checkpoint"]))]


def find(env):
    paths, logged = inventory()
    test_starts, test_refs = archived_starts()
    validation_starts = balanced_starts(VALIDATION_BASE, 8)
    screen_starts = balanced_starts(SCREEN_BASE, 2)
    seeds = [{s for _, s in split} for split in [screen_starts, validation_starts, test_starts]]
    assert len(set.union(*seeds)) == sum(map(len, seeds))
    validation_refs, screen_refs = {}, {}
    groups = {}
    for key, root, log, archive_leader in five_second_sources():
        scores = {p: value for p, value in training_scores([log]).items() if p.is_relative_to(root)}
        candidates = sorted(scores, key=lambda p: scores[p], reverse=True)[:3]
        candidates = list(dict.fromkeys([*candidates, archive_leader]))
        rows = [score(env, p, "validation", validation_starts, validation_refs) for p in candidates]
        winner = strongest(rows)
        test = score(env, Path(winner["checkpoint"]), "matched-test", test_starts, test_refs)
        groups[key] = dict(validation=list(map(compact, rows)), test=[compact(test)])
        save_summary(OUT / "five-second-trained.json", groups)
        print(key, compact(test), flush=True)

    screened = []
    for idx, path in enumerate(paths, 1):
        screened.append(score(env, path, "screen", screen_starts, screen_refs))
        if idx % 10 == 0 or idx == len(paths):
            print(f"15-second-trained screen {idx}/{len(paths)}", flush=True)
    ranking = sorted(screened, key=lambda r: (r["finished"], r["reached"],
                     logged.get(Path(r["checkpoint"]), (0, 0))), reverse=True)
    previous = Path(json.loads((STATE / "evaluation.json").read_text())["selected"])
    best_log_finish = max(s[0] for s in logged.values())
    log_leaders = [p for p in paths if logged.get(p, (-1, -1))[0] == best_log_finish]
    best_reach = max(screened, key=lambda r: (r["reached"], r["finished"]))
    candidates = list(dict.fromkeys([*[Path(r["checkpoint"]) for r in ranking[:4]],
                                    Path(best_reach["checkpoint"]), *log_leaders, previous]))
    rows = [score(env, p, "validation", validation_starts, validation_refs) for p in candidates]
    finish_order = sorted(rows, key=lambda r: (r["finished"], r["reached"]), reverse=True)
    finish_winner, runner_up = finish_order[:2]
    reach_winner = max(rows, key=lambda r: (r["reached"], r["finished"]))
    last_block = max((p.parent for p in paths), key=lambda block: int(block.name.removeprefix("block-")))
    earlier_winner = next((r for r in finish_order if Path(r["checkpoint"]).parent != last_block), finish_winner)
    selected = list(dict.fromkeys([finish_winner["checkpoint"], runner_up["checkpoint"],
                                   reach_winner["checkpoint"], earlier_winner["checkpoint"]]))
    # Persist the selection before reading the matched test.
    save_summary(OUT / "selected-15s.json", dict(finish=finish_winner["checkpoint"],
                 runner_up_finish=runner_up["checkpoint"], reach=reach_winner["checkpoint"],
                 earlier_block=earlier_winner["checkpoint"], validation=list(map(compact, rows))))
    tests = [score(env, Path(p), "matched-test", test_starts, test_refs) for p in selected]
    groups["local-15s"] = dict(screen=list(map(compact, ranking)), validation=list(map(compact, rows)),
                               best_validation_finish=finish_winner["checkpoint"],
                               runner_up_validation_finish=runner_up["checkpoint"],
                               best_earlier_block=earlier_winner["checkpoint"],
                               best_validation_reach=reach_winner["checkpoint"], test=list(map(compact, tests)))
    save_summary(OUT / "results.json", dict(environment=env.unwrapped.spec.id, horizon_steps=STEPS,
                 control_hz=20, overlap_threshold=.9, backend="physx_cpu", screen_base=SCREEN_BASE,
                 validation_base=VALIDATION_BASE, matched_test_archive=str(SCRIPT), groups=groups))
    for row in tests:
        print("local-15s", compact(row), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    wait_for_headroom()
    OUT.mkdir(parents=True, exist_ok=True)
    env = make_env(False)
    try:
        assert gym_utils.find_max_episode_steps_value(env) == STEPS == 300
        assert env.unwrapped.control_freq == 20 and env.unwrapped.intersection_thresh == .9
        find(env)
    finally:
        env.close()

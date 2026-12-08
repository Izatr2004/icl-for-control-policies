"""Repeat the frozen ManiSkill PPO and direct-script student evaluations at five context sizes."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from collect import actor, record_policy, sim_env
from evaluate import rollout_student
from model_training import experiment_dir, load_student
from protocol import EPISODES, HZ, JIMMY, QUERY_STARTS, ROOT, STEPS, TIMES, group_file, groups, hidden, write_json, write_npz
from refit_policy import Execution, RefitMotor
from refit_run import OUT as REFIT, QUERIES, SEEDS, SUPPORT, bank_path, study_groups
from repair_eval import Cohort
from repair_train import ScriptData, rollout


OUT = ROOT / "matched-context-0-8"
DOSES = (0, 1, 2, 4, 8)
CONDITIONS = [(0, "none")] + [(k, c) for k in DOSES[1:] for c in ("correct", "wrong")]
REGIONS = ("id", "q4")
EVALUATIONS = (("matched", "script"), ("matched", "jimmy"), ("jimmy-original", "jimmy"))


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cohort_groups(panel, region):
    if panel == "matched":
        return study_groups("new-" + region), SUPPORT, QUERIES
    return [g for g in groups() if g.split == region], EPISODES, QUERY_STARTS


def cohort_starts(panel, group):
    return bank_path("starts", group) if panel == "matched" else group_file("starts", group)


def teacher_bank(panel, source, group):
    if panel == "jimmy-original":
        return group_file(source, group)
    if source == "script":
        return bank_path("data", group)
    return OUT / "jimmy-demonstrations" / (group.key + ".npz")


def trial_path(panel, source, seed, region, k, condition):
    return OUT / "rollouts" / panel / source / f"seed-{seed}" / region / f"{condition}-{k:02d}.npz"


def register():
    selections = json.loads((REFIT / "selection.json").read_text())
    weights = {"script": {}, "jimmy": {}}
    for seed in SEEDS:
        script = selections[str(seed)]["retrained"]
        if file_hash(Path(script["path"])) != script["sha256"]:
            raise ValueError("Direct-script checkpoint differs from the frozen selection")
        weights["script"][str(seed)] = dict(path=script["path"], sha256=script["sha256"], mode=script["selection"]["mode"])
        path = experiment_dir("jimmy", seed) / "best.pt"
        weights["jimmy"][str(seed)] = dict(path=str(path), sha256=file_hash(path))
    teacher_hash = json.loads((ROOT / "reports/jimmy/source.json").read_text())["files"][str(JIMMY)]
    if file_hash(JIMMY) != teacher_hash:
        raise ValueError("Jimmy's PPO differs from the teacher used for distillation")
    goal_splits = {}
    for panel in ("matched", "jimmy-original"):
        goal_splits[panel] = {}
        for region in REGIONS:
            selected, supports, queries = cohort_groups(panel, region)
            goal_splits[panel][region] = dict(
                goals=[g.__dict__ for g in selected], support_slots=supports, query_starts_per_goal=queries)
    spec = dict(context_counts=DOSES, conditions=CONDITIONS, training_seeds=SEEDS, steps=STEPS, hz=HZ,
                weights=weights, jimmy_teacher_sha256=teacher_hash, cohorts=goal_splits,
                primary="Compare the two frozen students on the direct-script refit's 48 held-out goals. "
                        "Each gets its own teacher's demos from the same physical support starts.",
                replication="Repeat the Jimmy student on its originally published 24 held-out goals.",
                success="Native T overlap >= 0.90 at the end of 300 control steps.",
                prompt_order="For each query seed, use a nested prefix of the permutation seeded by query_seed + 405380. "
                             "Wrong-goal prompts use another goal in the same quadrant.")
    dest = OUT / "protocol.json"
    if dest.exists() and json.loads(dest.read_text()) != json.loads(json.dumps(spec)):
        raise ValueError("Stored evaluation protocol differs from this run")
    write_json(dest, spec)


@torch.inference_mode()
def collect_jimmy(region):
    gs, supports, queries = cohort_groups("matched", region)
    pending = [g for g in gs if not teacher_bank("matched", "jimmy", g).exists()]
    if not pending:
        return
    # Hold fixed the native poses and velocities used to collect the script demonstrations.
    batch_groups, episodes = 6, supports + queries
    env = sim_env(batch_groups * episodes, "jimmy")
    try:
        policy = actor("jimmy", env)
        for offset in range(0, len(pending), batch_groups):
            batch = pending[offset:offset + batch_groups]
            slots = batch + [batch[-1]] * (batch_groups - len(batch))
            starts = []
            for group in slots:
                with np.load(cohort_starts("matched", group)) as data:
                    starts.append({key: data[key] for key in data.files})
            rows = {key: np.concatenate([r[key] for r in starts]) for key in starts[0]}
            xy = np.repeat([g.xy for g in slots], episodes, axis=0)
            arrays, error = record_policy(env, policy, rows, xy)
            for j, group in enumerate(batch):
                bounds = slice(j * episodes, (j + 1) * episodes)
                write_npz(teacher_bank("matched", "jimmy", group),
                          seed=group.seed + np.arange(episodes), **{k: v[bounds] for k, v in arrays.items()})
            print("Collected Jimmy PPO rollouts for", [g.key for g in batch], "reset error", error, flush=True)
    finally:
        env.close()


def jimmy_tokens(panel, gs, supports, queries):
    support_obs, support_act, query_obs, query_act = [], [], [], []
    for group in gs:
        with np.load(teacher_bank(panel, "jimmy", group)) as bank:
            np.testing.assert_array_equal(bank["seed"], group.seed + np.arange(supports + queries))
            obs = hidden(bank["obs"][:, TIMES])
            act = bank["action"][:, TIMES]
            support_obs.append(obs[:supports])
            support_act.append(act[:supports])
            query_obs.append(obs[supports:])
            query_act.append(act[supports:])
    return tuple(torch.as_tensor(a, device="cuda") for a in (
        np.stack(support_obs), np.stack(support_act), np.concatenate(query_obs), np.concatenate(query_act)))


@torch.inference_mode()
def evaluate(panel, source, region, seed):
    if (panel, source) not in EVALUATIONS:
        raise ValueError((panel, source))
    selection = json.loads((OUT / "protocol.json").read_text())["weights"][source][str(seed)]
    if file_hash(Path(selection["path"])) != selection["sha256"]:
        raise ValueError("Checkpoint changed after registration")
    gs, supports, queries = cohort_groups(panel, region)
    cohort = Cohort(region, group_list=gs, starts_archive=lambda g: cohort_starts(panel, g),
                    support_size=supports, query_count=queries)
    if source == "script":
        model = RefitMotor().cuda().eval()
        model.load_state_dict(torch.load(selection["path"], map_location="cuda", weights_only=True)["model"])
        bank = ScriptData(region, group_list=gs, archive=lambda g: teacher_bank(panel, source, g), per_goal=supports)
    else:
        model = load_student(source, seed)
        support_obs, support_act, query_obs, query_act = jimmy_tokens(panel, gs, supports, queries)

    env = sim_env(cohort.n, source)
    try:
        for k, condition in CONDITIONS:
            dest = trial_path(panel, source, seed, region, k, condition)
            if dest.exists():
                with np.load(dest) as saved:
                    if str(saved["sha256"]) != selection["sha256"]:
                        raise ValueError(f"Checkpoint mismatch in {dest}")
                continue
            assigned = cohort.wrong[cohort.gid] if condition == "wrong" else cohort.gid
            order = cohort.order[:, :k]
            if source == "script":
                conditions = [(k, condition, selection["mode"])]
                detail, row = rollout(model, env, cohort, bank, conditions, runner=Execution)[0]
                detail["reset_max_abs_error"] = row["reset_error"]
            else:
                indices = (torch.as_tensor(assigned[:, None], device="cuda"), torch.as_tensor(order, device="cuda"))
                detail = rollout_student(model, env, support_obs[indices].flatten(1, 2), support_act[indices].flatten(1, 2),
                                         cohort.rows, cohort.xy, query_obs, query_act)
                detail["start_cm"] = 100 * detail.pop("start_m")
                detail["finish_cm"] = 100 * detail.pop("finish_m")
            detail.update(sha256=selection["sha256"], query_seed=cohort.seeds, goal_index=cohort.gid,
                          goal_xy=cohort.xy, support_goal_index=assigned, support_episode_order=order,
                          simulator_precision="native-fp32", steps=STEPS)
            write_npz(dest, **detail)
            print(panel, source, region, seed, k, condition, "finished", int(detail["finished"].sum()),
                  "/", cohort.n, flush=True)
    finally:
        env.close()


def plan():
    jobs = [(f"collect-jimmy-{r}", True, [], ["matched_context", "collect", r]) for r in REGIONS]
    evaluations = []
    for seed in SEEDS:
        for region in REGIONS:
            for panel, source in EVALUATIONS:
                name = f"eval-{panel}-{source}-{region}-{seed}"
                deps = [f"collect-jimmy-{region}"] if (panel, source) == ("matched", "jimmy") else []
                jobs.append((name, True, deps, ["matched_context", "evaluate", panel, source, region, str(seed)]))
                evaluations.append(name)
    jobs.append(("report", False, evaluations, ["matched_context_report"]))
    return jobs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("schedule")
    commands.add_parser("register")
    commands.add_parser("collect").add_argument("region", choices=REGIONS)
    ev = commands.add_parser("evaluate")
    ev.add_argument("panel", choices=("matched", "jimmy-original"))
    ev.add_argument("source", choices=("jimmy", "script"))
    ev.add_argument("region", choices=REGIONS)
    ev.add_argument("seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.command in ("schedule", "register"):
        register()
        if args.command == "schedule":
            from schedule import main
            main(OUT / "jobs", plan, wait_for_neil=False, max_devices=4)
    elif args.command == "collect":
        collect_jimmy(args.region)
    else:
        evaluate(args.panel, args.source, args.region, args.seed)

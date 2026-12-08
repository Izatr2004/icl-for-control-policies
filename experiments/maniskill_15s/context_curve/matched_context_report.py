"""Audit the paired starts, compare the two ICL curves, and check the original test cohorts."""
import json
import numpy as np

from evaluate import trial_file, wrong_goals
from matched_context import (CONDITIONS, DOSES, EVALUATIONS, OUT, REGIONS, SEEDS, cohort_groups,
                             cohort_starts, teacher_bank, trial_path)
from protocol import STEPS, write_json
from refit_test import trial as refit_trial, write_csv
from report import ci


NAMES = {"jimmy": "Jimmy state PPO", "script": "OCBench-style direct script"}
REGION_NAMES = {"id": "Q1–Q3", "q4": "Q4"}
METRICS = ("finished", "reached", "start_cm", "finish_cm", "overlap")


def verify_teacher_banks(panel, region, selected, support, queries):
    sources = [source for p, source in EVALUATIONS if p == panel]
    totals = {s: {"finished": 0, "reached": 0, "starts": 0} for s in sources}
    initial_distances = []
    max_error = 0.
    for group in selected:
        with np.load(cohort_starts(panel, group)) as archived:
            initial = archived["obs"]
        initial_distances.extend(100 * np.linalg.norm(initial[support:, 24:26] - group.xy, axis=-1))
        for s in sources:
            with np.load(teacher_bank(panel, s, group)) as bank:
                np.testing.assert_array_equal(bank["seed"], group.seed + np.arange(support + queries))
                obs = bank["obs"][:, 0]
                assert obs.shape == initial.shape == (support + queries, 31)
                error = np.abs(obs - initial)
                for rotation in (slice(17, 21), slice(27, 31)):
                    error[:, rotation] = np.minimum(error[:, rotation].max(-1),
                                                     np.abs(obs[:, rotation] + initial[:, rotation]).max(-1))[:, None]
                max_error = max(max_error, float(error.max()))
                overlap = bank["overlap"][support:]
                assert overlap.shape == (queries, STEPS)
                totals[s]["reached"] += int((overlap >= .9).any(axis=1).sum())
                totals[s]["finished"] += int((overlap[:, -1] >= .9).sum())
                totals[s]["starts"] += queries
    if max_error > 5e-4:
        raise ValueError(f"Teacher demonstrations did not start on the registered poses in {panel}/{region}: {max_error}")
    return totals, np.asarray(initial_distances), max_error


def historical_file(panel, source, seed, region, k, condition):
    if panel == "jimmy-original":
        return trial_file("jimmy", seed, region, k, condition)
    if source == "script" and k in (0, 1):
        return refit_trial("retrained", seed, "new-" + region, k, condition).with_suffix(".npz")
    return None


def load_conditions(panel, source, region, protocol, initial, repeats):
    gs, support, queries = cohort_groups(panel, region)
    expected_seeds = np.concatenate([g.seed + np.arange(support, support + queries) for g in gs])
    gids = np.repeat(np.arange(len(gs)), queries)
    xy = np.asarray([g.xy for g in gs], dtype=np.float32)[gids]
    wrong = wrong_goals(gs)[gids]
    quadrants = np.array([g.quadrant for g in gs])
    assert np.all(wrong != gids) and np.array_equal(quadrants[wrong], quadrants[gids])
    order = np.stack([np.random.default_rng(int(n) + 405380).permutation(support) for n in expected_seeds])
    shape = (len(SEEDS), len(gs), queries)
    result = {}
    for k, condition in CONDITIONS:
        metrics = {name: [] for name in METRICS}
        for seed in SEEDS:
            path = trial_path(panel, source, seed, region, k, condition)
            with np.load(path) as data:
                assert str(data["sha256"]) == protocol["weights"][source][str(seed)]["sha256"]
                assert str(data["simulator_precision"]) == "native-fp32" and int(data["steps"]) == STEPS
                assert float(data["reset_max_abs_error"]) <= 5e-4
                np.testing.assert_array_equal(data["goal_index"], gids)
                np.testing.assert_array_equal(data["goal_xy"], xy)
                np.testing.assert_array_equal(data["query_seed"], expected_seeds)
                assigned = wrong if condition == "wrong" else gids
                np.testing.assert_array_equal(data["support_goal_index"], assigned)
                np.testing.assert_array_equal(data["support_episode_order"], order[:, :k])
                np.testing.assert_allclose(data["start_cm"], initial, rtol=0, atol=.005)
                np.testing.assert_array_equal(data["finished"], data["overlap"] >= .9)
                assert np.all(data["reached"] | ~data["finished"])
                for name in METRICS:
                    assert data[name].shape == gids.shape and np.isfinite(data[name]).all()
                    metrics[name].append(data[name])
                old_file = historical_file(panel, source, seed, region, k, condition)
                if old_file is not None:
                    with np.load(old_file) as old:
                        for name in ("query_seed", "goal_index", "support_goal_index", "support_episode_order"):
                            np.testing.assert_array_equal(old[name], data[name])
                        repeats.append(dict(panel=panel, source=source, region=region, demos=k, condition=condition,
                                            seed=seed, trials=len(gids), previous_finished=int(old["finished"].sum()),
                                            rerun_finished=int(data["finished"].sum()),
                                            changed_finish=int((data["finished"] != old["finished"]).sum())))
        result[k, condition] = {name: np.stack(values).reshape(shape) for name, values in metrics.items()}
    return result


def summarize(panel, source, region, data):
    rows = []
    empty = data[0, "none"]["finish_cm"]
    for k, condition in CONDITIONS:
        values = data[k, condition]
        n = values["finished"].size
        start, finish = values["start_cm"], values["finish_cm"]
        previous = DOSES[DOSES.index(k) - 1] if k else None
        increment = None
        if k:
            before = data[previous, condition if previous else "none"]["finish_cm"]
            increment = float((before - finish).mean()) / (k - previous)
        rows.append(dict(panel=panel, source=source, region=region, demos=k, condition=condition,
                         goals=empty.shape[1], distinct_starts=empty[0].size, training_seeds=len(SEEDS),
                         trials=n, finished=int(values["finished"].sum()), finish_pct=100 * values["finished"].mean(),
                         reached=int(values["reached"].sum()), reach_pct=100 * values["reached"].mean(),
                         mean_final_overlap=values["overlap"].mean(), start_cm=start.mean(), finish_cm=finish.mean(),
                         progress_cm=(start - finish).mean(), progress_per_demo_cm=(start - finish).mean() / k if k else None,
                         distance_gain_over_empty_cm=(empty - finish).mean(), previous_demos=previous,
                         distance_gain_per_added_demo_cm=increment))
    return rows


def paired_effects(all_data):
    effects = []
    for region in REGIONS:
        jimmy = all_data["matched", "jimmy", region]
        script = all_data["matched", "script", region]
        for k, condition in CONDITIONS:
            a, b = jimmy[k, condition], script[k, condition]
            delta = 100 * (a["finished"].astype(float) - b["finished"].astype(float))
            distance = b["finish_cm"] - a["finish_cm"]
            low, high = ci(delta)
            dist_low, dist_high = ci(distance)
            effects.append(dict(region=region, demos=k, condition=condition, paired_trials=delta.size,
                                finish_jimmy_minus_script_pp=delta.mean(), low_pp=low, high_pp=high,
                                distance_script_minus_jimmy_cm=distance.mean(), low_cm=dist_low, high_cm=dist_high))
    return effects


def plot(out, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), sharex=True, sharey="row", layout="constrained")
    for j, region in enumerate(REGIONS):
        for source, color, marker in (("jimmy", "#176699", "o"), ("script", "#ab501c", "s")):
            selected = [r for r in rows if (r["panel"], r["source"], r["region"]) == ("matched", source, region)
                        and r["condition"] in ("none", "correct")]
            for ax, key in zip(axes[:, j], ("finish_pct", "finish_cm")):
                ax.plot(DOSES, [r[key] for r in selected], marker=marker, color=color, label=NAMES[source])
        axes[0, j].set_title("New Q1–Q3 goals" if region == "id" else "Held-out Q4 goals")
        axes[1, j].set_xlabel("Correct demonstrations")
        for ax in axes[:, j]:
            ax.set_xticks(DOSES)
            ax.grid(alpha=.2)
    axes[0, 0].set(ylabel="Success at 15 seconds (%)", ylim=(0, 100))
    axes[1, 0].set_ylabel("Final distance to target (cm)")
    axes[1, 0].set_ylim(bottom=0)
    axes[0, 1].legend(loc="upper right", frameon=False)
    fig.suptitle("ManiSkill Push-T ICL on matched starts")
    fig.savefig(out / "context-curve.png", dpi=160)
    plt.close(fig)


def report():
    protocol = json.loads((OUT / "protocol.json").read_text())
    out = OUT / "reports"
    out.mkdir(parents=True, exist_ok=True)
    all_data, ceilings, repeats, rows = {}, [], [], []
    max_error = 0.
    for region in REGIONS:
        for panel in ("matched", "jimmy-original"):
            gs, support, queries = cohort_groups(panel, region)
            counts, initial, error = verify_teacher_banks(panel, region, gs, support, queries)
            max_error = max(max_error, error)
            for source, teacher in counts.items():
                ceilings.append(dict(panel=panel, region=region, source=source, **teacher))
                data = load_conditions(panel, source, region, protocol, initial, repeats)
                all_data[panel, source, region] = data
                rows.extend(summarize(panel, source, region, data))
    matched = sum(r["trials"] for r in rows if r["panel"] == "matched")
    total = sum(r["trials"] for r in rows)
    assert matched == 20736 and total == 31104 and len(rows) == 54
    write_csv(out / "by-demo-count.csv", rows)
    write_csv(out / "paired-effects.csv", paired_effects(all_data))
    write_csv(out / "teachers.csv", ceilings)
    write_csv(out / "historical-repeats.csv", repeats)
    plot(out, rows)
    lines = ["# ManiSkill ICL at 0, 1, 2, 4 and 8 demonstrations", "",
             "Both frozen students faced the same 48 held-out goals and 384 physical starts, using their own teachers’ demonstrations. Each percentage covers 192 starts per region across three training seeds. Success requires at least 90% native T overlap at the 15-second deadline.", "",
             "| Demonstration source | Goal region | 0 | 1 | 2 | 4 | 8 |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for source in ("jimmy", "script"):
        for region in REGIONS:
            data = all_data["matched", source, region]
            values = [data[k, "correct" if k else "none"]["finished"].mean() for k in DOSES]
            lines.append("| " + " | ".join([NAMES[source], REGION_NAMES[region], *[f"{v:.1%}" for v in values]]) + " |")
    lines.extend(["", "## Jimmy student on its original test goals", "",
                  "This repeat uses the original 12 goals per region with 16 query starts per goal. The matched comparison above uses 24 goals per region with eight query starts per goal.", "",
                  "| Goal region | 0 | 1 | 2 | 4 | 8 |", "|---|---:|---:|---:|---:|---:|"])
    for region in REGIONS:
        d = all_data["jimmy-original", "jimmy", region]
        vals = [f'{d[k, "correct" if k else "none"]["finished"].mean():.1%}' for k in DOSES]
        lines.append("| " + " | ".join([REGION_NAMES[region], *vals]) + " |")
    lines.extend(["", "Each nonempty context size also has a same-quadrant wrong-goal control. The CSV includes success at any step, final success, distance to the target and distance gained per additional demonstration. The paired intervals resample whole goals and training seeds. Jimmy’s Clifford ICL student trained on 1,440 numerical PPO trajectories. The direct-script student trained on 2,880 scripted trajectories with a demonstration encoder and a separate motor transformer.", "",
                  "[Detailed outcomes](by-demo-count.csv) · [Context curve](context-curve.png) · [Paired intervals](paired-effects.csv) · [Teacher success](teachers.csv) · [Earlier results on repeated starts](historical-repeats.csv) · [Frozen protocol](../protocol.json)"])
    (out / "results.md").write_text("\n".join(lines) + "\n")
    write_json(out / "audit.json", dict(physical_starts_in_matched_comparison=384,
               matched_rollouts=matched, jimmy_original_rollouts=total - matched, total_rollouts=total,
               steps_per_rollout=STEPS, maximum_teacher_start_error=max_error, conditions_per_seed_and_region=len(CONDITIONS)))


if __name__ == "__main__":
    report()

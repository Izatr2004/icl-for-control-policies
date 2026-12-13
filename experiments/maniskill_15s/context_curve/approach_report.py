"""Audit the paired trials and publish the continuous-demo curves and endpoint controls."""
import argparse
import csv
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt
import numpy as np

from approach_data import PARTS, ROOT, SPLITS
from fair_design import N_QUERY, SEEDS, SOURCES, STATE_15S, OUT
from protocol import HZ, ROOT as ORIGINAL, STEPS, TIMES


REPORT = ROOT / "report"
STUDENTS = ("historical", *SOURCES)
LABELS = {"historical": "Earlier state PPO", "jimmy": "State PPO", "camera": "Camera PPO",
          "script": "Direct script", "clock": "Full 15-second attempt", "prefix": "Growing prefix",
          "fixed": "12 samples per prefix"}
REGIONS = {"id": "New targets in Q1–Q3", "q4": "Held-out quadrant Q4"}
CONTROLS = ("zero", "first", "last", "hit", "first_repeat", "last_repeat", "hit_repeat",
            "original", "original_zero_actions", "complete")
MEASURES = ("finish_pct", "reach_pct", "distance_cm")
FIELDS = ("goal_index", "query_seed", "goal_xy", "support_seed", "first_hit", "aligned",
          "query_state_sha256", "model_sha256")


def csv_file(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def conditions(historical):
    names = list(CONTROLS)
    for label in ("prefix", "fixed"):
        names.extend(f"{label}-{k:02d}" for k in range(1, PARTS + 1))
    if historical:
        names.extend(f"clock-{k:02d}" for k in range(1, len(TIMES)))
    return names


def clock_condition(k):
    # Pair t is revealed after its 20 Hz tick, including t=299 only at 15 seconds.
    count = np.searchsorted(TIMES, STEPS * k // PARTS, side="left")
    if count == 0:
        return "zero"
    return "original" if count == len(TIMES) else f"clock-{count:02d}"


def read_panel(source, split, audit, shared, seeds=SEEDS, subset=None):
    historical = source == "historical"
    count, repeats = (24, 8) if historical else (12, N_QUERY)
    names = conditions(historical) if subset is None else subset
    panel = {key: [] for key in names}
    expected = np.repeat(np.arange(count), repeats)
    for seed in seeds:
        folder = ROOT / "evaluation" / source / f"seed-{seed}" / split
        with np.load(folder / "zero.npz") as zero:
            reference = {key: zero[key] for key in FIELDS}
            start = zero["start_m"]
        assert np.array_equal(reference["goal_index"], expected)
        assert not np.intersect1d(reference["query_seed"], reference["support_seed"]).size
        if not historical:
            assert source in STATE_15S or reference["aligned"].all()
            with np.load(OUT / "evaluation" / source / f"seed-{seed}" / split / "matched-00.npz") as old:
                for key in ("goal_index", "query_seed", "goal_xy", "query_state_sha256"):
                    assert np.array_equal(reference[key], old[key])
        else:
            old_folder = ORIGINAL / "matched-context-0-8/rollouts/matched/jimmy" / f"seed-{seed}" / split
            with np.load(old_folder / "correct-01.npz") as old:
                assert np.array_equal(reference["query_seed"], old["query_seed"])
                assert str(reference["model_sha256"]) == str(old["sha256"])
                assert np.array_equal(reference["support_seed"], old["query_seed"] - 20
                                      - np.tile(np.arange(repeats), count) + old["support_episode_order"][:, 0])
                published = old["finished"]
        group = ("earlier" if historical else "standard", split)
        for key in ("goal_index", "query_seed", "goal_xy", "support_seed", "query_state_sha256"):
            prior = shared.setdefault((group, key), reference[key])
            assert np.array_equal(prior, reference[key]), (source, seed, split, key)
        valid = reference["aligned"]
        hit = reference["first_hit"]
        check = dict(student=source, region=split, seed=seed, trials=len(expected),
                     aligned=int(valid.sum()), model_sha256=str(reference["model_sha256"]),
                     query_state_sha256=str(reference["query_state_sha256"]))
        metrics = {}
        for name in names:
            with np.load(folder / (name + ".npz")) as d:
                assert all(np.array_equal(reference[key], d[key]) for key in FIELDS)
                assert np.allclose(d["start_m"], start, atol=5e-5)
                assert float(d["reset_max_error"]) <= 5e-4
                assert np.array_equal(d["final_overlap"] >= .90, d["finished"])
                assert np.all(d["reached"] | ~d["finished"])
                ticks = d["prompt_ticks"]
                if name == "complete":
                    assert np.array_equal(ticks[valid], hit[valid,None] * np.arange(PARTS+1) // PARTS)
                if name.startswith(("prefix-", "fixed-")):
                    k = int(name[-2:])
                    assert np.array_equal(ticks[valid, -1], hit[valid] * k // PARTS)
                    if name.startswith("prefix-"):
                        assert ticks.shape[1] == k + 1
                        assert np.array_equal(ticks[valid], hit[valid,None] * np.arange(k+1) // PARTS)
                    else:
                        assert ticks.shape[1] == len(TIMES)
                    assert (np.diff(ticks, axis=1) >= 0).all()
                if name in ("original", "original_zero_actions"):
                    assert (ticks == TIMES).all()
                if name.startswith("clock-"):
                    assert (ticks == TIMES[:int(name[-2:])]).all()
                if name in ("first", "last", "first_repeat", "last_repeat", "hit", "hit_repeat"):
                    assert bool(d["zero_action_placeholder"])
                    assert ticks.shape[1] == (len(TIMES) if name.endswith("_repeat") else 1)
                    t = {"first": 0, "last": STEPS-1, "hit": hit[valid,None]}[name.split("_")[0]]
                    assert (ticks[valid] == t).all()
                values = np.stack((100.*d["finished"], 100.*d["reached"], 100.*d["finish_m"]))
                panel[name].append(values)
                if name in ("complete", "prefix-20"):
                    metrics[name] = (str(d["prompt_sha256"]), d["finished"], d["reached"], d["first_action"])
                if name == "original" and historical:
                    check.update(archived_original_finishes=int(published.sum()),
                                 replay_original_finishes=int(d["finished"].sum()))
        if subset is None:
            full, repeat = metrics["prefix-20"], metrics["complete"]
            assert full[0] == repeat[0]
            check.update(equal_prompt_hash=True, full_prompt_sha256=full[0],
                         finish_disagreements=int((full[1][valid] != repeat[1][valid]).sum()),
                         reach_disagreements=int((full[2][valid] != repeat[2][valid]).sum()),
                         max_first_action_difference=float(abs(full[3][valid] - repeat[3][valid]).max()))
        audit.append(check)
        if seed == seeds[0]:
            initial_valid, initial_hit = valid, hit
        else:
            assert np.array_equal(valid, initial_valid) and np.array_equal(hit, initial_hit)
    return {k: np.stack(v) for k, v in panel.items()}, initial_valid, expected, initial_hit


def bootstrap_weights(split, gids, keep, seeds=SEEDS):
    # Common draws preserve pairing across prompts, sources and the three training seeds.
    rng = np.random.default_rng(312550 + SPLITS.index(split))
    goals = np.unique(gids)
    strata = goals % 3 if split == "id" else np.zeros_like(goals)
    draws = 3000
    weight = np.zeros((draws, len(goals)))
    for q in np.unique(strata):
        ids = np.flatnonzero(strata == q)
        weight[:, ids] = rng.multinomial(len(ids), np.full(len(ids), 1/len(ids)), size=draws)
    seed = rng.multinomial(len(seeds), np.full(len(seeds), 1/len(seeds)), size=draws)
    factors = seed[:, :, None] * weight[:, None, :]
    sizes = np.bincount(gids[keep], minlength=len(goals))
    denominator = weight @ sizes * len(seeds)
    if not np.any(denominator):
        raise ValueError("No eligible demonstrations in this split")
    return factors[denominator>0] / denominator[denominator>0, None, None]


def summary(arr, keep, w):
    sums = np.where(keep, arr, 0).reshape(arr.shape[0], len(MEASURES), w.shape[-1], -1).sum(-1)
    means = arr[:, :, keep].mean(axis=(0, 2))
    low, high = np.percentile(np.einsum("rsg,smg->rm", w, sums), (2.5, 97.5), axis=0)
    stats = {}
    for i, metric in enumerate(MEASURES):
        stats.update({metric: float(means[i]), metric+"_lo": float(low[i]), metric+"_hi": float(high[i])})
    return stats


def aggregate(sources=STUDENTS, available=None, pair_to_first=False):
    rows, contrasts, checks, per_seed, shared = [], [], [], [], {}
    paired = {}
    for src in sources:
        for split in SPLITS:
            seeds = SEEDS if available is None else available[split]
            panel, valid, gids, hit = read_panel(src, split, checks, shared, seeds)
            if pair_to_first and src != sources[0]:
                valid = valid & paired[f"{sources[0]}_{split}_aligned"]
            paired[f"{src}_{split}_seeds"] = list(seeds)
            paired[f"{src}_{split}_keys"] = list(panel)
            values = np.stack(list(panel.values())).astype(np.float32)
            for i, name in enumerate(panel):
                if name.startswith(("prefix-", "fixed-", "hit")) or name == "complete":
                    values[i, :, :, ~valid] = np.nan
            paired[f"{src}_{split}_outcomes"] = values
            paired[f"{src}_{split}_hit"] = hit
            paired[f"{src}_{split}_aligned"] = valid
            cohort = ("earlier" if src == "historical" else "standard", split)
            for key in ("query_seed", "goal_index", "goal_xy", "support_seed"):
                paired[f"{src}_{split}_{key}"] = shared[cohort, key]
            for scope, keep in (("all", np.ones_like(valid)), ("aligned", valid)):
                w = bootstrap_weights(split, gids, keep, seeds)
                base = dict(student=src, region=split, sample=scope, starts=int(keep.sum()),
                            trials=int(keep.sum() * len(seeds)))
                def add(scheme, k, name):
                    arr = panel[name]
                    data = dict(**base, scheme=scheme, fraction=k, condition=name)
                    rows.append(dict(**data, finishes=int(np.rint(arr[:,0,keep].sum()/100)),
                                     reaches=int(np.rint(arr[:,1,keep].sum()/100)),
                                     **summary(arr, keep, w)))
                    for i, seed in enumerate(seeds):
                        per_seed.append(data | {"seed": seed, "trials": int(keep.sum())} |
                                        {key: float(val) for key, val in zip(MEASURES, arr[i][:,keep].mean(1))})
                for name in CONTROLS:
                    if scope == "all" and name in ("hit", "hit_repeat", "complete"):
                        continue
                    add("control", "", name)
                schemes = ["prefix", "fixed"] if scope == "aligned" else []
                if src == "historical":
                    schemes.append("clock")
                for scheme in schemes:
                    for k in range(PARTS+1):
                        name = clock_condition(k) if scheme == "clock" else (f"{scheme}-{k:02d}" if k else "zero")
                        add(scheme, k, name)
                pairs = [("last", "first"), ("last_repeat","first_repeat"), ("last_repeat","original"),
                         ("last_repeat", "last"), ("last", "zero"),
                         ("original_zero_actions","original"), ("original","zero")]
                if scope == "aligned":
                    pairs += [("prefix-20","zero"), ("fixed-20","zero"), ("prefix-20","complete"),
                              ("prefix-20", "prefix-01"), ("fixed-20","fixed-01"),
                              ("last_repeat","hit_repeat"), ("original","fixed-20"), ("original","prefix-20")]
                for a, b in pairs:
                    contrasts.append(dict(**base, condition_a=a, condition_b=b,
                                          **summary(panel[a]-panel[b], keep, w)))
            print(src, split, "validated", len(panel), "conditions across", len(seeds), "seeds", flush=True)
    return rows, contrasts, checks, per_seed, paired


def exposure(paired):
    """Measure what each of the original 12 observations reveals, including failed demos."""
    root = ORIGINAL / "matched-context-0-8"
    output, profiles = [], {}
    for split in SPLITS:
        folder = root / "jimmy-demonstrations" / ("new-" + split)
        prefix = f"historical_{split}_"
        g, support = paired[prefix + "goal_index"], paired[prefix + "support_seed"]
        observations, overlaps = [], []
        for i in np.unique(g):
            with np.load(folder / f"g{i:03}.npz") as bank:
                ix = np.searchsorted(bank["seed"], support[g == i])
                assert np.array_equal(bank["seed"][ix], support[g == i])
                observations.append(bank["obs"][ix])
                overlaps.append(bank["overlap"][ix])
        seen = np.concatenate(observations)
        dist = 100 * np.linalg.norm(seen[:, :, 24:26] - seen[:, :, 21:23], axis=-1)
        hits = np.concatenate(overlaps) >= .9
        first = np.where(hits.any(1), hits.argmax(1) + 1, 0)
        assert np.array_equal(first, paired[prefix + "hit"])
        # Pre-action pose t corresponds to the outcome of action t-1.
        # No original assigned support is within 1 cm of the goal at reset.
        assert np.all(dist[:, 0] > 1)
        aligned = np.column_stack((np.zeros(len(g), dtype=bool), hits[:, TIMES[1:]-1]))
        for i, t in enumerate(TIMES):
            output.append(dict(region=split, slot=i+1, tick=int(t), seconds=float(t/HZ),
                               assignments=len(g), within_1cm=int((dist[:, t] <= 1).sum()),
                               aligned=int(aligned[:, i].sum()), median_cm=float(np.median(dist[:, t]))))
        profiles[split] = dict(median_hit=float(np.median(first[first > 0]) / HZ),
                               median_slots=float(np.median(aligned.sum(1))),
                               near=int((dist[:, -1] <= 1).sum()), n=len(g))
        paired[prefix + "sample_aligned"] = aligned
        paired[prefix + "sample_distance_cm"] = dist[:, TIMES]
    return output, profiles


def source_pairs(paired, sources=None):
    sources = SOURCES if sources is None else sources
    rows = []
    for split in SPLITS:
        gids = paired[f"{sources[0]}_{split}_goal_index"]
        seeds = paired[f"{sources[0]}_{split}_seeds"]
        keep = paired[f"{sources[0]}_{split}_aligned"]
        w = bootstrap_weights(split, gids, keep, seeds)
        for i, a in enumerate(sources):
            for b in sources[i+1:]:
                pa, pb = f"{a}_{split}_", f"{b}_{split}_"
                assert paired[pa + "keys"] == paired[pb + "keys"]
                assert paired[pa + "seeds"] == paired[pb + "seeds"]
                assert np.array_equal(paired[pa+"support_seed"], paired[pb+"support_seed"])
                assert np.array_equal(paired[pa+"query_seed"], paired[pb+"query_seed"])
                diff = paired[pa+"outcomes"] - paired[pb+"outcomes"]
                for key, arr in zip(paired[pa+"keys"], diff):
                    rows.append(dict(region=split, student_a=a, student_b=b, condition=key,
                                     trials=int(keep.sum() * len(seeds)), **summary(arr, keep, w)))
    return rows


INK, MUTED, GRID = "#182F42", "#476174", "#D5E2E9"
TEAL, BLUE, ORANGE, GRAY = "#00796B", "#265BB3", "#C35219", "#658296"
COLORS = dict(zip((*SOURCES, "clock", "prefix", "fixed"), (TEAL, BLUE, ORANGE, TEAL, BLUE, ORANGE)))
NAMES = {"finish_pct": "At goal at 15 s (%)", "reach_pct": "Reached at least once (%)",
         "distance_cm": "Final distance (cm)"}
WIDTH, HEIGHT = 13.5, 9


def style():
    fonts = Path("/usr/share/fonts/truetype/lato")
    for font in fonts.glob("Lato-*.ttf"):
        font_manager.fontManager.addfont(font)
    plt.rcParams.update({"font.family": "Lato" if fonts.exists() else "DejaVu Sans",
                         "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.spines.right": False, "axes.spines.left": False,
                         "axes.spines.top": False, "axes.edgecolor": GRID, "axes.axisbelow": True,
                         "pdf.fonttype": 42, "font.size": 11, "lines.solid_capstyle": "round"})


def page(number, section, title, subtitle):
    fig = plt.figure(figsize=(WIDTH, HEIGHT))
    fig.text(.055, .95, "MANISKILL PUSH-T     /     IN-CONTEXT CONTROL", color=TEAL,
             fontsize=10, weight="bold")
    section = ("INTERIM     /     " if REPORT.name == "interim" else "") + section.upper()
    fig.text(.945, .95, section + f"     /     {number:02}", ha="right", color=MUTED, fontsize=10)
    fig.text(.055, .889, title, weight="bold", fontsize=23)
    fig.text(.055, .851, subtitle, fontsize=12, color=MUTED)
    return fig


def parity_stats():
    with (ROOT / "first_action_parity.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(SEEDS)*len(SPLITS)*2
    assert {(int(d["seed"]), d["region"], d["scheme"]) for d in rows} == {
        (seed, split, kind) for seed in SEEDS for split in SPLITS for kind in ("clock", "approach")}
    error = max(float(d["max_action_error"]) for d in rows)
    assert error <= .0001
    return sum(int(d["trials"]) for d in rows), error


def footer(fig, line1, line2):
    fig.add_artist(plt.Line2D([.055, .945], [.115, .115], color=GRID, lw=1))
    fig.text(.055, .077, line1, size=11, weight="bold")
    fig.text(.055, .046, line2, size=10.5, color=MUTED)


def export(fig, pdf, filename):
    for t in fig.texts:
        # All page text is in figure coordinates. Catch unexpected clipping.
        bounds = t.get_window_extent(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
        if bounds.x0 < 0 or bounds.x1 > 1:
            raise ValueError(f"Text exceeds page width in {filename}: {t.get_text()}")
    fig.savefig(REPORT / (filename + ".png"), dpi=160)
    pdf.savefig(fig)
    plt.close(fig)


def at(rows, source, region, sample, condition):
    return next(d for d in rows if d["student"] == source and d["region"] == region
                and d["sample"] == sample and d["condition"] == condition and d["scheme"] == "control")


def curve(rows, source, region, sample, scheme):
    a = [d for d in rows if d["student"] == source and d["region"] == region
         and d["sample"] == sample and d["scheme"] == scheme]
    assert [d["fraction"] for d in a] == list(range(PARTS+1))
    return a


def controls_page(rows, profiles, pdf):
    fig = page(1, "Earlier state student", "How much does the last observation tell the student?",
               "Each row changes the teacher prompt. The same frozen student then attempts the task from independent starts.")
    labels = ("No context", "First observation once", "Last observation once", "First observation × 12",
              "Last observation × 12", "12 original observations", "Original demo with actions")
    names = ("zero", "first", "last", "first_repeat", "last_repeat", "original_zero_actions", "original")
    y = np.arange(len(names))[::-1]
    for j, split in enumerate(SPLITS):
        ax = fig.add_axes([.27 + j*.35, .247, .308, .495])
        data = [at(rows, "historical", split, "all", name) for name in names]
        vals = [d["finish_pct"] for d in data]
        ax.barh(y, vals, height=.54, color=[GRAY, GRAY, GRAY, BLUE, BLUE, TEAL, TEAL])
        ax.set_xlim(0, 100)
        ax.set_ylim(-.65, len(y)-.35)
        ax.set_title(REGIONS[split], weight="bold", loc="left", size=14, pad=14, color=INK)
        ax.set_yticks(y, labels if j == 0 else [""]*len(y), color=INK, size=11.5)
        ax.set_xlabel("At goal at 15 s (%)", labelpad=8, weight="bold")
        ax.tick_params(axis="both", length=0, pad=7)
        ax.grid(axis="x", color=GRID, lw=.8)
        for yi, d in zip(y, data):
            ax.text(d["finish_pct"]+1.5, yi, f"{d['finish_pct']:.1f}%  ({d['finishes']})",
                    va="center", fontsize=10.5, weight="bold")
    p = profiles["id"]
    fig.text(.055, .793, "The first six rows contain no teacher action information. The final row is the original 12-pair prompt.",
             size=11, color=BLUE, weight="bold")
    trials = [at(rows, "historical", split, "all", "zero")["trials"] for split in SPLITS]
    footer(fig, f"On Q1–Q3 the teacher’s last visible T center was within 1 cm of the target in {p['near']} of {p['n']} assigned demonstrations.",
           f"Counts are finishes out of {trials[0]} runs on Q1–Q3 and {trials[1]} on Q4. Each region uses 24 goals × 8 starts, with {trials[0]//192} and {trials[1]//192} model seeds respectively.")
    export(fig, pdf, "01_endpoint_controls")


def exposure_page(rows, slots, profiles, pdf):
    fig = page(2, "Earlier state student", "One full demo contains many views of the aligned T",
               "The original 15-second prompt used 12 observation and action pairs. Later pairs record the teacher holding the T near the target.")
    for j, split in enumerate(SPLITS):
        pts = [r for r in slots if r["region"] == split]
        p = profiles[split]
        x = np.array([r["seconds"] for r in pts])
        ax = fig.add_axes([.087 + j*.464, .557, .39, .195])
        ax.set_title(REGIONS[split], weight="bold", loc="left", size=14, pad=12, color=INK)
        ax.bar(x, [100*r["aligned"]/r["assignments"] for r in pts], color=TEAL, width=.85)
        ax.set_xlim(-.65,15.6)
        ax.set_ylim(0,103)
        ax.set_xticks(x, np.arange(1,13))
        ax.set_ylabel("Demos aligned (%)", weight="bold")
        ax.set_xlabel("Observation number in the original demo")
        ax.tick_params(length=0, pad=5)
        ax.grid(axis="y", color=GRID, lw=.8)
        fig.text(.087 + j*.464, .453,
                 f"Median first alignment at {p['median_hit']:.2f} s. Median of {p['median_slots']:.0f} aligned samples out of 12.",
                 color=TEAL, weight="bold", size=10.6)
        ax = fig.add_axes([.087+j*.464, .222, .39, .195])
        a = curve(rows, "historical", split, "all", "clock")
        for key, color, name in (("reach_pct", BLUE, "Reached at least once"), ("finish_pct", ORANGE, "At goal at 15 s")):
            ax.plot([d["fraction"]*15/PARTS for d in a], [d[key] for d in a],
                    color=color, label=name, lw=2, marker="o", ms=4)
        ax.set_xlim(-.2,15.25)
        ax.set_ylim(-2,103)
        ax.set_xticks(np.arange(0,16,3))
        ax.set_xlabel("Seconds of the original 15-second demo revealed")
        ax.set_ylabel("Student success (%)", weight="bold")
        ax.tick_params(length=0, pad=5)
        ax.grid(axis="y", color=GRID, lw=.8)
        if j == 0:
            ax.legend(frameon=False, ncol=1, loc="upper left", fontsize=9)
    n, error = parity_stats()
    footer(fig, f"The first action agreed within {error:.1e} across {n:,} checks of incremental versus all-at-once input at the same starting state.",
           "Each step reveals another 0.75 s. Consecutive steps can show the same prompt. At 20/20 the lower graphs use exactly the original full demo.")
    export(fig, pdf, "02_full_episode")



def curves_page(rows, pdf, scheme, sources=None):
    earlier = scheme is None
    if earlier:
        number, tag, filename = 3, "Earlier state student", "03_original_student"
        title = "Stopping at first alignment changes the result"
        subtitle = "Both curves stop at first alignment. The growing prompt adds a pair at each step. The fixed prompt resamples the same time span."
        which = [(name, "historical", name) for name in ("prefix", "fixed")]
        counts = [at(rows, "historical", split, "aligned", "zero")["trials"] for split in SPLITS]
        full = at(rows, "historical", "id", "aligned", "original")["finish_pct"]
        note = f"Each point uses {counts[0]} runs on Q1–Q3 and {counts[1]} runs on Q4. The original 15 s demo gave {full:.1f}% final success on this same Q1–Q3 subset."
        detail = "Only assignments with a visible first alignment are included. Each fraction covers part of the teacher’s approach, typically about 2 s in total."
    else:
        number, tag = (5 if scheme == "prefix" else 6), "Matched students"
        if scheme == "prefix":
            title = "One continuous demonstration, revealed in 20 parts"
            subtitle = "Each step appends one observation and action pair. At 20/20 the student sees the reset and all 20 samples through first alignment."
        else:
            title = "The same time cutoffs with a fixed prompt length"
            subtitle = "Every nonempty prompt uses 12 pairs sampled evenly over the visible portion. Short prefixes can repeat observations."
        which = [(s, s, scheme) for s in (SOURCES if sources is None else sources)]
        counts = [at(rows, which[0][1], split, "aligned", "zero")["trials"] for split in SPLITS]
        note = f"Each student has {counts[0]} trials per point on Q1–Q3 and {counts[1]} on Q4, with 20 independent starts per target across 3 model seeds."
        if sources is not None:
            number = 1 if scheme == "prefix" else 2
            tag = "15 s PPO follow-up"
        filename = f"0{number}_matched_{scheme}"
        detail = "Each teacher starts from the same demo reset and follows its own path. These frozen students trained on separate one-second nudges."
    fig = page(number, tag, title, subtitle)
    grid = fig.add_gridspec(3, 2, left=.103, right=.944, top=.709, bottom=.206, hspace=.28, wspace=.18)
    for i, metric in enumerate(MEASURES):
        plots = []
        band_top = 0
        for j, split in enumerate(SPLITS):
            ax = fig.add_subplot(grid[i, j])
            plots.append(ax)
            if i == 0:
                ax.set_title(REGIONS[split], weight="bold", loc="left", size=13.5, pad=9, color=INK)
            x = np.arange(PARTS+1)
            for idx, (label, source, group) in enumerate(which):
                data = curve(rows, source, split, "aligned", group)
                y = [d[metric] for d in data]
                high = [d[metric+"_hi"] for d in data]
                low = [d[metric+"_lo"] for d in data]
                band_top = max(band_top, max(high))
                ax.fill_between(x, low, high, color=COLORS[label], alpha=.09, lw=0)
                ax.plot(x, y, marker=("o", "s", "^")[idx], markersize=3.9, lw=1.9, color=COLORS[label],
                        label=LABELS[label], linestyle=("-", "--", "-.")[idx])
            if i == j == 0:
                fig.legend(*ax.get_legend_handles_labels(), bbox_to_anchor=(.05,.824), loc="upper left",
                           ncol=3, frameon=False, fontsize=11.5, handlelength=3)
            if j == 0:
                ax.set_ylabel(NAMES[metric], weight="bold", labelpad=9, size=10.5)
            ax.grid(axis="y", color=GRID, lw=.75)
            ax.set_xlim(-.33, 20.33)
            ax.set_xticks(x)
            ax.tick_params(axis="x", labelbottom=i == 2, labelsize=9.5, pad=6, length=2.5, color=GRID)
            ax.tick_params(axis="y", labelsize=10, pad=5, length=0)
            if i == 2:
                ax.set_xlabel("Twentieths of one demo shown", weight="bold", labelpad=7)
        for ax in plots:
            upper = max(band_top*1.055, 1)
            if metric.endswith("pct"):
                upper = min(upper, 104)
            ax.set_ylim(-upper*.045, upper)
            ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=4, min_n_ticks=3))
    footer(fig, note, detail + " Shading shows pointwise 95% intervals.")
    export(fig, pdf, filename)


def twelve_slots(rows, pdf):
    fig = page(4, "Earlier state student", "What changes when every prompt has 12 samples?",
               "These trials use the same goals, resets, model seeds and successful teacher assignments. Only the content of the 12 slots changes.")
    labels = ("First pose × 12", "First aligned pose × 12", "Last visible pose × 12",
              "Approach to first alignment", "Full episode, actions zeroed", "Full episode with actions")
    keys = ("first_repeat", "hit_repeat", "last_repeat", "fixed-20", "original_zero_actions", "original")
    y = np.array([6,5,4,2.5,1.5,.5])
    for j, split in enumerate(SPLITS):
        ax = fig.add_axes([.262 + .354*j, .255, .312, .466])
        sub = [d for d in rows if d["student"] == "historical" and d["region"] == split
               and d["sample"] == "aligned" and d["scheme"] in ("control", "fixed")]
        data = [next(d for d in sub if d["condition"] == key) for key in keys]
        ax.set_title(REGIONS[split] + f"    ·    {data[0]['trials']} trials", weight="bold",
                     loc="left", size=13, pad=13, color=INK)
        for m, shift, color, name in (("finish_pct", .16, TEAL, "At goal at 15 s"),
                                      ("reach_pct", -.16, BLUE, "Reached at least once")):
            values = [d[m] for d in data]
            ax.barh(y+shift, values, height=.265, label=name, color=color)
            for yi, value in zip(y+shift, values):
                ax.text(value+1.25, yi, f"{value:.1f}%", va="center", color=color, weight="bold", size=10)
        ax.set_xlim(0,100)
        ax.set_ylim(-.05,6.55)
        ax.set_yticks(y, labels if not j else [""]*len(y), color=INK, size=11.5)
        ax.set_xlabel("Student success (%)", weight="bold", labelpad=8)
        ax.tick_params(length=0, pad=6)
        ax.grid(axis="x", color=GRID, lw=.8)
        ax.axhline(3.25, color=GRID, lw=1)
        if not j:
            fig.legend(*ax.get_legend_handles_labels(), bbox_to_anchor=(.05,.825), loc="upper left",
                       ncol=2, frameon=False, fontsize=11.5)
    fig.text(.055, .156, "The first three prompts repeat a single observation with zero actions. The approach and full episode each sample 12 times at equal intervals.",
             color=MUTED, size=10.7)
    footer(fig, "The first aligned pose and the last visible pose can carry different information even when both meet the task criterion.",
           "The robot can still be moving at first alignment. The control repeats the entire visible observation, including the robot’s configuration.")
    export(fig, pdf, "04_twelve_samples")


def endpoint_page(rows, checks, pdf):
    fig = page(7, "Replication", "What counts as one complete demonstration?",
               "At 20/20 the approach prompt ends at first alignment. A separate replay rebuilds that same input directly from the teacher trajectory.")
    headers = [("Student", .055), ("No context", .28), ("20/20", .391), ("Replay", .498), ("Fixed 12", .608),
               ("15 s demo", .73), ("Last × 12", .845)]
    for j, split in enumerate(SPLITS):
        top = .769 - j*.302
        fig.text(.055, top, REGIONS[split], weight="bold", color=TEAL, size=14)
        for key, x in headers:
            fig.text(x, top-.045, key, fontsize=11.25, color=MUTED, weight="bold")
        for i, source in enumerate(STUDENTS):
            y = top-.094-i*.045
            fig.add_artist(plt.Line2D([.055, .945], [y+.031, y+.031], color=GRID, lw=.8))
            fig.text(.055, y, LABELS[source], fontsize=11.5, weight="bold" if i == 0 else "normal")
            def control(name):
                return at(rows, source, split, "aligned", name)
            cells = [control("zero"), curve(rows, source, split, "aligned", "prefix")[-1],
                     control("complete"), curve(rows, source, split, "aligned", "fixed")[-1],
                     control("original"), control("last_repeat")]
            for d, (_, x) in zip(cells, headers[1:]):
                fig.text(x, y, f"{d['finish_pct']:.2f}%", fontsize=11.5)
    n = sum(d["aligned"] for d in checks)
    mismatch = sum(d["finish_disagreements"] for d in checks)
    fig.text(.055, .169, "All entries are final success on the subset with an observed teacher alignment. The earlier student has its own goals and starts.",
             size=10.7, color=MUTED)
    footer(fig, f"All {len(checks)} prompt hashes matched. Independent simulator replays gave the same finish label on {n-mismatch:,} of {n:,} paired runs.",
           "Matching context does not guarantee identical physics. Batched scene placement and numerical variation can change a close contact.")
    export(fig, pdf, "07_full_demo_check")


def methods_page(rows, checks, pdf):
    fig = page(8, "Study design", "Reading the curves",
               "The teacher sees the goal. The transformer must infer it from context and control the robot for a separate 15-second attempt.")
    archive = sum(d["archived_original_finishes"] for d in checks
                  if d["student"] == "historical" and d["region"] == "id") / 576 * 100
    replay = at(rows, "historical", "id", "all", "original")["finish_pct"]
    parts = [
        ("One continuous demonstration", [
            "Slice the teacher trajectory in time from reset through its first",
            "90% overlap. Reveal 5%, 10%, …, 100% and restart the student",
            "for each fraction. A 0 means no context. The 20 parts come",
            "from a single run and share a single hidden goal."]),
        ("Earlier state student", [
            "The earlier transformer trained on complete 15 s prompts.",
            "Its original single-demo assignment is replayed for each start.",
            f"Q1–Q3 final success was {archive:.1f}% in the archive and {replay:.1f}% here.",
            "Pages 1–2 include every assigned demo, even teacher misses."]),
        ("Matched state, camera and script students", [
            "These transformers trained on one-second waypoint nudges.",
            "One continuous trajectory changes the kind of context they see.",
            "The numerical students use 28 fields. The camera student uses",
            "21 robot fields plus RGB with the goal marker removed."]),
        ("Comparing the three sources", [
            "For each goal, take the first shared reset where all three teachers",
            "succeed. Their paths and times can differ. The student always",
            "starts independently. The script provides synthetic behavior.",
            "Jimmy’s older state PPO was trained with a 5 s deadline."]),
        ("Measuring task success", [
            "A reach needs at least 90% T overlap once. A finish needs that",
            "overlap at the end of 300 steps at 20 Hz. Orientation matters.",
            "Final distance is the mean distance between centers in cm.",
            "A smaller distance can coexist with low alignment success."]),
        ("Uncertainty and interpretation", [
            "Pointwise intervals resample whole goals and training seeds",
            "3,000 times, keeping all starts and matched conditions together.",
            "The same three model seeds appear at every fraction. Short",
            "prompts also change which token positions the model sees."])]
    for i, (title, lines) in enumerate(parts):
        x, y = .055 + .46*(i%2), .773-.211*(i//2)
        fig.text(x, y, title, fontsize=14, color=TEAL, weight="bold")
        for ix, line in enumerate(lines):
            fig.text(x, y-.042-.029*ix, line, fontsize=11.2)
    footer(fig, "All models were frozen for this evaluation. The earlier and matched students have different training contexts and test cohorts.",
           "The accompanying files include all fractions, reach and finish counts, distance, paired differences, exposure measurements and replay checks.")
    export(fig, pdf, "08_methods")



def notes(rows, checks, profiles):
    p = profiles["id"]
    total = sum(c["aligned"] for c in checks)
    diff = sum(c["finish_disagreements"] for c in checks)
    trials, error = parity_stats()
    return f"""ManiSkill Push-T | One continuous demonstration
================================================

Start with continuous_demo_results.pdf. All scores measure frozen ICL students
running closed loop for 300 control steps at 20 Hz. The goal affects the teacher
and the scorer. Its coordinates and visual marker are hidden from the student.
The observed T pose can still give away the goal.

The two definitions of a complete demo
--------------------------------------
* The approach ends at the first 90% alignment, usually a few seconds in.
  Step k of 20 exposes floor(k * first_hit / 20) ticks. Prefix k includes the
  reset and the k cumulative observation/action samples. At k=20 this is 21
  samples from ONE trajectory. The fixed version samples 12 pairs evenly
  through the same time cutoff each time. It can revisit frames, especially
  when very little of the demonstration has been revealed. At zero both
  schemes use no teacher information. The query starts independently each time.
* The original full episode covers all 15 seconds, sampled at 12 pre-action
  frames with indices {TIMES.tolist()}. To reproduce the earlier result,
  the clock series reveals original pairs before tick 15*k. Adjacent steps
  can reuse the same prompt and outcome. Step 20 is the original one-demo
  trial, including behavior after the first alignment. The full set of
  assignments is plotted on page 2. Both cohorts are provided in metrics.csv.
* We separately checked the original student's first action on identical
  reset states at all three seeds and both regions. The CPU float32 check
  feeds the same samples either incrementally using the transformer's cache
  or packed all at once. It tests both the full 15 s and first-alignment
  definitions. The maximum absolute action difference was {error:.3g} in
  {trials:,} comparisons. This check is independent of the simulator rollouts.
* A "hit" observation is the state immediately after the first successful
  action. "last" is the final observation paired with an action, at 14.95 s.
  Single and repeated observation controls use zero action placeholders.
  Original_zero_actions retains all 12 different original observations and
  replaces each teacher action with zeros. A repeated observation tests
  whether the pose is informative at a familiar sequence length. It does
  not isolate attention, position, or the contribution of the robot state.

Matched evaluation and limitations
-----------------------------------
* Historical means the earlier state-PPO student. It uses the archived
  permutation's first demo and the same queries as the 0/1/2/4/8 sweep,
  with 24 goals and 8 starts in each region. In Q1–Q3 the last visible T
  center was within 1 cm in {p['near']}/{p['n']} assignments. The median number
  of originally sampled aligned poses was {p['median_slots']:.0f} of 12. Timing follows
  post-action overlap, so observation t>0 uses the overlap from action t-1.
* The matched students are the three original 24,000-update transformers.
  Each trained with a single source, 60 targets, 1,440 query trajectories
  and 2,400 one-second clips. Each camera input uses robot state and hidden-
  goal RGB. The other inputs use simulator state without the goal. These
  frozen students trained on separate nudges. Continuous support is a change
  in context distribution. No student was retrained on the present test.
* The state teacher is Jimmy's earlier 5 s PPO. The camera teacher is the
  single-camera Clifford checkpoint fifteen-cycle-13-scale-0.25.pt. The
  direct demonstrations come from the synthetic OC-Bench-style controller.
  Teacher histories differ. None of the student scores measures teacher skill.
* For each of 12 targets per region, all three teachers start from one shared
  native reset and follow their own trajectories, with different first-hit
  times. Each target has 20 independent physical query starts common across
  students, fractions and seeds. Each of the 24 targets used the first start
  in deterministic seed order at which all three teachers reached alignment
  before the last control step. We tried 12 candidates per goal and 60 extra
  candidates for the one goal with no common success. Only demonstrated
  success is selected. We never screen student queries for success.
* The earlier cohort includes teacher failures in the "all" controls.
  The "aligned" subset excludes any demo without a visible first-hit frame.
  Within each subset every contrast uses paired starts. Both subsets coincide
  for the three matched students. Do not add them together.
* All {len(checks)} prompt digests for the independently reconstructed full approach
  equal their corresponding 20/20 prompt digests. In {diff} of {total} valid paired
  trials, the two separate simulations disagreed on the final success label.
  Fixed seeds and identical recorded starting states do not guarantee
  bit-identical batched GPU physics or policy inputs after restoration.
* Finish means at least 90% T overlap after 15 s. Reach means at least 90%
  overlap at any point. Both include orientation. Distance is the final XY
  center gap in cm. Intervals are pointwise percentiles across 3,000 paired
  resamples of whole targets and training seeds, stratified by quadrant,
  retaining all starts per selected target. There are only three model seeds.
  Intervals for rare events, especially all-zero results, can understate
  uncertainty. They do not provide simultaneous coverage over the 20 steps.

Files
-----
metrics.csv             Rates, trial counts, distances and pointwise 95% limits
per_seed.csv            The same means separately for each model seed
paired_effects.csv      Condition A minus B on matched starts
paired_sources.csv      Matched student A minus B at identical conditions
original_exposure.csv   How many archived teacher poses were aligned by slot
first_action_parity.csv First action with incremental and whole-demo input
replay_checks.csv       Prompt, model and reset hashes with replay disagreements
selected.json           Chosen support reset and first-hit tick by teacher
all_support_counts.json Common successful demonstrations among candidates
paired_outcomes.npz     Compact paired outcomes and query / demo identifiers

Student IDs are historical, jimmy (matched state PPO), camera and script.
id denotes new goals in Q1–Q3. q4 denotes the unseen quadrant. Fraction k
ranges from 0 to 20. A rate difference is in percentage points. Distance
differences are in cm, so a negative change is closer. Each *_outcomes
array is indexed by condition (*_keys), training seed {list(SEEDS)}, metric
[finish in percent, reach in percent, distance in cm], and physical query
start. Invalid first-hit trials are NaN. *_hit is in control ticks. Use
*_aligned to select the common subset. Coordinates in *_goal_xy are meters.
The historical *_sample_aligned and *_sample_distance_cm data are indexed
by physical query start and original prompt slot. * denotes student_region.
"""


def publish(files, dest):
    deliverable = ROOT / "report" / "continuous_demo_results.zip"
    deliverable.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_suffix(".part")
    with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for item in [*files, ROOT / "first_action_parity.csv"]:
            bundle.write(item, item.name)
    with zipfile.ZipFile(temp) as bundle:
        assert bundle.testzip() is None
    if REPORT.name == "interim" and (ROOT / "done" / "report").exists():
        raise RuntimeError("The full report is already available")
    temp.replace(deliverable)
    print("Saved", deliverable, flush=True)


def matched_preview():
    """A single matched training seed, limited to conditions shared by all six cells."""
    seed = SEEDS[0]
    dirs = [ROOT / "evaluation" / source / f"seed-{seed}" / split for source in SOURCES for split in SPLITS]
    common = [key for key in conditions(False) if all((d / (key + ".npz")).is_file() for d in dirs)]
    assert "complete" in common and "zero" in common
    rows, shared = [], {}
    for source in SOURCES:
        for split in SPLITS:
            panel, valid, _, _ = read_panel(source, split, [], shared, (seed,), common)
            assert valid.all()
            for key, arr in panel.items():
                rows.append(dict(student=source, region=split, seed=seed, condition=key, trials=len(valid),
                                 finishes=int(round(arr[0,0].sum()/100)), reaches=int(round(arr[0,1].sum()/100)),
                                 **dict(zip(MEASURES, arr[0].mean(axis=1)))))
    return rows


def matched_preview_page(rows, pdf):
    fig = page(5, "Matched students", "An early check on the three matched students",
               "One model seed is available for these conditions. Each student gets 240 separate attempts per region from the same physical starts.")
    columns = [("Student", .055), ("No demo", .26), ("Full approach", .379),
               ("Reached", .544), ("Distance before", .67), ("Distance after", .836)]
    for j, split in enumerate(SPLITS):
        y0 = .77 - j*.253
        fig.text(.055, y0, REGIONS[split], weight="bold", color=TEAL, size=14)
        for title, x in columns:
            fig.text(x, y0-.044, title, color=MUTED, weight="bold", size=11.5)
        for i, source in enumerate(SOURCES):
            by_key = {d["condition"]: d for d in rows if d["student"] == source and d["region"] == split}
            zero, full = by_key["zero"], by_key["complete"]
            cells = (LABELS[source], f"{zero['finishes']} / 240", f"{full['finishes']} / 240",
                     f"{full['reaches']} / 240", f"{zero['distance_cm']:.1f} cm", f"{full['distance_cm']:.1f} cm")
            y = y0 - .095 - i*.045
            fig.add_artist(plt.Line2D([.055, .945], [y+.031, y+.031], color=GRID, lw=.8))
            for k, (value, (_, x)) in enumerate(zip(cells, columns)):
                fig.text(x, y, value, size=11.5, weight="bold" if k == 2 else "normal")
    fig.text(.055, .254, "No demo and full approach count final successes. Reached counts any alignment during the full-approach trial.", size=11)
    fig.text(.055, .214, "Distances show the mean final center gap without a demo and with the full approach. Lower is better.", size=11)
    fig.text(.055, .174, "The full approach uses an independent reconstruction of the 21 pairs through first alignment. The remaining model seeds are pending.", size=11)
    footer(fig, "These students trained on one-second nudges. The continuous demonstration changes the input they see at evaluation.",
           "This preview uses seed 11 only. The matched students use a different test set from the earlier state student on pages 1–4.")
    export(fig, pdf, "05_matched_preview")


def interim():
    """Publish the earlier sweeps and available matched conditions while GPU jobs queue."""
    global REPORT
    REPORT = ROOT / "interim"
    REPORT.mkdir(parents=True, exist_ok=True)
    available = {s: [seed for seed in SEEDS if (ROOT / "done" / f"eval-historical-{seed}-{s}").exists()]
                 for s in SPLITS}
    assert all(len(v) >= 2 for v in available.values())
    rows, effects, checks, per_seed, paired = aggregate(("historical",), available)
    slots, profiles = exposure(paired)
    preview = matched_preview()
    tables = {"metrics": rows, "paired_effects": effects, "replay_checks": checks,
              "per_seed": per_seed, "original_exposure": slots, "matched_preview": preview}
    for key, data in tables.items():
        csv_file(REPORT / (key + ".csv"), data)
    np.savez_compressed(REPORT / "paired_outcomes.npz", **paired)
    style()
    dest = REPORT / "interim_continuous_demo.pdf"
    with PdfPages(dest, metadata={"Title": "Interim results | One continuous demonstration"}) as pdf:
        controls_page(rows, profiles, pdf)
        exposure_page(rows, slots, profiles, pdf)
        curves_page(rows, pdf, None)
        twelve_slots(rows, pdf)
        matched_preview_page(preview, pdf)
    text = notes(rows, checks, profiles)
    intro = f"""INTERIM RESULTS    /    Earlier state PPO student and matched preview

The earlier model is the transformer trained on complete demonstrations
from Jimmy’s original PPO teacher. Q1–Q3 use seeds {available["id"]}.
Q4 uses seeds {available["q4"]}. Pages 1–4 include only complete 0–20 sweeps.
The full package will replace this archive at the same download path
after every remaining job finishes.

Page 5 and matched_preview.csv show the separate one-seed preview for the
three matched students. The CSV includes only conditions available for all
three students in both regions at seed 11. The condition named complete
is the independent full-approach control. No missing points were estimated.
The rest of the files in this interim archive cover the earlier student.

Open interim_continuous_demo.pdf. All rates are percentages of independent
15-second attempts by a frozen ICL student. The model sees the demonstrated T
pose, with the target coordinates removed. A near-goal pose can reveal where
the goal is. A finish requires at least 90% overlap at step 300. A reach
requires at least one such step. Center distance is measured in cm.
The clock series includes all assigned demos. The approach series includes
only those with a recorded first alignment. All contrasts are paired within
each region and subset. The shaded 95% intervals resample targets and model
seeds 3,000 times. There are few seeds and the intervals are pointwise.
For rare successes these intervals can understate uncertainty.

"""
    body = text[text.index("The two definitions"):text.index("* All ")]
    audit = text[text.index("* All "):text.index("* Finish means")]
    legend = text[text.index("Files\n-----"):]
    legend = "\n".join(line for line in legend.splitlines() if not line.startswith(
        ("paired_sources.csv", "selected.json", "all_support_counts.json")))
    legend = legend.replace(f"training seed {list(SEEDS)}", "training seed (*_seeds)")
    (REPORT / "README.txt").write_text(intro + body + audit + "\n" + legend + "\n")
    figures = ("01_endpoint_controls", "02_full_episode", "03_original_student", "04_twelve_samples", "05_matched_preview")
    publish([dest, REPORT / "README.txt", REPORT / "paired_outcomes.npz",
             *[REPORT / (k + ".csv") for k in tables], *[REPORT / (k+".png") for k in figures]], dest)


def main():
    REPORT.mkdir(exist_ok=True, parents=True)
    style()
    rows, contrasts, checks, per_seed, paired = aggregate()
    slots, profiles = exposure(paired)
    assert len(checks) == len(STUDENTS)*len(SEEDS)*len(SPLITS)
    assert clock_condition(PARTS) == "original"
    for split in SPLITS:
        for sample in ("all", "aligned"):
            old = at(rows, "historical", split, sample, "original")
            last = curve(rows, "historical", split, sample, "clock")[-1]
            assert all(old[m] == last[m] for m in MEASURES)
    tables = {"metrics": rows, "paired_effects": contrasts, "paired_sources": source_pairs(paired),
              "replay_checks": checks, "per_seed": per_seed, "original_exposure": slots}
    for label, table in tables.items():
        csv_file(REPORT / (label + ".csv"), table)
    np.savez_compressed(REPORT / "paired_outcomes.npz", **paired)
    (REPORT / "README.txt").write_text(notes(rows, checks, profiles))
    dest = REPORT / "continuous_demo_results.pdf"
    with PdfPages(dest, metadata={"Title": "ManiSkill Push-T | One continuous demonstration"}) as pdf:
        controls_page(rows, profiles, pdf)
        exposure_page(rows, slots, profiles, pdf)
        curves_page(rows, pdf, None)
        twelve_slots(rows, pdf)
        for scheme in ("prefix", "fixed"):
            curves_page(rows, pdf, scheme)
        endpoint_page(rows, checks, pdf)
        methods_page(rows, checks, pdf)
    files = [dest, REPORT / "README.txt", REPORT / "paired_outcomes.npz", ROOT / "selected.json",
             ROOT / "all_support_counts.json", *[REPORT / (k + ".csv") for k in tables],
             *sorted(REPORT.glob("0?_*.png"))]
    publish(files, dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--interim", action="store_true")
    args = parser.parse_args()
    if not (ROOT / "first_action_parity.csv").is_file():
        from approach_parity import main as run_parity
        run_parity()
    if args.interim:
        interim()
    else:
        main()


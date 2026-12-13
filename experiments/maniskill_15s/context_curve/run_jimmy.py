"""Train three matched Run B students and finish both three-way evaluations."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
from queue import Empty, Queue
import subprocess
import sys

import numpy as np

import cluster_run as cluster
from approach_data import SPLITS, matched_demos
from fair_design import JIMMY_15S as STATE, RUN_B, SEEDS, all_groups, read_design
from jimmy_15s_teacher import PIN, SHARED_NAME, SHARED_SHA256, freeze, load_frozen, pinned

OTHERS = ("script", "camera")
ARMS = (STATE, *OTHERS)
PANELS = [(source, seed, split) for source in ARMS for seed in SEEDS for split in SPLITS]
HERE = Path(__file__).resolve().parent


def prepare():
    import torch
    from jimmy_15s_teacher import state_actor
    from protocol import JIMMY
    torch.set_num_threads(1)
    if not PIN.exists():
        path = Path(os.environ.get("RUN_B_TEACHER", ".local/teacher-inputs/" + SHARED_NAME))
        if not path.is_file() or path.stat().st_size != 1132536 or hashlib.sha256(path.read_bytes()).hexdigest() != SHARED_SHA256:
            raise ValueError(f"Expected the original {SHARED_NAME} with SHA-256 {SHARED_SHA256}")
        freeze(path)
    actor = load_frozen("cpu")
    old = state_actor(JIMMY.read_bytes(), "cpu")
    goals = [g for g in all_groups() if g.split in SPLITS]
    q = torch.from_numpy(np.concatenate([read_design(g, "q_")["obs"] for g in goals]))
    actions = actor.act(q)
    if actions.shape != (480, 7) or not torch.isfinite(actions).all() or torch.equal(actions, old.act(q)):
        raise ValueError("Unexpected policy outputs at the archived query resets")
    print("Verified Jimmy's original Run B teacher on 480 starts.", pinned()["sha256"])
    print("The previous five-second arm is excluded. Camera and script weights stay frozen.")
    for source in ARMS:
        done = sum(cluster.checkpoint(source, seed).exists() for seed in SEEDS)
        missing = sum(cluster.pending(p) for p in PANELS if p[0] == source)
        print(source, f"{done}/3 students saved, {missing}/300 continuous conditions remaining")
    check_initialization()
    check_continuous(False)


def check_initialization():
    """Catch a changed transformer, seed or dependency before scheduling training."""
    import torch
    from fair_train import make_model, shared_hash
    from model_training import UPDATES, BATCH, QUERIES
    for seed in SEEDS:
        torch.manual_seed(seed)
        digest = shared_hash(make_model(STATE, torch.zeros(28), torch.ones(28)))
        for source in OTHERS:
            config = cluster.checkpoint(source, seed).with_name("config.json")
            prior = json.loads(config.read_text())
            if (prior["shared_initialization_sha256"] != digest or prior["updates"] != UPDATES
                    or prior["prompts_per_update"] != BATCH or prior["query_labels_per_prompt"] != QUERIES):
                raise RuntimeError(f"Transformer initialization or training budget differs from {config}")
    print("All three initializations and training budgets match the two frozen arms.")


def devices(count):
    import torch
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    n = torch.cuda.device_count()
    if visible is None and n > 1:
        raise SystemExit("Set CUDA_VISIBLE_DEVICES to the device IDs assigned to this job.")
    ids = visible.split(",") if visible is not None else ["0"]
    if count > n or len(set(ids[:count])) != count:
        raise SystemExit(f"Need {count} allocated NVIDIA GPU(s), found {n}. Run --prepare-only on a login node.")
    for i in range(count):
        if torch.cuda.get_device_capability(i)[0] < 8:
            raise SystemExit("The comparison uses native BF16. Select Ampere or newer NVIDIA hardware.")
        print("Allocated GPU", ids[i], torch.cuda.get_device_name(i))
    return ids[:count]


def batch(gpus, jobs):
    """One subprocess per allocated GPU, with a barrier between pipeline stages."""
    work = Queue()
    for job in jobs:
        work.put(job)

    def worker(gpu):
        while True:
            try:
                entry, *args = work.get_nowait()
            except Empty:
                return
            cmd = [sys.executable, str(HERE / (entry + ".py")), *map(str, args)]
            print("GPU", gpu, entry, *args, flush=True)
            subprocess.run(cmd, env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu}, check=True)

    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        list(pool.map(worker, gpus))


def check_students():
    import torch
    from fair_train import check_provenance
    from model_training import UPDATES
    for seed in SEEDS:
        if not cluster.checkpoint(STATE, seed).is_file():
            raise RuntimeError(f"Missing Run B seed {seed}. Run bash run_jimmy.sh inside a GPU allocation.")
        ck = torch.load(cluster.checkpoint(STATE, seed), map_location="cpu", weights_only=True)
        check_provenance(ck, STATE, seed)
        if ck["step"] != UPDATES:
            raise ValueError(f"Run B seed {seed} is short of {UPDATES} updates")


def check_nudges():
    from fair_eval import conditions, trial
    for seed in SEEDS:
        model_hash = hashlib.sha256(cluster.checkpoint(STATE, seed).read_bytes()).hexdigest()
        for split in SPLITS:
            for kind, k in conditions():
                path = trial(STATE, seed, split, kind, k)
                with np.load(path) as d:
                    if (str(d["model_sha256"]) != model_hash or str(d["teacher_sha256"]) != SHARED_SHA256
                            or int(d["seed"]) != seed or str(d["source"]) != STATE
                            or str(d["inference_precision"]) != "BF16"):
                        raise ValueError(f"Wrong model or precision in {path}")


def check_continuous(require_complete):
    shared = {}
    for p in PANELS:
        if require_complete and cluster.pending(p):
            raise RuntimeError(f"Missing conditions for {p}. Resume with bash run_jimmy.sh")
        cluster.check_panel(p, shared)


def check_support():
    # Reuse the preselected reset even if the new teacher misses. The final
    # comparison uses the same eligible goals for all three arms.
    for split in SPLITS:
        demos = matched_demos(STATE, split)
        hits = (demos["overlap"][:, :-1] >= .90).any(axis=1)
        for source in OTHERS:
            if not np.array_equal(matched_demos(source, split)["seed"], demos["seed"]):
                raise ValueError(f"Different support starts for {source} in {split}")
        print(split, "eligible approaches", int(hits.sum()), "of", len(hits))
        if not hits.any():
            raise RuntimeError(f"No comparable first-hit approaches in {split}. Inspect the new teacher.")


def run(args):
    prepare()
    if args.prepare_only:
        return
    if args.report_only:
        check_students()
        check_nudges()
        check_support()
        if any(cluster.pending(p) for p in PANELS):
            raise RuntimeError("Missing continuous conditions. Resume with bash run_jimmy.sh")
    else:
        gpus = devices(args.gpus)
        # These all consume the evaluation snapshot's *physical resets*.
        # No labels from the old state teacher enter Run B training.
        batch(gpus, [("fair_data", STATE, mode, i, shards)
                     for mode, shards in (("training", len(gpus)), ("clips", 1), ("test", 1),
                                          ("approach", 1), ("approach_extra", 1))
                     for i in range(shards)])
        check_support()
        batch(gpus, [("fair_train", STATE, seed) for seed in SEEDS
                     if not cluster.checkpoint(STATE, seed).is_file()])
        check_students()
        batch(gpus, [("fair_eval", STATE, seed, 0, 1) for seed in SEEDS])
        check_nudges()

    cluster.run("fair_report", "--run-b")
    print("Standardized comparison complete", RUN_B / "report/maniskill_icl_figures.pdf")
    if not args.report_only:
        batch(gpus, [("approach_eval", *p) for p in PANELS if cluster.pending(p)])
        check_continuous(True)
    cluster.run("approach_state_report", STATE, "--require-matched")
    print("Final three-way comparison", RUN_B / "standardized_and_continuous.zip")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so experiment checks stay active.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", type=int, default=1, choices=(1, 2, 3))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true")
    mode.add_argument("--report-only", action="store_true")
    run(parser.parse_args())

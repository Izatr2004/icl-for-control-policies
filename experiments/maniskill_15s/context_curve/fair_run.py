"""CPU-guarded, resumable DAG for the equal-budget ManiSkill experiment."""
import argparse

from fair_design import JIMMY_15S, OUT, REPLICA, SEEDS, SOURCES
from jimmy_15s_teacher import PIN, REQUEST, incoming, register, waiting
from protocol import write_json
from schedule import main

REPRODUCE_REQUEST = OUT / REPLICA / "request.json"


def plan():
    jobs = []
    def add(key, gpu, deps, *cmd):
        jobs.append((key,gpu,deps,list(map(str,cmd))))
        return key
    design = add("starts",False,[],"fair_design")
    data = {s:[] for s in SOURCES}
    for shard in range(4):
        data["camera"].append(add(f"collect-camera-queries-{shard}",True,[],"fair_data","camera","training",shard,4))
    data["script"].append(add("collect-script-validation",True,[],"fair_data","script","training",0,1))
    for shard in range(3):
        for src in SOURCES:
            data[src].append(add(f"collect-{src}-clips-{shard}",True,[design],"fair_data",src,"clips",shard,3))
    # Main training can start while the independent teacher reference evaluations run.
    reports = []
    for seed in SEEDS:
        for src in SOURCES:
            fit = add(f"train-{src}-{seed}",True,data[src],"fair_train",src,seed)
            for shard in range(3):
                reports.append(add(f"eval-{src}-{seed}-{shard}",True,[fit],"fair_eval",src,seed,shard,3))
    for src in SOURCES:
        reports.append(add(f"teacher-{src}",True,[design],"fair_data",src,"test",0,1))
    add("report",False,reports,"fair_report")

    def add_track(src, freeze):
        report_arg = "--run-b" if src == JIMMY_15S else "--reproduction"
        ready = []
        for mode in ("training", "clips"):
            for shard in range(3):
                ready.append(add(f"collect-{src}-{mode}-{shard}", True, [design, freeze],
                                 "fair_data", src, mode, shard, 3))
        complete, interim, fits = [], [], {}
        for idx, seed in enumerate(SEEDS):
            fits[seed] = add(f"train-{src}-{seed}", True, ready, "fair_train", src, seed)
            for shard in range(3):
                complete.append(add(f"eval-{src}-{seed}-{shard}", True, [fits[seed]],
                                    "fair_eval", src, seed, shard, 3))
                complete.extend(f"eval-{arm}-{seed}-{shard}" for arm in ("camera", "script"))
            if idx < 2:
                stage = ("first-seed", "two-seeds")[idx]
                interim.append(add(f"report-{src}-{stage}", False, complete + interim,
                                   "fair_report", report_arg, stage))
        reference = add(f"teacher-{src}", True, [design, freeze], "fair_data", src, "test", 0, 1)
        report = add(f"report-{src}", False, complete + interim + [reference, "teacher-camera", "teacher-script"],
                     "fair_report", report_arg)
        # Use the same physical demo resets as the continuous single-demo study.
        from approach_data import ROOT as APPROACH
        if (APPROACH / "selected.json").is_file():
            banks = [add(f"continuous-{src}-{mode}", True, [freeze], "fair_data", src, mode, 0, 1)
                     for mode in ("approach", "approach_extra")]
            tested = [add(f"continuous-{src}-{seed}-{split}", True, [fits[seed], *banks],
                          "approach_eval", src, seed, split) for seed in SEEDS for split in ("id","q4")]
            add(f"continuous-{src}-report", False, [report, *tested], "approach_state_report", src)

    if REQUEST.is_file() and (PIN.is_file() or incoming() is not None):
        freeze = add(f"pin-{JIMMY_15S}", False, [], "jimmy_15s_teacher", "freeze")
        add_track(JIMMY_15S, freeze)
    # Yield only once the supplied policy has actually passed validation.
    if REPRODUCE_REQUEST.is_file() and not PIN.is_file():
        previous = []
        for phase in ("prepare","preflight","train","select"):
            label = add(f"reproduce-{phase}", phase != "prepare", previous, "reproduce_jimmy", phase)
            previous = [label]
        add_track(REPLICA, label)
    return jobs


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--with-jimmy-15s", action="store_true")
    parser.add_argument("--reproduce", action="store_true")
    args = parser.parse_args()
    if args.with_jimmy_15s or args.reproduce:
        register()
    if args.reproduce:
        write_json(REPRODUCE_REQUEST, dict(source=REPLICA, prefer_original=True, seeds=SEEDS,
                   query_steps=300, evaluation="standard 0-20 and continuous first-alignment prefixes"))
    main(run_root=OUT,plan=plan,wait_for_neil=False,max_devices=5,adapt_to_occupied_devices=True,
         pending_inputs=waiting,preempt_removed_jobs=True)

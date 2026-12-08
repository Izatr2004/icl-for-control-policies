"""Run the direct-script repair with the existing Clifford admission and pressure checks."""
import argparse
import json
import time
from protocol import ROOT
from schedule import main

REPAIR = ROOT / "direct-script-repair"

def completed(directory, conditions):
    return all((directory/f"{c}-{k:02d}.{ext}").is_file()
               for k,c in conditions for ext in ("json","npz"))


def recent_guard_mode():
    modes=[]
    for path in (REPAIR/"jobs").glob("*/*/status.json"):
        state=json.loads(path.read_text())
        if time.time()-state["time"] < 120:
            modes.append(state["mode"])
    return "hold" if "hold" in modes else ("throttle" if "throttle" in modes else "normal")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("diagnose", "feedback", "collect", "train", "test", "fresh-collect", "fresh-test", "finish"))
    parser.add_argument("--variant", default="chunk")
    args = parser.parse_args()
    if args.stage == "finish":
        # One queue covers all final rollouts so the pressure guard sees their total.
        plan=[("fresh-selection",False,[],["repair_confirmation","select"])]
        curve=[(0,"none")]+[(k,c) for k in range(1,21) for c in ("correct","wrong")]
        fresh=[(k,c) for k,c in curve if k in (0,1,20)]
        for s in (11,29,47):
            prefix=REPAIR/"confirmation"/"test"/f"seed-{s}"
            if not all(completed(prefix/split,fresh) for split in ("fresh-id","fresh-q4")):
                plan.append((f"eval-fresh-{s}",True,["fresh-selection"],["repair_confirmation","test",str(s)]))
        for variant in ("chunk","native"):
            for split in ("q4","id"):
                for s in (11,29,47):
                    prefix=REPAIR/variant/f"seed-{s}"/"test"/split
                    if not completed(prefix,curve):
                        plan.append((f"test-{variant}-{split}-{s}",True,[],
                                     ["repair_eval","test",variant,str(s),"--split",split]))
        stages=[job[0] for job in plan]
        plan.append(("report",False,stages,["repair_report"]))
        main(REPAIR/"jobs"/"finish",lambda:plan,wait_for_neil=False,max_devices=4,initial_mode=recent_guard_mode())
        raise SystemExit(0)
    if args.stage == "diagnose":
        plan = [("replay", True, [], ["repair_eval", "diagnose"])]
    elif args.stage == "feedback":
        plan = [("closed-loop-script", True, [], ["repair_feedback"])]
    elif args.stage == "fresh-collect":
        plan = [(f"collect-fresh-{i}", True, [], ["repair_confirmation","collect",str(i)]) for i in range(2)]
    elif args.stage == "fresh-test":
        plan = [("select", False, [], ["repair_confirmation","select"])]
        plan += [(f"eval-fresh-{s}", True, ["select"], ["repair_confirmation","test",str(s)]) for s in (11,29,47)]
    elif args.stage == "collect":
        plan = [(f"collect-native-{shard}", True, [], ["repair_feedback", "--shard", str(shard)]) for shard in range(3)]
    else:
        plan = [(f"{args.stage}-{seed}", True, [], [
            "repair_train" if args.stage == "train" else "repair_eval",
            args.stage, args.variant, str(seed)]) for seed in (11, 29, 47)]
    main(REPAIR / "jobs" / args.variant / args.stage, lambda: plan, wait_for_neil=False)

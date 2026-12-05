"""Register and apply the development-only handoff for direct PPO credit assignment."""
import argparse
import json

from benchmark import write
from train_direct_state import ORIGINAL, digest


FULL = ORIGINAL.parent / "ppo-state-full-sustained"
RULE = ("At either 192k or 384k, switch once if the natural full-state development policy has no reaches or "
        "finish, its mean peak is <= 0.15, and it lacks positive mean net improvement in both goal distance "
        "and yaw (joint requirement >2 mm and >1 degree).")
REGISTERED = dict(rule=RULE, checks=[192000,384000], development_per_quadrant=3,
                  test_opened_for_selection=False, observe="per-seed actual initial/final T position and yaw",
                  scores="1-min(distance_m/.30,2); 1-absolute_wrapped_yaw_error/pi",
                  directional_reward="0.2 approach + 0.35 pose progress + 0.025 baseline-subtracted occupancy. "
                  "After first physical contact add 6 and 4 times the signed translation and yaw score gains, "
                  "and 8 and 6 times their once-only new personal best gains. Existing true success and "
                  "deadline bonuses stay active. No contact-choice model or motor-action label.")


def run(step):
    plan = FULL / "directional-plan.json"
    if plan.is_file():
        if json.loads(plan.read_text()) != REGISTERED:
            raise ValueError("Prospective rule changed")
    else:
        write(plan, REGISTERED)
    if step is None:
        return
    results = json.loads((FULL/f"development-{step}.json").read_text())
    report = json.loads((FULL/f"candidate-{step}-behavior.json").read_text())
    if len(report["rows"]) != 12 or [r["seed"] for r in report["rows"]] != [r["seed"] for r in results["rows"]]:
        raise ValueError("Mismatched development start")
    means = report["means"]
    improving_both = means["distance_reduction_m"]>.002 and means["angle_reduction_deg"]>1.
    switch = results["reached"]==0 and results["finished"]==0 and results["mean_peak"]<=.15 and not improving_both
    row = dict(step=step, rule=RULE, switch=switch, checkpoint_sha256=digest(FULL/f"candidate-{step}.zip"),
               reached=results["reached"],finished=results["finished"],mean_peak=results["mean_peak"],
               mean_distance_reduction_m=means["distance_reduction_m"],
               mean_angle_reduction_deg=means["angle_reduction_deg"],qualification_opened=False)
    write(FULL/f"decision-{step}.json",row)
    print("switch" if switch else "continue")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step",type=int,nargs="?",choices=(192000,384000))
    run(parser.parse_args().step)

"""Prospectively gate the pixel-feature ablation and serialize both arms on one worker."""
import hashlib
import json
import sys
from pathlib import Path


BASE = Path("runs/mujoco-pusht/direct15")
ORIGINAL = BASE / "ppo-camera-reward"
SPATIAL = BASE / "ppo-camera-pixel-moments"
TRIGGER = 38_400
PLAN = dict(
    parent_step=TRIGGER, parent="ppo-camera-reward", qualification="seal the shared 40 starts until one 9/12 nominee",
    common="same initialized parent policy and Adam state, 300-step PPO, full natural training resets, same scalar reward",
    new_input="11 visible red silhouette statistics in the image frame, zero-residual projection; same raw RGB, proprio and goal",
    excludes="no pose labels, camera calibration, expert actions, simulation state, planner, waypoint or runtime teacher",
    trigger="parent at 38,400: zero development finishes and mean peak overlap <0.35, and independent on-policy 9600-CNN+robot/goal linear centroid probe error >3 pixels",
    allocation="alternate bounded turns by training step in the existing direct camera slot; original retains weights and budget",
    candidates="next original absolute development milestones after 38,400",
    nominate="first branch reaching the existing 9/12 development criterion, then one fixed 40-start score; all other trajectories stay development only",
)


def read(path):
    return json.loads(path.read_text())


def put(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2)+"\n")
    tmp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stage():
    plan=SPATIAL/"plan.json"
    if not plan.exists():
        put(plan,PLAN)
    elif read(plan)!=PLAN:
        raise ValueError("The registered comparison has changed")
    for arm, path in (("original",ORIGINAL),("spatial",SPATIAL)):
        if (path/"test-complete.json").exists():
            return "done"
        if (path/"selection.json").exists():
            return arm
    decision=SPATIAL/"decision.json"
    dev=ORIGINAL/f"dev-{TRIGGER}.json"
    probe=ORIGINAL/"perception-probe-on-policy.json"
    if not decision.exists() and (ORIGINAL/f"dev-{TRIGGER}-complete.json").exists() and probe.exists():
        score, diag = read(dev),read(probe)
        ck=ORIGINAL/f"step-{TRIGGER:09d}.zip"
        sha=digest(ck)
        if score["checkpoint_sha256"]!=sha or score["episodes"]!=12:
            raise ValueError("Incomplete or mismatched parent development check")
        if (diag["source"] != "on-policy" or diag["counts"]["train_episodes"] != 48
                or diag["counts"]["test_episodes"] != 16
                or diag["policy_sha256"]["trained_9600"] != digest(ORIGINAL/"step-000009600.zip")):
            raise ValueError("The feature probe must come from the registered policy and episode split")
        px=diag["metrics"]["trained_9600_image_goal_proprio"]["mean_error_px"]
        take=score["finished"]==0 and score["mean_peak"]<.35 and px>3.
        put(decision,dict(activated=take,parent=str(ck),sha256=sha,development_sha256=digest(dev),
                          probe_sha256=digest(probe),mean_probe_error_px=px,dev_finished=score["finished"],
                          dev_mean_peak=score["mean_peak"],holdout_opened=False))
    done=(ORIGINAL/"budget-complete.json").exists()
    if not decision.exists() or not read(decision)["activated"]:
        return "done" if done else "original"
    spatial_done=(SPATIAL/"budget-complete.json").exists()
    if done or spatial_done:
        return "done" if done and spatial_done else ("spatial" if done else "original")
    orig_steps=read(ORIGINAL/"progress.json")["steps"]
    new_steps=read(SPATIAL/"progress.json")["steps"] if (SPATIAL/"progress.json").exists() else TRIGGER
    return "spatial" if new_steps<=orig_steps else "original"


if __name__=="__main__":
    if len(sys.argv)!=1:
        raise SystemExit("This scheduling helper accepts no arguments")
    print(stage())

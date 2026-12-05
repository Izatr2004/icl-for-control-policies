"""Pair true direct-action script trajectories with their overhead training images."""
import argparse
import fcntl
import os
import time

import mujoco
import numpy as np

from delta_control import DeltaXY
from script_demos import ROOT, replay, store

CAMERA_DATA = ROOT / "demos-rgb-direct-bc"


def successful(split, per_quadrant):
    """Selection follows ascending seed within each quadrant, independently of finish margin."""
    selected = []
    for quadrant in range(1, 5):
        group = []
        for path in sorted((ROOT / "demos" / split).glob(f"q{quadrant}-*.npz")):
            with np.load(path) as demo:
                if bool(demo["finished"]):
                    group.append(path)
            if len(group) == per_quadrant:
                break
        selected.append(group)
    return selected


def training_images(sim):
    sim.model.vis.quality.offsamples = 0

    def flags(scene):
        scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0

    sim.camera = lambda: sim.render(camera="overhead", scene_option=sim._camera_option, scene_callback=flags)


def render(train, validation, block):
    from camera_collect import assert_hidden_target
    from render_turn import camera_turn
    ordered = []
    complete = True
    for split, limit in (("train", train), ("validation", validation)):
        groups = successful(split, limit)
        complete &= all(len(g) == limit for g in groups)
        for quadrant, paths in enumerate(groups):
            for rank, source in enumerate(paths):
                target = CAMERA_DATA / split / source.name
                if not target.exists():
                    ordered.append((rank, split, quadrant, source, target))
    if not ordered:
        if complete:
            (CAMERA_DATA / f"complete-{train}-{validation}").touch()
        return
    from bc_scene_trace import approved, from_trace, scene_path, source_signature
    can_use_trace = approved(os.environ["ICL_BC_RENDERER"])
    signature = source_signature() if can_use_trace else None
    env = DeltaXY()
    try:
        training_images(env.unwrapped)
        assert_hidden_target(env)
        started=time.monotonic()
        made=0
        # Finish the earliest ready examples first when the backend passed its
        # byte-identical native-image audit, then fall back to direct replay.
        order = sorted(ordered, key=lambda item: (can_use_trace and not scene_path(item[3]).exists(), *item[:3]))
        for _, split, _, source, target in order:
            target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists():
                continue
            # A slow queue for a shared software renderer must never reserve a
            # demonstration ID that an available hardware renderer could finish.
            with camera_turn(), target.with_suffix(".lock").open("a") as claim:
                try:
                    fcntl.flock(claim,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if target.exists():
                    continue
                arrays = from_trace(env, source, signature) if can_use_trace else None
                if arrays is None:
                    arrays = replay(env, source)
                    arrays["rgb_replay_method"] = "checked direct motor-action replay"
                arrays["renderer"] = os.environ["ICL_BC_RENDERER"]
                arrays["profile"] = "96x96 original overhead training RGB, shadows/reflections/MSAA disabled"
                store(target, arrays)
                print("paired recorded physical state, commands and RGB", split, source.name, flush=True)
                made+=1
                if made>=block or time.monotonic()-started >= 30:
                    break
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--block", type=int, default=4)
    p.add_argument("--train", type=int, default=256)
    p.add_argument("--validation", type=int, default=4)
    args = p.parse_args()
    if min(args.block, args.train, args.validation) < 1:
        p.error("group sizes and block must be positive")
    render(args.train, args.validation, args.block)

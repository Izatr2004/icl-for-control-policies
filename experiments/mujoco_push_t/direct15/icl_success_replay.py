"""Verify and render the first successful held-out episode of a one-action neural student."""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path

from camera_runtime import use_collector_runtime
use_collector_runtime()
import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from benchmark import write
from camera_collect import render_capacity
from data import save_group,student_state
from delta_control import DeltaXY
from direct15.icl_chunk_policy import Actor,HORIZON,SUPPORT
from direct15.icl_chunk_train import load
from direct15.icl_confirmation import OUT as FRESH
from direct15.icl_motor_refit import OUT as MOTOR


@contextmanager
def replay_render_turn():
    if os.getenv("LIBGL_ALWAYS_SOFTWARE")=="1":
        # A one-off clip can queue for the project's primary slot while periodic collectors poll it.
        with Path("/tmp/icl-mujoco-primary-render.lock").open("a") as handle:
            fcntl.flock(handle,fcntl.LOCK_EX)
            yield
    else:
        with render_capacity():yield


@torch.inference_mode()
def main(variant,split):
    folder=FRESH if variant=="primary" else MOTOR/"confirmation"
    report=json.loads((folder/f"{split}.json").read_text())
    correct=[r for r in report["rows"] if r["condition"]=="correct" and r["finished"]]
    if not correct:raise ValueError(f"No correct-prompt finishes for {variant} on {split}")
    win=min(correct,key=lambda r:r["seed"])
    selection=report["selection"]
    weights=Path(selection["path"])
    if hashlib.sha256(weights.read_bytes()).hexdigest()!=selection["sha256"]:
        raise ValueError("The selected model changed")
    q=int(win["quadrant"])
    with np.load(FRESH/split/f"q{q}-{win['index']:03d}.npz") as d:
        goal=d["goal_xy"]
        actor=Actor(load(weights),d["state"][:2,SUPPORT],d["action"][:2,SUPPORT],commit=1)
        if win["seed"]!=int(d["query_seed"]):raise ValueError("Unexpected query reset")
    env=DeltaXY("state","full");sim=env.unwrapped;sim.quadrants=(q,)
    states=[];actions=[];overlaps=[]
    physics=hashlib.sha256()
    name=folder/f"successful-{split.removeprefix('fresh-')}"
    partial=name.with_suffix(".partial.mp4")
    try:
        env.reset(seed=win["seed"],options={"goal_xy":goal})
        for tick in range(HORIZON):
            state=student_state(sim);action=actor(state)
            _,_,term,trunc,info=env.step(action)
            if bool(term or trunc)!=(tick==HORIZON-1):raise ValueError("Unexpected horizon")
            states.append(state);actions.append(action.copy());overlaps.append(float(info["overlap"]))
            physics.update(sim.data.qpos.tobytes());physics.update(sim.data.qvel.tobytes())
        if not info["success"] or overlaps[-1]!=win["final"]:raise ValueError("The closed-loop success did not reproduce")
        save_group(name.with_suffix(".npz"),state=np.stack(states),action=np.stack(actions),overlap=overlaps,
                   query_seed=win["seed"],goal_xy=goal,checkpoint_sha256=selection["sha256"])
        with replay_render_turn():
            env.reset(seed=win["seed"],options={"goal_xy":goal})
            side=384
            sim.model.vis.global_.offwidth=max(side,sim.model.vis.global_.offwidth)
            sim.model.vis.global_.offheight=max(side,sim.model.vis.global_.offheight)
            option=mujoco.MjvOption()
            option.geomgroup[3]=1
            repeated=hashlib.sha256()
            writer=imageio_ffmpeg.write_frames(str(partial),(side,side+32),fps=10,codec="libx264",quality=8,
                output_params=["-threads","1","-movflags","+faststart"])
            writer.send(None)
            try:
                with mujoco.Renderer(sim.model,height=side,width=side) as renderer:
                    font=ImageFont.truetype("DejaVuSans.ttf",16)
                    for tick,action in enumerate(actions):
                        if not np.array_equal(student_state(sim),states[tick]):raise ValueError("The replay state diverged")
                        _,_,_,_,info=env.step(action)
                        if float(info["overlap"])!=overlaps[tick]:raise ValueError("The replay overlap diverged")
                        repeated.update(sim.data.qpos.tobytes());repeated.update(sim.data.qvel.tobytes())
                        renderer.update_scene(sim.data,camera="overhead",scene_option=option)
                        frame=Image.new("RGB",(side,side+32),(24,27,30))
                        frame.paste(Image.fromarray(renderer.render()),(0,0))
                        label=f"Q{q}   {(tick+1)/10:4.1f} / 15 s       Overlap  {100*overlaps[tick]:4.1f}%"
                        ImageDraw.Draw(frame).text((12,side+5),label,font=font,fill=(244,245,245))
                        writer.send(np.asarray(frame).tobytes())
            finally:writer.close()
        if repeated.digest()!=physics.digest():raise ValueError("The physics replay diverged")
        frames,seconds=imageio_ffmpeg.count_frames_and_secs(str(partial))
        if frames!=150 or abs(seconds-15.)>.11:raise ValueError("Incorrect video timing")
        partial.replace(name.with_suffix(".mp4"))
        write(name.with_suffix(".json"),dict(seed=win["seed"],selection=selection,split=split,frames=frames,seconds=seconds,
            total_correct_prompt_finishes=len(correct),cohort_size=report["summary"]["correct"]["episodes"],
            initial_position_error_cm=win["initial_position_error_cm"],final_overlap=overlaps[-1],
            physics_sha256=physics.hexdigest(),render="Post-hoc replay of the 150 recorded commands, with the scoring target visible to the viewer."))
        print(name.with_suffix(".mp4"),frames,seconds,overlaps[-1],flush=True)
    finally:env.close()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant",choices=("primary","refit"),default="refit")
    parser.add_argument("--split",choices=("fresh-in","fresh-q4"),default="fresh-q4")
    args=parser.parse_args()
    torch.set_num_threads(1)
    main(args.variant,args.split)

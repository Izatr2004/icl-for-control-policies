"""Verify the two BC modalities received the same selected episodes and original issued commands."""
import argparse
from collections import Counter
import hashlib

import numpy as np

from bc_data import CAMERA_DATA,successful
from benchmark import write
from script_demos import ROOT


def audit(n):
    rows=[];methods=Counter();renderers=Counter();combined=hashlib.sha256()
    for group in successful("train",n):
        if len(group)!=n:raise ValueError("Training cohort is incomplete")
        for source in group:
            rgb=CAMERA_DATA/"train"/source.name
            with np.load(source) as state,np.load(rgb) as visual:
                for field in ("seed","quadrant","finished","reached","obs_goal","obs_proprio",
                              "obs_state","action","overlap"):
                    if not np.array_equal(state[field],visual[field]):
                        raise ValueError(f"{source.name}: different recorded {field}")
                a=state["action"];g=state["obs_goal"]
                if a.shape!=(150,3) or g.shape!=(150,2) or not bool(state["finished"]):
                    raise ValueError("Unexpected direct-action demonstration shape or outcome")
                # Parse the NumPy header in the zip member without decompressing
                # the entire dataset solely for a shape check.
                fp=visual.zip.open("obs_rgb.npy")
                with fp:
                    version=np.lib.format.read_magic(fp)
                    shape,_,dtype=np.lib.format.read_array_header_1_0(fp) if version==(1,0) else np.lib.format.read_array_header_2_0(fp)
                if shape!=(150,96,96,3) or dtype!=np.uint8:
                    raise ValueError("Wrong RGB dimensionality or dtype")
                seed=int(state["seed"]);label=hashlib.sha256(a.tobytes()).hexdigest()
                combined.update(np.int64(seed).tobytes());combined.update(a.tobytes())
                methods[str(visual["rgb_replay_method"]) if "rgb_replay_method" in visual else "checked direct motor-action replay"]+=1
                renderers[str(visual["renderer"])]+=1
            rows.append(dict(episode=source.name,seed=seed,motor_sha256=label))
    report=dict(episode_count=len(rows),per_quadrant=n,decisions=len(rows)*150,
                seeded_motor_sha256=combined.hexdigest(),replay_methods=dict(methods),renderers=dict(renderers),
                fields_identical=["seed","quadrant","finished","reached","observed teacher goal","robot proprio","physical state","motor commands","overlap"],
                original_camera_shape=[150,96,96,3],selected=rows)
    write(ROOT/f"paired-clean-{4*n}-audit.json",report)
    return {k:v for k,v in report.items() if k!="selected"}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("per_q",type=int);a=p.parse_args()
    print(audit(a.per_q),flush=True)

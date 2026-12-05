"""Evaluate a direct camera actor from its three observable inputs on a fixed real physics seed list."""
import json
import os

from benchmark import write
from camera_collect import assert_hidden_target
from delta_control import DeltaXY
from render_turn import camera_turn


def score_actor(actor,out,stamp,base,count,block):
    result=json.loads(out.read_text()) if out.exists() else dict(manifest_sha256=stamp,rows=[])
    if result["manifest_sha256"]!=stamp:
        raise ValueError("Another policy produced the previous closed-loop rollouts")
    done={r["seed"] for r in result["rows"]}
    env=DeltaXY("camera","full")
    try:
        for i in range(count):
            for q in range(1,5):
                seed=base+10000*q+i
                if seed in done:
                    continue
                env.unwrapped.quadrants=(q,);actor.reset()
                peak=displacement=0.;contact=False
                with camera_turn():
                    obs,_=env.reset(seed=seed);assert_hidden_target(env)
                    for t in range(150):
                        if set(obs)!={"rgb","proprio","goal"}:
                            raise ValueError("Unexpected camera actor inputs")
                        obs,_,term,trunc,info=env.step(actor.act(obs))
                        if (term or trunc)!=(t==149):
                            raise ValueError("Unexpected episode horizon")
                        peak=max(peak,float(info["peak"]));displacement=max(displacement,float(info["displacement"]))
                        contact|=bool(info["contact"])
                result["rows"].append(dict(seed=seed,quadrant=q,renderer=os.environ["ICL_BC_RENDERER"],
                   peak=peak,final=float(info["overlap"]),finished=bool(info["success"]),reached=peak>=.9,
                   touched=contact,moved=displacement>.02))
                result.update(n=len(result["rows"]),**{k:sum(r[k] for r in result["rows"])
                              for k in ("finished","reached","touched","moved")})
                write(out,result);print(out,seed,result["rows"][-1],flush=True)
                block-=1
                if not block:return
    finally:env.close()

"""Build a portable set of exact matched support trajectories and saved results."""
from pathlib import Path
import io
import json
import sys
import zipfile
import numpy as np
from continuous_weights import ARMS, DATA, EVAL, HISTORY, OUT, SEEDS, sha

EXP=Path("experiments/maniskill_15s")
LIB=EXP/"context_curve"
NB=EXP/"notebook"
sys.path.insert(0,str(LIB.resolve()))
sys.path.insert(0,str(Path(".local/vargoal/state_rl").resolve()))

def archive_historical(z,meta):
    """Preserve the original student's 24 targets and 8 starts per region separately."""
    from fair_design import fingerprint
    prior=HISTORY/"matched-context-0-8"
    cfg=json.loads((prior/"protocol.json").read_text())
    for seed in SEEDS:
        pt=HISTORY/"models/jimmy"/f"seed-{seed}"/"best.pt"
        key=f"historical-{seed}"
        meta["model_sha256"][key]=sha(pt)
        assert sha(pt)==cfg["weights"]["jimmy"][str(seed)]["sha256"]
    for split in ("id","q4"):
        for seed in SEEDS:
            trial=prior/"rollouts/matched/jimmy"/f"seed-{seed}"/split/"correct-01.npz"
            z.write(trial)
            with np.load(trial,allow_pickle=False) as ref:
                if seed==SEEDS[0]:
                    order=ref["support_episode_order"][:,0].reshape(24,8)
                    xy=ref["goal_xy"]
                    q=ref["query_seed"]
                assert np.array_equal(order.ravel(),ref["support_episode_order"][:,0])
                assert np.array_equal(xy,ref["goal_xy"]) and np.array_equal(q,ref["query_seed"])
                assert str(ref["sha256"])==meta["model_sha256"][f"historical-{seed}"]
        blocks=[]
        demos=[]
        for g,idx in enumerate(order):
            name=f"new-{split}/g{g:03d}.npz"
            with np.load(HISTORY/"direct-script-refit/starts"/name,allow_pickle=False) as data:
                blocks.append({k:data[k][20:28] for k in data.files})
            with np.load(prior/"jimmy-demonstrations"/name,allow_pickle=False) as bank:
                assert np.array_equal(bank["seed"][20:28],q[g*8:(g+1)*8])
                demos.append({k:bank[k][idx] for k in ("obs","action","overlap","seed")})
        rows={k:np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
        support={k:np.concatenate([b[k] for b in demos]) for k in demos[0]}
        assert np.allclose(support["obs"][:,0,21:23],xy,atol=2e-5)
        buf=io.BytesIO()
        np.savez(buf,**support,**{"reset_"+k:v for k,v in rows.items()},query_seed=q,goal_xy=xy)
        z.writestr(f"support/historical-{split}.npz",buf.getvalue())
        for seed in SEEDS:
            for p in sorted((EVAL/"evaluation/historical"/f"seed-{seed}"/split).glob("*.npz")):
                with np.load(p,allow_pickle=False) as t:
                    assert str(t["query_state_sha256"])==fingerprint(rows)
                    assert str(t["model_sha256"])==meta["model_sha256"][f"historical-{seed}"]
                    assert np.array_equal(t["query_seed"],q) and np.array_equal(t["support_seed"],support["seed"])
                z.write(p)
                meta["clifford_trials"][str(p)]=sha(p)


def controls():
    from approach_data import matched_demos, test_groups
    from fair_design import fingerprint, read_design
    from protocol import TIMES
    OUT.mkdir(exist_ok=True, parents=True)
    output=OUT/"three-student-inputs.zip"
    meta=dict(clifford_trials={}, model_sha256={}, number_of_queries=240, frames_per_query=300,
              control_hz=20, sources=ARMS, seeds=SEEDS, recorded_precision="BF16")
    with zipfile.ZipFile(output.with_suffix(".tmp"),"w",compression=zipfile.ZIP_DEFLATED,compresslevel=2) as z:
        archive_historical(z,meta)
        z.write(EVAL/"selected.json")
        for g in test_groups():
            z.write(DATA/"design"/(g.key+".npz"))
        for source in ARMS:
            for seed in SEEDS:
                d=DATA/"models"/source/f"seed-{seed}"
                z.write(d/"config.json")
                meta["model_sha256"][source+"-"+str(seed)]=sha(d/"final.pt")
            for split in ("id","q4"):
                demos=matched_demos(source,split)
                assert np.all(demos["overlap"].max(1)>=.9)
                buf=io.BytesIO()
                np.savez(buf, **demos)
                z.writestr(f"support/{source}-{split}.npz",buf.getvalue())
                groups=[g for g in test_groups() if g.split==split]
                blocks=[read_design(g,"q_") for g in groups]
                digest=fingerprint({k:np.concatenate([b[k] for b in blocks]) for k in blocks[0]})
                for seed in SEEDS:
                    rel=Path("evaluation")/source/f"seed-{seed}"/split
                    z.write(DATA/rel/"matched-00.npz")
                    for p in sorted((EVAL/rel).glob("*.npz")):
                        with np.load(p, allow_pickle=False) as r:
                            assert str(r["model_sha256"])==meta["model_sha256"][source+"-"+str(seed)]
                            assert str(r["query_state_sha256"])==digest
                            assert np.array_equal(r["support_seed"], np.repeat(demos["seed"],20))
                            assert r["finished"].shape==(240,)
                        z.write(p)
                        meta["clifford_trials"][str(p)]=sha(p)
    output.with_suffix(".tmp").replace(output)
    print("Inputs",output.stat().st_size,"bytes",len(meta["clifford_trials"]),"archived conditions",flush=True)
    (OUT/"three-student-manifest.json").write_text(json.dumps(meta,indent=2))
    
if __name__=="__main__":
    controls()

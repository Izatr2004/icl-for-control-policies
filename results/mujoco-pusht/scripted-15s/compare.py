"""Compare the frozen feedback controller at equal deadlines on saved, paired starts."""
import json
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parent
previous = root.parent / "stroke-feedback"
rows = []
for batch in ("test", "replication"):
    new_dir = root / batch
    old_dir = previous / (batch + "-feedback")
    run = json.loads((new_dir / "manifest.json").read_text())
    old = json.loads((old_dir / "manifest.json").read_text())
    assert run["controller"] == old["controller"] == "feedback"
    assert run["horizon_steps"] == 750 and run["control_timestep_seconds"] == .02
    assert len(run["episodes"]) == len(old["episodes"]) == 100
    for q in range(1, 5):
        new_q = [r for r in run["episodes"] if r["quadrant"] == q]
        old_q = [r for r in old["episodes"] if r["quadrant"] == q]
        assert len(new_q) == len(old_q) == 25
        for i, (new, ref) in enumerate(zip(new_q, old_q)):
            assert new["seed"] == ref["seed"] and new["goal_xy"] == ref["goal_xy"]
            name = f"q{q}-{i:05}.npz"
            with np.load(new_dir / name) as d, np.load(old_dir / name) as orig:
                for key in ("state", "proprio", "action", "overlap"):
                    assert len(d[key]) == new["steps"] == 750
                    np.testing.assert_array_equal(d[key][:250], orig[key])
                overlap = d["overlap"]
                assert bool(d["success_end"]) == bool(overlap[-1] >= .9) == new["success_end"]
                assert bool(d["success_once"]) == bool(overlap.max() >= .9) == new["success_once"]
                rows.append(dict(seed=new["seed"], quadrant=q, reached_5=bool(overlap[:250].max()>=.9),
                                 finished_5=bool(overlap[249]>=.9), reached_15=new["success_once"],
                                 finished_15=new["success_end"]))
assert len({r["seed"] for r in rows}) == 200
def summarize(group):
    return {"episodes": len(group), **{key: sum(r[key] for r in group)
            for key in ("reached_5","finished_5","reached_15","finished_15")}}
result = {"control_hz":50,"steps":750,"threshold":.9,"matched_prefix_steps":250,
          "overall":summarize(rows),"quadrants":{q:summarize([r for r in rows if r["quadrant"]==q]) for q in range(1,5)},
          "new_finishes":sum(r["finished_15"] and not r["finished_5"] for r in rows),
          "lost_finishes":sum(r["finished_5"] and not r["finished_15"] for r in rows)}
(root / "comparison.json").write_text(json.dumps(result,indent=2)+"\n")
print(result)

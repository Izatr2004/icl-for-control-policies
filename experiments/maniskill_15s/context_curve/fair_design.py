"""Shared physical test design for three source-specific, goal-blind students."""
import hashlib
from pathlib import Path

import numpy as np

from protocol import Group, groups, group_file, write_json, write_npz


OUT = Path("runs/maniskill-fair-curve20")
SOURCES = ("jimmy", "camera", "script")
JIMMY_15S = "jimmy-15s-b"
REPLICA = "jimmy-15s-b-reproduction"
STATE_15S = (JIMMY_15S, REPLICA)
RUN_B = OUT / JIMMY_15S
SEEDS = (11, 29, 47)
WAYPOINTS = 20
TICKS = 20
N_QUERY = 20
CLIP_TIMES = np.rint(np.linspace(0, TICKS - 1, 12)).astype(int)
CAMERA_CHECKPOINT = Path("runs/maniskill-neil-camera-repair/action-diagnostic/fifteen-cycle-13-scale-0.25.pt")


def all_groups():
    from pusht_vargoal import AXIS_GAP, GOAL_HALF, QUAD_ORIGIN, _QUAD_SIGNS
    result = [g for g in groups() if g.split in ("train", "val")]
    for split_id, split in enumerate(("id", "q4")):
        rng = np.random.default_rng(903501 + split_id)
        for i in range(12):
            quadrant = i % 3 + 1 if split == "id" else 4
            xy = np.array(QUAD_ORIGIN) + np.array(_QUAD_SIGNS[quadrant]) * rng.uniform(AXIS_GAP, GOAL_HALF)
            result.append(Group(split, i, quadrant, tuple(xy.tolist()), 54000000 + 100000*split_id + i*100))
    return result


def curves(g):
    return 2 if g.split == "train" else 1


def data_file(kind, source, g):
    return OUT / kind / source / (g.key + ".npz")


def designs(g):
    return OUT / "design" / (g.key + ".npz")


def queries(source, g):
    if g.split in ("train", "val"):
        if source == "jimmy":
            return group_file("jimmy", g)
        if source == "script" and g.split == "train":
            from repair_feedback import bank_path
            return bank_path(g)
    return data_file("query", source, g)


def sample_curve(target, rng):
    from pusht_vargoal import TEE_BOX
    low, high = np.asarray(TEE_BOX).T
    u = np.linspace(0, 1, 1025)[:, None]
    for _ in range(10000):
        angle = rng.uniform(-np.pi, np.pi)
        unit = np.array([np.cos(angle), np.sin(angle)])
        dist = rng.uniform(.245, .29)
        first = target + dist * unit
        bend = rng.choice([-1, 1]) * rng.uniform(.13, .34) * dist
        control = (first + target)/2 + bend * np.array([-unit[1], unit[0]])
        dense = (1-u)**2 * first + 2*u*(1-u)*control + u**2 * target
        if np.any(dense < low) or np.any(dense > high):
            continue
        length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(dense, axis=0), axis=1))]
        arcs = (np.arange(WAYPOINTS)+.5)*length[-1]/WAYPOINTS
        points = np.column_stack([np.interp(arcs, length, coord) for coord in dense.T])
        if np.all(np.diff(np.linalg.norm(points-target, axis=1)) < 0):
            return points, np.stack((first, control, target)), length[-1]
    raise RuntimeError(f"No curve inside native T workspace for {target}")


def physical_row(env, g, seed):
    obs, _ = env.reset(seed=int(seed), options={"goal_xy": g.xy})
    row = {"obs": obs[0].numpy().copy()}
    for kind, actors in env.unwrapped.get_state_dict().items():
        for name, state in actors.items():
            row[f"{kind}/{name}"] = state[0].numpy().copy()
    return row


def stack_rows(rows):
    return {k: np.stack([r[k] for r in rows]) for k in rows[0]}


def prepare():
    from collect import headless_env
    from pusht_vargoal import TIP_TEE_MIN
    env = headless_env()
    try:
        for j, g in enumerate(all_groups()):
            if designs(g).is_file():
                continue
            pts, controls, lengths, supports, rng_seeds = [], [], [], [], []
            for c in range(curves(g)):
                rng = np.random.default_rng(780000+j*10+c)
                points, control, length = sample_curve(np.asarray(g.xy), rng)
                pts.append(points)
                controls.append(control)
                lengths.append(length)
                for i, point in enumerate(points):
                    base_seed = 60000000 + j*100000 + c*20000 + i*700
                    for attempt in range(700):
                        seed = base_seed + attempt
                        row = physical_row(env, g, seed)
                        if np.linalg.norm(row["obs"][14:16]-point) >= TIP_TEE_MIN:
                            break
                    else:
                        raise RuntimeError("Unable to preserve native tip clearance")
                    row["obs"][24:26] = point
                    row["actors/Tee"][:2] = point
                    row["actors/Tee"][7:] = 0
                    assert np.allclose(row["actors/Tee"][:7], row["obs"][24:31])
                    supports.append(row)
                    rng_seeds.append(seed)
            arrays = {"s_"+k:v for k,v in stack_rows(supports).items()}
            if g.split in ("id","q4"):
                qseeds = g.seed+np.arange(N_QUERY)
                query = stack_rows([physical_row(env,g,s) for s in qseeds])
                arrays.update({"q_"+k:v for k,v in query.items()})
                arrays["query_seed"] = qseeds
            write_npz(designs(g), **arrays, waypoints=pts, controls=controls, lengths=lengths,
                      goal=g.xy, support_seed=rng_seeds, quadrant=g.quadrant)
            if j%10 == 0:
                print("Prepared",g.key,flush=True)
        write_json(OUT/"design.json",dict(groups=[g.__dict__ for g in all_groups()],query_seconds=15,
                   clip_seconds=1,control_hz=20,clip_timesteps=CLIP_TIMES.tolist(),waypoints=20,
                   placement="equal arc-length interval midpoints, decreasing Euclidean distance",
                   repeat_starts=N_QUERY,train_curves_per_target=2,evaluation_curves_per_target=1))
        write_evaluation_manifest(OUT/"evaluation_curves.json")
    finally:
        env.close()


def read_design(g, prefix):
    with np.load(designs(g)) as data:
        return {k[len(prefix):]:data[k] for k in data.files if k.startswith(prefix)}


def fingerprint(rows):
    digest = hashlib.sha256()
    for k in sorted(rows):
        digest.update(k.encode())
        digest.update(np.ascontiguousarray(rows[k]).tobytes())
    return digest.hexdigest()


def write_evaluation_manifest(path):
    records=[]
    for split in ("id","q4"):
        for f in sorted((OUT/"design"/split).glob("g*.npz")):
            with np.load(f) as data:
                if data["waypoints"].shape!=(1,WAYPOINTS,2) or len(data["query_seed"])!=N_QUERY:
                    raise ValueError(f"Incomplete evaluation design in {f}")
                records.append(dict(split=split,goal_index=int(f.stem[1:]),quadrant=int(data["quadrant"]),
                    target_xy_m=data["goal"].tolist(),bezier_control_points_m=data["controls"][0].tolist(),
                    arc_length_m=float(data["lengths"][0]),ordered_waypoints_m=data["waypoints"][0].tolist(),
                    support_reset_seeds=data["support_seed"].tolist(),query_reset_seeds=data["query_seed"].tolist(),
                    query_start_sha256=fingerprint({key[2:]:data[key] for key in data.files if key.startswith("q_")})))
    if len(records)!=24:
        raise ValueError("Expected 24 distinct evaluation curves")
    write_json(path,dict(control_hz=20,query_control_ticks=300,support_control_ticks=20,
               demonstration_timesteps=CLIP_TIMES.tolist(),coordinate_system="table XY in meters",curves=records))


if __name__ == "__main__":
    prepare()

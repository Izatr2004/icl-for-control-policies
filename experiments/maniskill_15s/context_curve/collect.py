"""Reproduce native physical starts, collect separate source banks, and pack script episodes."""
import argparse
import time
from contextlib import ExitStack
from unittest.mock import patch

import numpy as np
import torch

from protocol import (EPISODES, HZ, IMAGE_SIZE, JIMMY, NEIL, ROOT, STEPS, episode_file, group_file,
                      groups, write_json, write_npz)


def headless_env():
    from ocbench_script import make_env
    from sapien.wrapper import actor_builder, urdf_loader
    import sapien
    # SAPIEN 3.0.3 constructs Vulkan materials while parsing URDF even when
    # rendering is disabled. Collision shapes, inertia, and all joints are retained.
    class HeadlessMaterial:
        def __init__(self, *args, **kwargs):
            pass

    with ExitStack() as stack:
        stack.enter_context(patch.object(sapien.render, "RenderMaterial", HeadlessMaterial))
        stack.enter_context(patch.object(urdf_loader, "RenderMaterial", HeadlessMaterial))
        for name in vars(actor_builder.ActorBuilder):
            if name.startswith("add_") and "visual" in name:
                stack.enter_context(patch.object(actor_builder.ActorBuilder, name, lambda self,*a,**kw: self))
        return make_env(False, STEPS)


def prepare():
    env = headless_env()
    try:
        for g in groups():
            path = group_file("starts", g)
            if path.exists():
                continue
            rows = []
            for ep in range(g.episodes):
                obs, _ = env.reset(seed=g.seed + ep, options={"goal_xy": g.xy})
                row = {"obs": obs[0].numpy().copy()}
                for kind, objects in env.unwrapped.get_state_dict().items():
                    for name, state in objects.items():
                        row[f"{kind}/{name}"] = state[0].numpy().copy()
                rows.append(row)
            write_npz(path, **{k: np.stack([r[k] for r in rows]) for k in rows[0]})
        write_json(ROOT / "starts.json", [g.__dict__ for g in groups()])
    finally:
        env.close()


def pack(g):
    path = group_file("script", g)
    if path.exists():
        return
    files = [episode_file(g, i) for i in range(g.episodes)]
    if not all(p.is_file() for p in files):
        return
    rows = []
    for p in files:
        with np.load(p) as d:
            rows.append({k: d[k] for k in d.files})
    write_npz(path, **{k: np.stack([r[k] for r in rows]) for k in rows[0]})


def script(shard, shards):
    from ocbench_script import FiveSecondFeedbackPushT, FiveSecondPandaStick, episode
    env = headless_env()
    arm = FiveSecondPandaStick(env.unwrapped)
    start = time.monotonic()
    n = 0
    try:
        for g in groups():
            for ep in range(shard, g.episodes, shards):
                path = episode_file(g, ep)
                if path.exists():
                    continue
                _, arrays = episode(env, arm, g.quadrant, g.seed + ep, False, FiveSecondFeedbackPushT, g.xy)
                assert np.allclose(arrays["state"][0, 0, 21:23], g.xy, atol=1e-6)
                write_npz(path, obs=arrays["state"][0], action=arrays["action"][0], overlap=arrays["overlap"][0],
                          final_obs=arrays["final_state"][0], seed=np.int64(g.seed + ep))
                n += 1
                if n % 8 == 0:
                    print(f"collected {n} new script episodes in {time.monotonic()-start:.1f}s, {g.key}", flush=True)
            # Multiple collectors may reach the last episode simultaneously. Atomic rename is safe.
            pack(g)
    finally:
        env.close()


def sim_env(batch, source):
    import gymnasium as gym
    from task import ENV_ID, NEIL_15S_ENV_ID
    from mani_skill.utils.wrappers.flatten import FlattenRGBDObservationWrapper
    cam = source == "neil"
    env = gym.make(NEIL_15S_ENV_ID if cam else ENV_ID, obs_mode="rgb" if cam else "state",
                   num_envs=batch, sim_backend="physx_cuda", control_mode="pd_joint_delta_pos",
                   reward_mode="none", max_episode_steps=STEPS)
    if cam:
        env = FlattenRGBDObservationWrapper(env, rgb=True, depth=False, state=True)
    if env.unwrapped.control_freq != HZ:
        raise ValueError("Unexpected control frequency")
    return env


def numerical(base):
    return torch.cat((base.agent.robot.get_qpos(), base.agent.robot.get_qvel(), base.agent.tcp.pose.raw_pose,
                      base.goal_tee.pose.p, base.tee.pose.raw_pose), dim=1)


def hidden_frame(env):
    # Take a second image between control steps. The goal has no collision
    # geometry. Restore its pose before computing actions, rewards or physics.
    base = env.unwrapped
    base.goal_tee.hide_visual()
    try:
        rgb = base._get_obs_sensor_data()["base_camera"]["rgb"]
        pooled = torch.nn.functional.adaptive_avg_pool2d(rgb.permute(0,3,1,2).float(), (IMAGE_SIZE,IMAGE_SIZE))
        return pooled.round().to(torch.uint8).flatten(1)
    finally:
        base.goal_tee.show_visual()


def restore(env, rows, xy, camera=False):
    base = env.unwrapped
    dev = base.device
    env.reset(seed=571933, options={"goal_xy": xy})
    sub = {}
    for key, values in rows.items():
        if "/" in key:
            kind, name = key.split("/", 1)
            sub.setdefault(kind, {})[name] = torch.as_tensor(values, device=dev)
    base.set_state_dict(sub)
    base.agent.controller.reset()
    state = numerical(base)
    ref = torch.as_tensor(rows["obs"], device=dev)
    # FK quaternions q and -q represent exactly the same rotation.
    delta = (state - ref).abs()
    for s in (slice(17,21), slice(27,31)):
        delta[:,s] = torch.minimum(delta[:,s].amax(1), (state[:,s]+ref[:,s]).abs().amax(1))[:,None]
    error = delta.amax().item()
    if error > 5e-4:
        raise ValueError(f"Physical reset mismatch {error:g} at field {int(delta.amax(0).argmax())}")
    if camera:
        return env.observation(base.get_obs()), error
    return state, error


def read_rows(g, ids):
    with np.load(group_file("starts", g)) as d:
        return {k: d[k][ids] for k in d.files}


def actor(source, env):
    if source == "jimmy":
        from pusht_state_ppo import load_actor
        return load_actor(JIMMY, device=env.unwrapped.device).act
    if source == "script_bc":
        from model_training import load_bc
        return load_bc()
    if source == "neil":
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(".local/ManiSkill/examples/baselines/ppo").resolve()))
        from ppo_rgb import Agent
        sample, _ = env.reset(seed=18388)
        model = Agent(env, sample).to(env.unwrapped.device).eval()
        model.load_state_dict(torch.load(NEIL, weights_only=True, map_location=env.unwrapped.device))
        return lambda obs: model.get_action(obs, deterministic=True)
    raise ValueError(source)


@torch.inference_mode()
def policy_bank(source, shard, shards):
    # Many distinct targets share a single GPU simulation step.
    num_groups = 3 if source == "neil" else 8
    env = sim_env(num_groups*EPISODES, source)
    policy = actor(source, env)
    cam = source == "neil"
    try:
        pending=[g for j,g in enumerate(groups()) if j%shards==shard and g.split!="bc_q4"
                 and not group_file(source,g).is_file()]
        batches=[]
        for size in sorted({g.episodes for g in pending}):
            subset=[g for g in pending if g.episodes==size]
            batches.extend(subset[i:i+num_groups] for i in range(0,len(subset),num_groups))
        for gs in batches:
            slots=gs+[gs[-1]]*(num_groups-len(gs))
            parts=[[] for g in gs]
            for lo in range(0,gs[0].episodes,EPISODES):
                ids=np.arange(lo,min(gs[0].episodes,lo+EPISODES))
                padded=np.pad(ids,(0,EPISODES-len(ids)),mode="edge")
                rowlist=[read_rows(g,padded) for g in slots]
                rows={k:np.concatenate([r[k] for r in rowlist]) for k in rowlist[0]}
                xy=np.repeat([g.xy for g in slots],EPISODES,axis=0)
                obs, error = restore(env,rows,xy,cam)
                if hasattr(policy, "reset"):
                    policy.reset()
                buf = []
                frames = []
                for t in range(STEPS):
                    state = numerical(env.unwrapped) if cam else obs
                    if cam:
                        frames.append(hidden_frame(env))
                    a = policy(obs).clamp(-1,1)
                    obs, _, _, truncated, info = env.step(a)
                    overlap = env.unwrapped.pseudo_render_intersection()
                    buf.append((state.clone(),a,overlap))
                assert truncated.all() and torch.equal(overlap >= env.unwrapped.intersection_thresh, info["success"])
                final = numerical(env.unwrapped)
                cols = {k: torch.stack([r[i] for r in buf],1).cpu().numpy()
                        for i,k in enumerate(("obs","action","overlap"))}
                cols["final_obs"]=final.cpu().numpy()
                if cam:
                    cols["rgb"] = torch.stack(frames,1).cpu().numpy()
                for j,g in enumerate(gs):
                    sl=slice(j*EPISODES,j*EPISODES+len(ids))
                    parts[j].append(dict(seed=g.seed+ids,**{k:v[sl] for k,v in cols.items()}))
            for g,episodes in zip(gs,parts):
                write_npz(group_file(source,g), **{k:np.concatenate([p[k] for p in episodes]) for k in episodes[0]})
            print(source,[g.key for g in gs],"reset error",error,flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", choices=["starts","script","jimmy","neil","script_bc","pack"])
    parser.add_argument("shard", nargs="?", type=int, default=0)
    parser.add_argument("shards", nargs="?", type=int, default=1)
    args = parser.parse_args()
    if args.source == "starts":
        prepare()
    elif args.source == "script":
        script(args.shard,args.shards)
    elif args.source == "pack":
        for group in groups():
            pack(group)
    else:
        policy_bank(args.source,args.shard,args.shards)

"""Scripted, goal-conditioned demonstrations in the shared variable-goal Push-T task."""
import argparse
from functools import lru_cache
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytorch_kinematics as pk
import torch
import pusht_vargoal  # Registers the shared environment.

from common import CAMERA, CONTROLLER, HORIZON
from ocbench_motion import approach_offsets, curved_waypoint, hermite_tangents, hermite_waypoint, push_limit


# Boundary of the T in its centre-of-mass frame, counterclockwise.
BOUNDARY = np.array([
    [-.10, -.0625], [.10, -.0625], [.10, -.0125], [.025, -.0125],
    [.025, .1375], [-.025, .1375], [-.025, -.0125], [-.10, -.0125],
], dtype=np.float32)


def candidates(device):
    corners = torch.as_tensor(BOUNDARY, device=device)
    edges = corners.roll(-1, dims=0) - corners
    normals = torch.nn.functional.normalize(torch.stack((-edges[:, 1], edges[:, 0]), -1), dim=-1)
    fractions = torch.linspace(.14, .86, 5, device=device)
    points = corners[:, None] + fractions[None, :, None] * edges[:, None]
    return points.flatten(0, 1), normals.repeat_interleave(len(fractions), dim=0)


def yaw(pose):
    w, x, y, z = pose[..., 3:].unbind(-1)
    return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y.square() + z.square()))


def angle(error):
    return torch.atan2(error.sin(), error.cos())


@lru_cache(maxsize=2)
def panda_chain(path, link, device):
    return pk.build_serial_chain_from_urdf(Path(path).read_text(), link).to(device=device)


class Script:
    """Plan pushes with a planar contact model and execute them using Panda IK."""
    def __init__(self, env, seed, diversity, motion="ocbench"):
        self.env = env
        self.device = env.device
        self.points, self.normals = candidates(self.device)
        self.chain = panda_chain(env.agent.urdf_path, env.agent.ee_link_name, self.device)
        if list(self.chain.get_joint_parameter_names()) != list(env.agent.arm_joint_names):
            raise ValueError("Unexpected Panda joint order")
        self.rng = torch.Generator(device=self.device).manual_seed(seed)
        self.diversity = diversity
        self.motion = motion
        n = env.num_envs
        self.phase = torch.zeros(n, dtype=torch.long, device=self.device)
        self.age = torch.zeros_like(self.phase)
        self.position = torch.zeros(n, 2, device=self.device)
        self.direction = torch.zeros_like(self.position)
        self.speed = .048 + .016 * diversity * torch.rand(n, generator=self.rng, device=self.device)
        self.history = torch.zeros(n, 4, dtype=torch.int64, device=self.device)
        self.done = torch.zeros(n, device=self.device, dtype=torch.bool)
        # Fixed throughout an episode, as in OCBench's sampled controller parameters.
        def random(*shape):
            return torch.rand(shape, generator=self.rng, device=self.device)

        if motion == "ocbench":
            self.curve_sign = torch.where(random(n) < .5, -1., 1.)
            self.curve_trim = .7 + .5 * random(n, 2)
            self.curve_lift = .005 + .009 * random(n, 2)
            self.preload = 1 + (random(n) * 2).floor()
            self.ramp = 2 + (random(n) * 3).floor()
            self.push_height = .018 + .007 * diversity * (2 * random(n) - 1)
            self.approach_start = torch.zeros(n, 3, device=self.device)
            self.approach_offsets = torch.zeros(n, 2, 3, device=self.device)
            self.approach_steps = torch.ones(n, device=self.device)

    def plan(self, obj, goal, tcp):
        entry, finish = self.ranked_plans(obj, goal, tcp, 1)
        return entry[:, 0], finish[:, 0]

    def ranked_plans(self, obj, goal, tcp, count, distinct_edges=False):
        centre = obj[:, :2]
        orientation = yaw(obj)
        c, s = orientation.cos(), orientation.sin()
        rotation = torch.stack((c, -s, s, c), -1).reshape(-1, 2, 2)
        r = self.points @ rotation.transpose(-1, -2)
        force = self.normals @ rotation.transpose(-1, -2)
        # Approximate angular motion per metre of push around the block centre.
        torque = (r[..., 0] * force[..., 1] - r[..., 1] * force[..., 0]) / .008
        touch = centre[:, None] + r - .009 * force
        entry = touch - .018 * force
        error = goal[:, :2] - centre
        error_angle = angle(yaw(goal) - orientation)
        distances = torch.tensor([.023, .049, .085, .125], device=self.device)
        translation = force[:, :, None] * distances[None, None, :, None] * .75
        rotation_delta = torque[:, :, None] * distances
        remaining = (error[:, None, None] - translation).square().sum(-1)
        residual_angle = angle(error_angle[:, None, None] - rotation_delta)
        cost = remaining + (.09 * residual_angle).square()
        cost += .012 * (entry - tcp[:, None, :2]).norm(dim=-1)[:, :, None]
        exit_xy = touch[:, :, None] + force[:, :, None] * distances[None, None, :, None]
        low = torch.tensor([-.395, -.416], device=self.device)
        high = torch.tensor([.043, .416], device=self.device)
        valid = ((entry >= low) & (entry <= high)).all(-1)[:, :, None]
        valid = valid & ((exit_xy >= low) & (exit_xy <= high)).all(-1)
        cost = cost + (~valid) * 10
        cost += .0018 * self.diversity * torch.rand(cost.shape, generator=self.rng, device=self.device)
        contact_cost, length = cost.min(dim=-1)
        if distinct_edges:
            edge_cost, edge_point = contact_cost.reshape(len(contact_cost), len(BOUNDARY), -1).min(-1)
            edge = edge_cost.topk(count, largest=False).indices
            idx = edge * (len(self.points) // len(BOUNDARY)) + edge_point.gather(1, edge)
        else:
            idx = contact_cost.topk(count, largest=False).indices
        row = torch.arange(len(idx), device=self.device)[:, None]
        return entry[row, idx], exit_xy[row, idx, length[row, idx]]

    def action(self, obs, info):
        goal, obj = obs[:, 21:24], obs[:, 24:31]
        goal_pose = torch.cat((goal, self.env.goal_tee.pose.q), -1)
        tcp = obs[:, 14:17]
        # Lift, travel above the chosen contact, lower, then push.
        replan = self.age == 0
        entry, finish = self.plan(obj, goal_pose, tcp)
        planning = (self.phase == 0) & replan
        self.position = torch.where(planning[:, None], entry, self.position)
        self.direction = torch.where(planning[:, None], finish, self.direction)
        z_high, z_low = .070, .018
        target_xy = torch.where((self.phase == 3)[:, None], self.direction, self.position)
        target_xy = torch.where((self.phase == 0)[:, None], tcp[:, :2], target_xy)
        z = torch.where(self.phase < 2, z_high, z_low)
        target = torch.cat((target_xy, z[:, None]), -1)
        error = target - tcp
        move_error = error
        speed = self.speed
        if self.motion == "ocbench":
            target[:, 2] = torch.where(self.phase < 2, z_high, self.push_height)
            error = target - tcp
            move_error = error
            approaching = self.phase == 1
            new_segment = approaching & replan
            self.approach_start = torch.where(new_segment[:, None], tcp, self.approach_start)
            offsets = approach_offsets(tcp, target, self.curve_sign, self.curve_trim,
                                       self.curve_lift, self.diversity)
            self.approach_offsets = torch.where(new_segment[:, None, None], offsets, self.approach_offsets)
            duration = (1.875 * error.norm(dim=-1) / .048).ceil().clamp(3, 13)
            self.approach_steps = torch.where(new_segment, duration, self.approach_steps)
            waypoint = curved_waypoint(self.approach_start, target, self.approach_offsets,
                                       (self.age + 2) / self.approach_steps)
            move_error = torch.where(approaching[:, None], waypoint - tcp, error)
            speed = torch.where(self.phase == 3,
                                push_limit(self.age, speed, self.preload, self.ramp), speed)
        close = error.norm(dim=-1) < .011
        limit = torch.tensor([9, 17, 9, 15], device=self.device)[self.phase]
        advance = close | (self.age >= limit)
        self.history.scatter_add_(1, self.phase[:, None], torch.ones_like(self.phase[:, None]))
        self.phase = torch.where(advance, (self.phase + 1) % 4, self.phase)
        self.age = torch.where(advance, 0, self.age + 1)
        self.done |= info["success"]
        delta = move_error * (speed / move_error.norm(dim=-1).clamp_min(1e-6)).clamp_max(1)[:, None]
        return self.joint_command(obs, delta)

    def joint_command(self, obs, delta):
        tcp = obs[:, 14:17]
        q = obs[:, :7]
        jac = self.chain.jacobian(q)
        # Keep the stick orientation stable while moving the tip.
        w, x, y, z = obs[:, 17:21].unbind(-1)
        tilt = torch.stack((2 * (w * x - y * z), 2 * (x * z + w * y), torch.zeros_like(w)), -1)
        desired = torch.cat((delta, .35 * tilt), -1)
        regularizer = .025 ** 2 * torch.eye(6, device=self.device)
        dq = (jac.transpose(-1, -2) @ torch.linalg.solve(
            jac @ jac.transpose(-1, -2) + regularizer, desired.unsqueeze(-1)
        )).squeeze(-1)
        command = dq * 16
        command = command / command.abs().amax(dim=-1, keepdim=True).clamp_min(1)
        # Lift away after alignment so that the tip does not keep pushing.
        lift = torch.zeros_like(desired)
        lift[:, 2] = (.074 - tcp[:, 2]).clamp(0, .022)
        withdraw = (jac.transpose(-1, -2) @ torch.linalg.solve(
            jac @ jac.transpose(-1, -2) + regularizer, lift.unsqueeze(-1)
        )).squeeze(-1)
        return torch.where(self.done[:, None], (withdraw * 16).clamp(-1, 1), command)


class HermiteScript(Script):
    """Sample task phases, follow an OCBench-style smooth plan, and replan on stalls."""

    def __init__(self, env, seed, diversity):
        super().__init__(env, seed, diversity, motion="ocbench")
        n = env.num_envs
        def rand():
            return torch.rand(n, generator=self.rng, device=self.device)
        self.push_height = .017 + .008 * diversity * (2 * rand() - 1)
        self.approach_height = .065 + .014 * diversity * rand()
        self.approach_side = (2 * rand() - 1) * .055 * diversity
        self.transit_speed = .037 + .015 * diversity * rand()
        self.contact_speed = .019 + .012 * diversity * rand()
        self.points_plan = torch.zeros(n, 7, 3, device=self.device)
        self.times = torch.arange(7, device=self.device).float().expand(n, -1).clone()
        self.tangents = torch.zeros_like(self.points_plan)
        self.stops = torch.tensor([True, False, False, True, True, False, True],
                                  device=self.device).expand(n, -1)
        self.elapsed = torch.zeros(n, device=self.device)
        self.wait = torch.zeros_like(self.elapsed)
        self.replan = torch.ones(n, dtype=torch.bool, device=self.device)
        self.replans = torch.zeros(n, dtype=torch.long, device=self.device)

    def set_plan(self, obj, goal, tcp):
        self.install_plan(tcp, *self.plan(obj, goal, tcp))

    def install_plan(self, tcp, entry, finish):
        direction = torch.nn.functional.normalize(finish - entry, dim=-1)
        preload = entry + .018 * direction
        travel = entry - tcp[:, :2]
        normal = torch.nn.functional.normalize(torch.stack((-travel[:, 1], travel[:, 0]), -1), dim=-1)
        midpoint = tcp[:, :2] + .5 * travel + self.approach_side[:, None] * normal
        def xyz(xy, z):
            return torch.cat((xy, z[:, None]), -1)
        points = torch.stack((
            tcp, xyz(tcp[:, :2], self.approach_height), xyz(midpoint, self.approach_height),
            xyz(entry, self.approach_height), xyz(entry, self.push_height),
            xyz(preload, self.push_height), xyz(finish, self.push_height),
        ), 1)
        speeds = torch.stack((self.transit_speed, self.transit_speed, self.transit_speed,
                              self.transit_speed * .75, self.contact_speed * .60, self.contact_speed), -1)
        lengths = (points[:, 1:] - points[:, :-1]).norm(dim=-1)
        times = torch.nn.functional.pad((1.5 * lengths / speeds).ceil().clamp_min(2).cumsum(1), (1, 0))
        replanning = self.replan
        self.points_plan = torch.where(replanning[:, None, None], points, self.points_plan)
        self.times = torch.where(replanning[:, None], times, self.times)
        tangents = hermite_tangents(points, times, self.stops)
        self.tangents = torch.where(replanning[:, None, None], tangents, self.tangents)
        self.elapsed = torch.where(replanning, 0, self.elapsed)
        self.wait = torch.where(replanning, 0, self.wait)
        self.replans += replanning

    def action(self, obs, info):
        obj = obs[:, 24:31]
        goal = torch.cat((obs[:, 21:24], self.env.goal_tee.pose.q), -1)
        tcp = obs[:, 14:17]
        self.done |= info["success"]
        self.set_plan(obj, goal, tcp)
        proposed = self.elapsed + 1
        # Hold the plan at the overhead and lower waypoints until feedback confirms arrival.
        at_approach = (self.elapsed <= self.times[:, 3]) & (proposed >= self.times[:, 3])
        at_lower = (self.elapsed <= self.times[:, 4]) & (proposed >= self.times[:, 4])
        blocking = (at_approach & ((tcp - self.points_plan[:, 3]).norm(dim=-1) > .014)) | (
            at_lower & ((tcp - self.points_plan[:, 4]).norm(dim=-1) > .012))
        limit = torch.where(at_approach, self.times[:, 3], self.times[:, 4])
        self.elapsed = torch.where(blocking, limit, proposed)
        self.wait = torch.where(blocking, self.wait + 1, 0)
        target = hermite_waypoint(self.points_plan, self.times, self.tangents, self.elapsed + 1)
        target = torch.where(blocking[:, None],
                             hermite_waypoint(self.points_plan, self.times, self.tangents, self.elapsed),
                             target)
        arrived = (tcp - self.points_plan[:, -1]).norm(dim=-1) < .011
        expired = self.elapsed >= self.times[:, -1] + 6
        stalled = self.wait >= 8
        self.replan = ((arrived & (self.elapsed >= self.times[:, 5])) | expired | stalled) & ~self.done
        phase = (self.elapsed >= self.times[:, 1]).long()
        phase += (self.elapsed >= self.times[:, 3]).long()
        phase += (self.elapsed >= self.times[:, 4]).long()
        self.phase = phase
        self.history.scatter_add_(1, phase[:, None], torch.ones_like(phase[:, None]))
        error = target - tcp
        speed = torch.where(phase == 3, self.contact_speed * 1.4, self.transit_speed * 1.4)
        delta = error * (speed / error.norm(dim=-1).clamp_min(1e-6)).clamp_max(1)[:, None]
        return self.joint_command(obs, delta)


def make_env(args):
    env = gym.make("PushTVarGoal-v1", num_envs=args.envs,
                    obs_mode="rgb+state" if args.rgb else "state",
                    goal_quadrants=tuple(args.quadrants), control_mode=CONTROLLER,
                    sim_backend=args.backend)
    if args.rgb:
        base = env.unwrapped
        base._hidden_objects.append(base.goal_tee)
    return env


@torch.inference_mode()
def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    results = []
    env = make_env(args)
    try:
        for quadrant in args.quadrants:
            env.unwrapped.goal_quadrants = (quadrant,)
            for batch in range(args.batches):
                seed = args.seed + 1000 * quadrant + batch * args.envs
                obs, info = env.reset(seed=seed)
                script = (HermiteScript(env.unwrapped, seed + 1, args.diversity)
                          if args.motion == "hermite" else Script(env.unwrapped, seed + 1, args.diversity, args.motion))
                frames = {}
                probe_state = obs["state"] if args.rgb else obs
                if probe_state.shape[-1] != 31:
                    raise ValueError(f"Expected the shared 31-field state, got {probe_state.shape}")
                if args.rgb and CAMERA not in obs["sensor_data"]:
                    raise ValueError(f"Expected camera {CAMERA} in the sensor output")
                ever = torch.zeros(args.envs, dtype=torch.bool, device=script.device)
                peak = torch.zeros(args.envs, device=script.device)
                for _ in range(HORIZON):
                    state = obs["state"] if args.rgb else obs
                    command = script.action(state, info)
                    phase = script.phase
                    values = dict(state=state, action=command, phase=phase)
                    if args.rgb:
                        values["rgb"] = obs["sensor_data"][CAMERA]["rgb"]
                        values["proprio"] = state[:, :21]
                    for key, item in values.items():
                        frames.setdefault(key, []).append(item.cpu().numpy().copy())
                    obs, _, _, _, info = env.step(command)
                    ever |= info["success"]
                    peak = torch.maximum(peak, env.unwrapped.pseudo_render_intersection())
                row = dict(quadrant=quadrant, seed=seed, episodes=args.envs, once=int(ever.sum()),
                           end=int(info["success"].sum()), peak_overlap=float(peak.mean()),
                           phase_steps=script.history.float().mean(0).tolist())
                if isinstance(script, HermiteScript):
                    row["mean_push_plans"] = float(script.replans.float().mean())
                np.savez_compressed(args.out / f"q{quadrant}-batch-{batch:03d}.npz",
                                    **{key: np.stack(items, axis=1) for key, items in frames.items()},
                                    success_once=ever.cpu().numpy(),
                                    success_end=info["success"].cpu().numpy())
                results.append(row)
                print(json.dumps(row), flush=True)
    finally:
        env.close()
    record = dict(source="scripted", env="PushTVarGoal-v1", controller=CONTROLLER,
                  settings={**vars(args), "out": str(args.out)}, batches=results)
    (args.out / "summary.json").write_text(json.dumps(record, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--backend", choices=("physx_cpu", "physx_cuda"), default="physx_cpu")
    parser.add_argument("--envs", type=int, default=1)
    parser.add_argument("--batches", type=int, default=2)
    parser.add_argument("--quadrants", type=int, nargs="+", choices=(1, 2, 3, 4), default=(1, 2, 3, 4))
    parser.add_argument("--seed", type=int, default=44001)
    parser.add_argument("--diversity", type=float, default=.35)
    parser.add_argument("--motion", choices=("direct", "ocbench", "hermite"), default="hermite")
    parser.add_argument("--rgb", action="store_true")
    run(parser.parse_args())

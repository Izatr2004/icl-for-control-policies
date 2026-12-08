"""Collect OCBench-style feedback demonstrations on ManiSkill Push-T."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
from unittest.mock import patch

import gymnasium as gym
import numpy as np
import torch
from scipy.optimize import lsq_linear
from shapely.geometry import LineString
from mani_skill.envs.tasks.tabletop.push_t import TableSceneBuilder, WhiteTableSceneBuilder
from mani_skill.utils import gym_utils
from pusht_vargoal import QUAD_ORIGIN

from push_t_geometry import SHAPE, TARGET_YAW, footprint
from scripted import FeedbackPushT, wrap
from task import ENV_ID, STEPS


# The original planner's reach penalties are relative to its table center at x=.44.
ORIGIN_SHIFT = np.array([.44 - QUAD_ORIGIN[0], -QUAD_ORIGIN[1], 0.])
PHASES = ("pick", "lift", "travel", "lower", "push", "withdraw")
CONTROL_MODE = "pd_joint_delta_pos"


class PlannerView:
    """State in the original planner's axes. Only the horizontal origin moves."""

    def __init__(self, base, state):
        self.unwrapped = self
        self._control_timestep = 1. / base.control_freq
        # OCBench's Primitive initializes these for its optional gripper/rotation commands.
        self._lite = True
        self._ee_action_delta = np.array([.05, .05, .05, .3, 0.])
        self.goal_xy = state[21:23] + ORIGIN_SHIFT[:2]
        if abs(wrap(float(base.goal_z_rot) - TARGET_YAW)) > 1e-6:
            raise ValueError("The script expects the shared target orientation")
        self.goal_shape = footprint(self.goal_xy, TARGET_YAW)

    def observe(self, state, overlap):
        self.tip = state[14:17] + ORIGIN_SHIFT
        w, x, y, z = state[27:31]
        yaw = np.arctan2(2 * (w*z + x*y), 1 - 2*(y*y + z*z))
        self.block_pose = state[24:26] + ORIGIN_SHIFT[:2], yaw
        self.overlap = overlap


class PandaStick:
    """Track the requested stick-tip waypoint using the native seven joint deltas."""

    def __init__(self, base):
        self.tcp = base.agent.tcp
        self.model = base.agent.robot.create_pinocchio_model()
        self.link_index = int(self.tcp.index.item())
        config = base.agent.controller.controllers["arm"].config
        if not (config.normalize_action and config.use_delta and not config.use_target
                and config.upper == -config.lower):
            raise ValueError("Expected symmetric current-position Panda joint deltas")
        self.max_joint_delta = config.upper

    def action(self, state, target):
        # Pinocchio gives both Jacobian blocks in the tip frame.
        rotation = self.tcp.pose.sp.to_transformation_matrix()[:3, :3]
        jac = self.model.compute_single_link_local_jacobian(state[:7], self.link_index)
        offset = target - state[14:17]
        tilt = np.cross(rotation[:, 2], [0., 0., -1.])
        desired = np.r_[rotation.T @ offset, rotation.T @ (.35 * tilt)]
        dq = jac.T @ np.linalg.solve(jac @ jac.T + .025**2 * np.eye(6), desired)
        action = 1.6 * dq / self.max_joint_delta
        return (action / max(1., np.max(np.abs(action)))).astype(np.float32)


class FiveSecondPandaStick(PandaStick):
    """Track the tip and its tilt using each joint's available motion."""

    def action(self, state, target, rotation=None):
        # A batched simulator supplies each stick's measured orientation explicitly.
        if rotation is None:
            rotation = self.tcp.pose.sp.to_transformation_matrix()[:3, :3]
        jac = self.model.compute_single_link_local_jacobian(state[:7], self.link_index)
        offset = rotation.T @ (target - state[14:17])
        offset *= min(1., .075 / max(1e-8, np.linalg.norm(offset)))
        # The round stick can turn about its own axis without changing contact.
        tilt = (rotation.T @ np.cross(rotation[:, 2], [0., 0., -1.]))[:2]
        matrix = np.vstack((jac[:3], .12 * jac[3:5], .035 * np.eye(7)))
        desired = np.r_[1.85 * offset, .12 * .6 * tilt, np.zeros(7)]
        bounds = (-self.max_joint_delta, self.max_joint_delta)
        dq = lsq_linear(matrix, desired, bounds=bounds, method="bvls").x
        return np.clip(dq / self.max_joint_delta, -1., 1.).astype(np.float32)


class FiveSecondFeedbackPushT(FeedbackPushT):
    """Take a low approach when the path to contact clears the block."""

    push_fraction = 1.05
    min_push_distance = .003
    max_push_distance = .065
    motion_damping = .65
    tip_clearance = SHAPE.buffer(.006)

    def _choose_plan(self, xy, yaw, frame, tip):
        super()._choose_plan(xy, yaw, frame, tip)
        entry = self.model.points[self.contact] - .012 * self.model.normal[self.contact]
        start = (tip[:2] - xy) @ frame
        self.low_approach = not LineString([start, entry]).intersects(self.tip_clearance)
        if self.low_approach:
            self.stage = "travel"

    def _approach(self, target, info):
        if self.stage == "travel" and self.low_approach:
            target = np.r_[target[:2], self.height + .003]
        return super()._approach(target, info)


def make_env(rgb, horizon_steps=STEPS):
    # The stock table builder applies white paint to a render shape after building
    # the table. Headless SAPIEN has no render shapes. Keep the parent table build
    # and WhiteTableSceneBuilder.initialize (Panda base pose and reset) intact.
    headless = patch.object(WhiteTableSceneBuilder, "build", TableSceneBuilder.build)
    with nullcontext() if rgb else headless:
        return gym.make(ENV_ID, num_envs=1, max_episode_steps=horizon_steps, obs_mode="rgb" if rgb else "state",
                        control_mode=CONTROL_MODE, sim_backend="physx_cpu",
                        render_backend="sapien_cuda" if rgb else "none", reward_mode="none")


def read_state(base, obs, rgb):
    if rgb:
        # The RGB observation intentionally omits object pose. The scripted teacher
        # can read simulation state, while the recorded camera remains goal-hidden.
        robot = base.agent.robot
        obs = torch.cat((robot.get_qpos(), robot.get_qvel(), base.agent.tcp.pose.raw_pose,
                         base.goal_tee.pose.p, base.tee.pose.raw_pose), dim=1)
    state = obs[0].detach().cpu().numpy().copy()
    if state.shape != (31,):
        raise ValueError(f"Unexpected state shape {state.shape}")
    return state


def episode(env, arm, quadrant, seed, rgb, controller_type=FeedbackPushT, goal_xy=None):
    base = env.unwrapped
    horizon_steps = gym_utils.find_max_episode_steps_value(env)
    base.goal_quadrants = (quadrant,)
    options = {"goal_xy": goal_xy} if goal_xy is not None else {}
    obs, info = env.reset(seed=seed, options=options)
    if int(base.goal_quadrant.item()) != quadrant:
        raise RuntimeError("ManiSkill sampled an unexpected goal quadrant")
    state = read_state(base, obs, rgb)
    view = PlannerView(base, state)
    controller = controller_type(view, seed + 1)
    overlap = float(base.pseudo_render_intersection().item())
    success = bool(info["success"].item())
    states, actions, phases, overlaps, successes, images = [], [], [], [], [], []
    for tick in range(horizon_steps):
        view.observe(state, overlap)
        waypoint = controller.waypoint({"time": [tick / base.control_freq], "success": success})
        action = arm.action(state, waypoint - ORIGIN_SHIFT)
        if not np.isfinite(action).all() or np.max(np.abs(action)) > 1:
            raise RuntimeError("Invalid Panda joint action")
        states.append(state)
        actions.append(action)
        phases.append(PHASES.index(controller.stage))
        if rgb:
            frame = obs["sensor_data"]["base_camera"]["rgb"][0].cpu().numpy().copy()
            if frame.shape != (64, 64, 3) or frame.dtype != np.uint8:
                raise ValueError(f"Unexpected camera frame {frame.shape} {frame.dtype}")
            images.append(frame)
        obs, _, _, truncated, info = env.step(torch.from_numpy(action[None]))
        if bool(truncated.item()) != (tick + 1 == horizon_steps):
            raise RuntimeError("Unexpected episode duration")
        state = read_state(base, obs, rgb)
        overlap = float(base.pseudo_render_intersection().item())
        success = bool(info["success"].item())
        if success != (overlap >= base.intersection_thresh):
            raise RuntimeError("Native overlap and success flag disagree")
        overlaps.append(overlap)
        successes.append(success)
    row = dict(seed=seed, quadrant=quadrant, reached=any(successes), finished=success,
               first_reach_step=successes.index(True) + 1 if any(successes) else None,
               peak_overlap=max(overlaps), final_overlap=overlap, plans=controller.plans)
    arrays = dict(state=np.asarray(states)[None], action=np.asarray(actions)[None],
                  phase=np.asarray(phases, dtype=np.uint8)[None], overlap=np.asarray(overlaps, np.float32)[None],
                  success_once=np.array([row["reached"]]), success_end=np.array([success]),
                  final_state=state[None], seed=np.array([seed]), quadrant=np.array([quadrant]))
    if rgb:
        arrays["rgb"] = np.asarray(images)[None]
        arrays["proprio"] = arrays["state"][:, :, :21]
    return row, arrays


def save_episode(path, arrays):
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as out:
        np.savez_compressed(out, **arrays)
    temp.replace(path)


def save_summary(path, summary):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(summary, indent=2) + "\n")
    temp.replace(path)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True, help="Seed base; each quadrant adds 10,000 times its number")
    parser.add_argument("--per-quadrant", type=int, default=4)
    parser.add_argument("--seconds", type=int, choices=(5, 15), default=15,
                        help="Simulated episode duration at 20 control steps per second")
    parser.add_argument("--rgb", action="store_true", help="Record paired goal-hidden native camera frames")
    args = parser.parse_args()
    if args.per_quadrant < 1 or args.per_quadrant > 10000 or args.seed < 0:
        parser.error("Use a nonnegative seed and 1 to 10000 trials per quadrant")
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "summary.json"
    horizon_steps = args.seconds * 20
    settings = dict(environment=ENV_ID, control_mode=CONTROL_MODE, horizon_steps=horizon_steps,
                    control_hz=20, seed_base=args.seed, rgb=args.rgb)
    if args.seconds == 5:
        settings["controller"] = "five-second-feedback-v1"
    summary = dict(**settings, per_quadrant=args.per_quadrant, phases=PHASES, episodes=0,
                   reached=0, finished=0, trials=[])
    if path.exists():
        summary = json.loads(path.read_text())
        if any(summary.get(key) != value for key, value in settings.items()):
            parser.error("This output directory belongs to a different collection")
        previous_count = summary.get("per_quadrant", len(summary["trials"]) // 4)
        if previous_count != args.per_quadrant:
            parser.error("The saved collection has a different number of trials per quadrant")
    elif any(args.out.glob("*.npz")):
        parser.error("Existing trajectories have no summary identifying their seed cohort")
    else:
        save_summary(path, summary)
    recorded = {r["seed"]: r for r in summary["trials"]}
    env = make_env(args.rgb, horizon_steps)
    try:
        if env.unwrapped.control_freq != 20 or gym_utils.find_max_episode_steps_value(env) != horizon_steps:
            raise RuntimeError(f"Expected {horizon_steps} native decisions at 20 Hz")
        short = args.seconds == 5
        arm = FiveSecondPandaStick(env.unwrapped) if short else PandaStick(env.unwrapped)
        controller_type = FiveSecondFeedbackPushT if short else FeedbackPushT
        for i in range(args.per_quadrant):
            for q in (1, 2, 3, 4):
                seed = args.seed + 10000*q + i
                archive = args.out / f"q{q}-batch-{i:04}.npz"
                if seed in recorded and archive.is_file():
                    continue
                row, arrays = episode(env, arm, q, seed, args.rgb, controller_type)
                save_episode(archive, arrays)
                recorded[seed] = row
                rows = list(recorded.values())
                summary.update(trials=rows, episodes=len(rows), reached=sum(r["reached"] for r in rows),
                               finished=sum(r["finished"] for r in rows))
                save_summary(path, summary)
                print(json.dumps(row), flush=True)
    finally:
        env.close()
    n = summary["episodes"]
    print(f"Reached {summary['reached']}/{n}, finished {summary['finished']}/{n}", flush=True)


if __name__ == "__main__":
    main()

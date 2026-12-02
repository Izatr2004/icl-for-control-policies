"""CPU-physics lookahead for selecting OCBench-style Push-T contact plans."""
import argparse
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from mani_skill.utils.structs.pose import Pose

from scripted_push_t import CONTROLLER, HORIZON, HermiteScript, angle, yaw


def environment():
    return gym.make("PushTVarGoal-v1", num_envs=1, obs_mode="state",
                    sim_backend="physx_cpu", control_mode=CONTROLLER)


class FixedPlan(HermiteScript):
    def __init__(self, env, seed, template, entry, finish):
        super().__init__(env, seed, template.diversity)
        for field in ("push_height", "approach_height", "approach_side", "transit_speed", "contact_speed"):
            setattr(self, field, getattr(template, field))
        self.entry = entry
        self.finish = finish

    def set_plan(self, obj, goal, tcp):
        if self.replan.item():
            self.install_plan(tcp, self.entry, self.finish)


class Lookahead(HermiteScript):
    def __init__(self, env, shadow, seed, count, distinct_edges=False, recover=False):
        super().__init__(env, seed, .35)
        self.shadow = shadow
        self.seed = seed
        self.count = count
        self.distinct_edges = distinct_edges
        self.recover = recover
        self.remaining = HORIZON
        self.decisions = []

    def trial(self, state, goal, entry, finish, initial_obj):
        env = self.shadow.unwrapped
        # Reset the solver between candidates, then restore the exact dynamic state.
        self.shadow.reset(seed=self.seed, options={"goal_xy": goal[:, :2]})
        env.set_state_dict(state)
        env.world_to_goal_trans.copy_(env._goal_world_to_goal(goal[:, :2]))
        env.goal_tee.set_pose(Pose.create_from_pq(p=goal[:, :3], q=goal[:, 3:]))
        obs = env.get_obs()
        info = env.get_info()
        script = FixedPlan(env, self.seed, self, entry, finish)
        peak = float(env.pseudo_render_intersection().item())
        ever = bool(info["success"].item())
        hold_steps = 0
        for t in range(min(self.remaining, 45)):
            command = script.action(obs, info)
            obs, _, _, _, info = self.shadow.step(command)
            peak = max(peak, float(env.pseudo_render_intersection().item()))
            ever |= bool(info["success"].item())
            if self.recover:
                hold_steps += int(script.done.item())
                if (script.replan.item() and not ever) or hold_steps >= 7:
                    break
            elif script.replan.item() or (script.done.item() and t >= 3):
                break
        obj = obs[:, 24:31]
        overlap = float(env.pseudo_render_intersection().item())
        distance = float((obj[:, :2] - goal[:, :2]).norm())
        rotation = float(angle(yaw(goal) - yaw(obj)).abs())
        movement = float((obj[:, :2] - initial_obj[:, :2]).norm())
        end = bool(info["success"].item())
        # Overlap is zero far from the goal, so include pose error in the score.
        score = 3 * end + .8 * ever + overlap + .15 * peak - 5 * distance - .22 * rotation
        return dict(score=score, overlap=overlap, peak=peak, once=ever, end=end,
                    distance=distance, rotation=rotation, movement=movement, steps=t + 1)

    def action(self, obs, info):
        if self.recover and self.done.item() and not info["success"].item():
            self.done.fill_(False)
            self.replan.fill_(True)
        return super().action(obs, info)

    def set_plan(self, obj, goal, tcp):
        if not self.replan.item():
            return
        entry, finish = self.ranked_plans(obj, goal, tcp, self.count, self.distinct_edges)
        snapshot = self.env.get_state_dict()
        scores = [self.trial(snapshot, goal, entry[:, i], finish[:, i], obj)
                  for i in range(self.count)]
        choice = max(range(len(scores)), key=lambda index: scores[index]["score"])
        self.decisions.append(dict(start_step=HORIZON - self.remaining, chosen=choice, candidates=scores))
        self.install_plan(tcp, entry[:, choice], finish[:, choice])


@torch.inference_mode()
def run(args):
    if args.distinct_edges and args.candidates > 8:
        raise ValueError("At most eight distinct contact edges exist")
    reference = json.loads((args.reference / "summary.json").read_text())["batches"]
    args.out.mkdir(parents=True, exist_ok=True)
    env, shadow = environment(), environment()
    rows = []
    try:
        for q in args.quadrants:
            env.unwrapped.goal_quadrants = (q,)
            for i, row in enumerate([r for r in reference if r["quadrant"] == q][:args.per_quadrant]):
                seed = row["seed"]
                obs, info = env.reset(seed=seed)
                with np.load(args.reference / f"q{q}-batch-{i:03d}.npz") as data:
                    np.testing.assert_allclose(obs.numpy(), data["state"][:, 0], atol=1e-5, rtol=1e-5)
                planner = Lookahead(env.unwrapped, shadow, seed + 1, args.candidates, args.distinct_edges, args.recover)
                states, actions = [], []
                peak = 0.
                once = False
                for t in range(HORIZON):
                    planner.remaining = HORIZON - t
                    command = planner.action(obs, info)
                    states.append(obs.numpy().copy())
                    actions.append(command.numpy().copy())
                    obs, _, _, _, info = env.step(command)
                    once |= bool(info["success"].item())
                    peak = max(peak, float(env.unwrapped.pseudo_render_intersection().item()))
                end = bool(info["success"].item())
                result = dict(seed=seed, quadrant=q, once=once, end=end, peak_overlap=peak,
                              baseline_once=bool(row["once"]), baseline_end=bool(row["end"]),
                              baseline_peak_overlap=row["peak_overlap"], distinct_edges=args.distinct_edges, recover=args.recover, decisions=planner.decisions)
                rows.append(result)
                (args.out / "summary.json").write_text(json.dumps(rows, indent=2))
                np.savez_compressed(args.out / f"q{q}-batch-{i:03d}.npz",
                                    state=np.stack(states, axis=1), action=np.stack(actions, axis=1),
                                    success_once=[once], success_end=[end])
                print(json.dumps({k:v for k,v in result.items() if k!="decisions"}), flush=True)
    finally:
        shadow.close()
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--candidates", type=int, choices=range(1, 17), default=6)
    p.add_argument("--recover", action="store_true")
    p.add_argument("--distinct-edges", action="store_true")
    p.add_argument("--quadrants", nargs="+", type=int, default=(1, 2, 3, 4))
    p.add_argument("--per-quadrant", type=int, default=4)
    run(p.parse_args())

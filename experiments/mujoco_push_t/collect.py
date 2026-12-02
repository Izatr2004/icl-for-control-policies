"""Collect paired MuJoCo Push-T demonstrations from the OCBench oracle or PPO."""
import argparse
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
from ocbench.oracles.primitives.primitive import Primitive
from stable_baselines3 import PPO

from env import HORIZON, PushT, SHAPE, TARGET_YAW, footprint
from scripted import BOUNDARY, EDGES, NORMALS, FeedbackPushT as ScriptedPushT


class WaypointPushT(Primitive):
    """OCBench's native Hermite tracker with Push-T-specific contact choices."""
    def __init__(self, env, seed):
        super().__init__(env)
        self.rng = np.random.default_rng(seed)
        self._smooth_plan_stop_names = ("overhead", "lower", "finish")
        self.speed = self.rng.uniform(.53, .79)
        self.push_speed = self.rng.uniform(.27, .45)
        self.bend = self.rng.uniform(-.025, .025)
        self.height = self.rng.uniform(.019, .027)
        self.yaw = self.rng.uniform(-.25, .25)
        self.plans = 0
        self._done = True
        self.withdraw_position = None

    def contact(self):
        xy, theta = self._env.block_pose
        c, s = np.cos(theta), np.sin(theta)
        rotation = np.array([[c, -s], [s, c]])
        edge_fractions = np.linspace(.15, .85, 5)
        points = (BOUNDARY[:, None] + edge_fractions[None, :, None] * EDGES[:, None]).reshape(-1, 2)
        offsets = points @ rotation.T
        normals = np.repeat(NORMALS, len(edge_fractions), axis=0) @ rotation.T
        tangents = normals[:, [1, 0]] * [-1, 1]
        angles = np.deg2rad([-25, 0, 25])
        directions = normals[:, None] * np.cos(angles)[:, None] + tangents[:, None] * np.sin(angles)[:, None]
        lengths = np.array([.015, .035, .065, .10, .145])
        touch = xy + offsets - .009 * normals
        entry = touch[:, None] - .022 * directions
        finish = touch[:, None, None] + directions[:, :, None] * lengths[None, None, :, None]

        # Approximate planar friction about the T's center of mass.
        center = np.array([0., (.12 * -.0375 + .09 * .0625) / .21]) @ rotation.T
        lever = offsets - center
        moment = lever[:, None, 0] * directions[:, :, 1] - lever[:, None, 1] * directions[:, :, 0]
        shift = .72 * (finish - touch[:, None, None])
        turn = moment[:, :, None] * lengths / .008
        remaining = self._env.goal_xy - xy - shift
        angle_error = TARGET_YAW - theta - turn
        angle_weight = .007 / (1 + 9 * np.linalg.norm(self._env.goal_xy - xy))
        score = (remaining**2).sum(-1) + angle_weight * np.arctan2(np.sin(angle_error), np.cos(angle_error))**2
        score += .012 * np.linalg.norm(entry - self._env.tip[:2], axis=-1)[:, :, None]
        valid_entry = ((entry >= [.19, -.38]) & (entry <= [.68, .38])).all(-1)
        valid_finish = ((finish >= [.19, -.38]) & (finish <= [.68, .38])).all(-1)
        score += ~(valid_entry[:, :, None] & valid_finish)
        score += self.rng.uniform(0, .0002, score.shape)
        if np.linalg.norm(self._env.goal_xy - xy) < .11:
            # Rank near-goal strokes by predicted footprint overlap, without stepping MuJoCo.
            shortlist = np.argpartition(score.ravel(), 23)[:24]
            best_score = float("inf")
            best = None
            for i, j, k in zip(*np.unravel_index(shortlist, score.shape)):
                predicted = footprint(xy + shift[i, j, k], theta + turn[i, j, k])
                overlap = self._env.goal_shape.intersection(predicted).area / SHAPE.area
                candidate = 1 - overlap + 15 * score[i, j, k]
                if candidate < best_score:
                    best_score = candidate
                    best = (i, j, k)
        else:
            best = np.unravel_index(score.argmin(), score.shape)
        self.predicted_motion = np.r_[shift[best], turn[best]]
        return entry[best[:2]], touch[best[0]], finish[best]

    def new_plan(self, info):
        tip = self._env.tip
        entry, touch, finish = self.contact()
        transit = entry-tip[:2]
        side = np.array([-transit[1],transit[0]]) / max(np.linalg.norm(transit),1e-6)
        mid = tip[:2]+.5*transit+self.bend*side
        points = dict(start=tip, lift=[*tip[:2],.068], curve=[*mid,.073],
                      overhead=[*entry,.068], lower=[*entry,self.height],
                      preload=[*touch,self.height], finish=[*finish,self.height],
                      settle=[*finish,self.height])
        poses = {key:self.to_pose(np.asarray(value),self.yaw) for key,value in points.items()}
        times = {"start":0.}
        for prev,key in zip(points,list(points)[1:]):
            speed = self.push_speed if key in {"preload","finish"} else self.speed
            times[key] = times[prev]+max(.04, 1.5*np.linalg.norm(np.asarray(points[key])-points[prev])/speed)
        self.reset_plan(info,times,poses,dict.fromkeys(points,.80))
        self._gates = [self.gate(times[k],poses[k],.018) for k in ("overhead","lower")]
        # Let the stick catch up before lifting for the next stroke.
        self._gates.append(self.gate(times["finish"], poses["finish"], .006))
        self.started = self._env.data.time
        self.deadline = self.started+times["settle"]+.28
        self.stroke_waypoints = np.array([entry, touch, finish])
        self.push_direction = (finish - touch) / np.linalg.norm(finish - touch)
        self.plans += 1

    def act(self, obs, info):
        if info["success"]:
            if self.withdraw_position is None:
                self.withdraw_position = self._env.tip.copy()
                self.withdraw_position[2] = max(self.withdraw_position[2], .068)
                if self.plans:
                    self.withdraw_position[:2] -= .025 * self.push_direction
            return self._env.joint_position_action(self.withdraw_position, self.yaw, .8)
        if self.withdraw_position is not None or self._done or self._env.data.time >= self.deadline:
            self.withdraw_position = None
            self.new_plan(info)
        return self.select_action(obs,info)


def collect(args):
    actor = PPO.load(args.checkpoint, device="cpu") if args.checkpoint else None
    controller = ScriptedPushT if args.controller == "feedback" else WaypointPushT
    camera_actor = actor is not None and isinstance(actor.observation_space, gym.spaces.Dict)
    env = PushT(horizon=args.horizon, modality="camera" if camera_actor else "state")
    args.out.mkdir(parents=True,exist_ok=True)
    rows=[]
    try:
        for quadrant in args.quadrants:
            env.quadrants=(quadrant,)
            for index in range(args.episodes):
                seed=args.seed+10000*quadrant+index
                obs,info=env.reset(seed=seed)
                oracle=controller(env,seed+1) if actor is None else None
                record={key:[] for key in ("state","proprio","action","overlap")}
                if args.rgb:
                    record["rgb"]=[]
                trace = None
                if args.trace:
                    xy, yaw = env.block_pose
                    trace = [dict(plan=0, tip=env.tip.tolist(), block=[*xy, yaw], contacts=[],
                                  waypoints=None, prediction=None, withdrawing=False)]
                    stick = next(i for i in range(env.model.ngeom)
                                 if env.model.geom(i).name.endswith("push_t_stick"))
                    block = {env.model.geom(f"t_part_{i}").id for i in range(2)}
                goal=env.goal_obs()
                done=False
                while not done:
                    action=oracle.act(obs,env.get_reset_info()) if oracle else actor.predict(obs,deterministic=True)[0]
                    action=np.clip(action,-1,1).astype(np.float32)
                    record["state"].append(env.state())
                    record["proprio"].append(env.proprio())
                    record["action"].append(action)
                    if args.rgb:
                        record["rgb"].append(obs["rgb"] if camera_actor else env.camera())
                    obs,_,terminal,truncated,info=env.step(action)
                    record["overlap"].append(info["overlap"])
                    if trace is not None:
                        contacts = [c.pos.copy().tolist() for c in env.data.contact
                                    if stick in c.geom and any(g in block for g in c.geom)]
                        xy, yaw = env.block_pose
                        trace.append(dict(plan=oracle.plans, phase=getattr(oracle, "stage", None), tip=env.tip.tolist(),
                                          block=[*xy, yaw], contacts=contacts,
                                          waypoints=oracle.stroke_waypoints.tolist() if oracle.plans else None,
                                          prediction=oracle.predicted_motion.tolist() if oracle.plans else None,
                                          withdrawing=oracle.withdraw_position is not None))

                    done=terminal or truncated
                row=dict(quadrant=quadrant,seed=seed,success_end=bool(info["success"]),
                         success_once=bool(max(record["overlap"])>=.90),peak_overlap=max(record["overlap"]),
                         goal_xy=env.goal_xy.tolist(),steps=len(record["action"]),plans=oracle.plans if oracle else None)
                np.savez_compressed(args.out/f"q{quadrant}-{index:05}.npz",**record,goal=goal,
                                    success_end=row["success_end"],success_once=row["success_once"])
                if trace is not None:
                    (args.out/f"q{quadrant}-{index:05}.trace.json").write_text(json.dumps(trace))
                rows.append(row)
                print(json.dumps(row),flush=True)
    finally:
        env.close()
    (args.out/"manifest.json").write_text(json.dumps({"source":"ppo" if actor else "scripted_ocbench",
        "controller": None if actor else args.controller, "horizon_steps": args.horizon,
        "control_timestep_seconds": env.control_timestep(),
        "checkpoint":str(args.checkpoint) if actor else None,"paired_rgb":args.rgb,"episodes":rows},indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("--checkpoint",type=Path,help="State or camera PPO checkpoint. Omit for the independent script.")
    p.add_argument("--controller", choices=("feedback", "waypoint"), default="feedback",
                   help="Scripted teacher. Use waypoint to reproduce the earlier baseline.")
    p.add_argument("--episodes",type=int,default=4,help="Episodes per quadrant")
    p.add_argument("--seed",type=int,default=1001)
    p.add_argument("--quadrants",type=int,nargs="+",choices=(1,2,3,4),default=(1,2,3,4))
    p.add_argument("--horizon", type=int, default=HORIZON, help="Control steps per episode at 50 Hz (default: %(default)s).")
    p.add_argument("--rgb",action="store_true")
    p.add_argument("--trace", action="store_true", help="Save per-step planned and measured scripted strokes.")
    args = p.parse_args()
    if args.trace and args.checkpoint:
        p.error("--trace is available for the scripted teacher")
    collect(args)

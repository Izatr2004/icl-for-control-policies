"""Batched GPU physics for the ManiSkill-matched state teacher; resumes an SB3 checkpoint."""
import argparse
import json
import time
from pathlib import Path

import mujoco
import mujoco_warp as mjw
import numpy as np
import shapely
import warp as wp
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecEnv

from env import SHAPE, TARGET_YAW
from maniskill_port import BATCH, UPDATES, StatePushT, select

RING = np.asarray(SHAPE.exterior.coords)


def polygons(xy, angle):
    c, s = np.broadcast_arrays(np.cos(angle), np.sin(angle))
    x, y = RING.T
    return shapely.polygons(np.stack((xy[:, 0, None] + c[:, None]*x - s[:, None]*y,
                                      xy[:, 1, None] + s[:, None]*x + c[:, None]*y), axis=-1))


class WarpPushT(VecEnv):
    def __init__(self, n=256):
        wp.set_device("cuda:0")
        self.cpu = StatePushT(training=True)
        self.cpu.reset(seed=21)
        self.m = mjw.put_model(self.cpu.model)
        self.m.opt.ls_iterations = 128
        self.d = mjw.put_data(self.cpu.model, self.cpu.data, nworld=n, nconmax=128, njmax=512)
        self.device = wp.get_device()
        self.render_mode = None
        super().__init__(n, self.cpu.observation_space, self.cpu.action_space)
        self.t = np.zeros(n, dtype=int)
        self.xy = np.empty((n, 2))
        self.rng = [np.random.default_rng() for _ in range(n)]
        self.q = self.d.qpos.numpy()
        self.ctrl = self.d.ctrl.numpy()
        self.mask = wp.zeros(n, dtype=wp.bool)
        self.arm = self.cpu._arm_joint_ids
        self.act = self.cpu._arm_actuator_ids
        self.block_address = self.cpu.model.joint("push_t_joint").qposadr.item()
        with wp.ScopedCapture() as physics:
            for _ in range(self.cpu._n_steps):
                mjw.step(self.m, self.d)
        self.physics = physics.graph
        with wp.ScopedCapture() as reset:
            mjw.reset_data(self.m, self.d, self.mask)
        self.reset_graph = reset.graph

    def reset_slots(self, done, obs):
        self.mask.assign(done)
        wp.capture_launch(self.reset_graph)
        for i in np.flatnonzero(done):
            self.cpu._np_random = self.rng[i]
            obs[i], _ = self.cpu.reset()
            self.q[i] = self.cpu.data.qpos
            self.xy[i] = self.cpu.goal_xy
            self.ctrl[i] = self.cpu.data.ctrl
        self.t[done] = 0
        self.d.qpos.assign(self.q)
        self.d.ctrl.assign(self.ctrl)
        # Only the goal body is mocap-controlled in this model.
        pos = np.column_stack((self.xy, np.full(self.num_envs, .001)))
        quat = np.tile(self.cpu.data.mocap_quat[self.cpu.goal_mocap], (self.num_envs, 1))
        self.d.mocap_pos.assign(pos[:, None, :].astype(np.float32))
        self.d.mocap_quat.assign(quat[:, None, :].astype(np.float32))
        self.goal_shapes = polygons(self.xy, np.full(self.num_envs, TARGET_YAW))

    def reset(self):
        obs = np.empty((self.num_envs, 29), dtype=np.float32)
        self.rng = [np.random.default_rng(seed) for seed in self._seeds]
        self._reset_seeds()
        self.reset_slots(np.ones(self.num_envs, dtype=bool), obs)
        return obs

    def step_async(self, actions):
        bounds = self.cpu.model.actuator_ctrlrange[self.act]
        self.ctrl[:, self.act] = np.clip(self.q[:, self.arm]+.1*np.clip(actions,-1,1), *bounds.T)
        self.d.ctrl.assign(self.ctrl)
        wp.capture_launch(self.physics)

    def step_wait(self):
        self.q = self.d.qpos.numpy()
        if not np.isfinite(self.q).all():
            raise RuntimeError("Nonfinite GPU physics state")
        overflow = self.d.overflow.numpy()
        if overflow.any():
            raise RuntimeError(f"GPU solver overflow flags {np.unique(overflow[overflow != 0])}")
        tip_id = self.cpu._pinch_site_id
        tip = self.d.site_xpos.numpy()[:, tip_id]
        mats = self.d.site_xmat.numpy()[:, tip_id].reshape(-1,9).astype(np.float64)
        quats = np.empty((self.num_envs, 4))
        for quat, mat in zip(quats, mats):
            mujoco.mju_mat2Quat(quat, mat)
        block = self.q[:, self.block_address:self.block_address+7]
        obs = np.column_stack((self.q[:,self.arm], self.d.qvel.numpy()[:,self.arm], tip, quats,
                               self.xy, np.full(self.num_envs,.001), block)).astype(np.float32)
        w,x,y,z = block[:,3:].astype(float).T
        yaw = np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z))
        location = block[:,:2]
        shape = polygons(location, yaw)
        overlap = shapely.area(shapely.intersection(shape,self.goal_shapes))/SHAPE.area
        success = overlap >= .90
        distance = np.linalg.norm(location-self.xy,axis=1)
        reach = np.linalg.norm(tip-block[:,:3],axis=1)
        reward = (.5*((1+np.cos(yaw-TARGET_YAW))/2)**2 + .5*(1-np.tanh(5*distance))**2
                  + np.sqrt(1-np.tanh(5*reach))/20)/3
        reward[success] = 1
        self.t += 1
        done = self.t >= self.cpu.horizon
        infos = [dict(success=bool(s), overlap=float(o)) for s,o in zip(success,overlap)]
        if done.any():
            for i in np.flatnonzero(done):
                infos[i].update({"terminal_observation": obs[i].copy(), "TimeLimit.truncated": True})
            self.reset_slots(done, obs)
        return obs, reward.astype(np.float32), done, infos

    def close(self):
        self.cpu.close()

    def get_attr(self, attr_name, indices=None):
        return [getattr(self.cpu,attr_name,None) for _ in self._get_indices(indices)]

    def set_attr(self, attr_name, value, indices=None):
        raise NotImplementedError("Use the CPU evaluator for quadrant selection")

    def env_method(self, method_name, *args, indices=None, **kwargs):
        raise NotImplementedError(method_name)

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False for _ in self._get_indices(indices)]


def run(args):
    env = WarpPushT()
    try:
        if args.command == "probe":
            env.seed(21)
            obs=env.reset()
            ref=StatePushT(training=True)
            initial,_=ref.reset(seed=21)
            assert np.allclose(initial,obs[0],atol=1e-5)
            reference, reward, _, _, _=ref.step(np.zeros(6))
            new,r,_,_=env.step(np.zeros((256,6)))
            print("First-step position error (m)",np.linalg.norm(new[0,12:15]-reference[12:15]),
                  "reward error", abs(r[0]-reward), flush=True)
            if np.linalg.norm(new[0,12:15]-reference[12:15])>.015 or abs(r[0]-reward)>.02:
                raise RuntimeError("First-step CPU/GPU parity failed")
            ref.close()
            start=time.perf_counter()
            rng=np.random.default_rng(21)
            for _ in range(110): env.step(rng.uniform(-1,1,(256,6)))
            print("Random-action transitions/s",round(110*256/(time.perf_counter()-start)),flush=True)
            return
        latest=args.out/"latest.zip"
        model=PPO.load(latest if latest.exists() else args.checkpoint, env=env, device="cuda:0")
        start_step=model.num_timesteps
        targets=sorted(set([start_step//BATCH+1,*range(1,UPDATES,25),UPDATES]))
        for update in targets:
            remaining=update*BATCH-model.num_timesteps
            if remaining<=0 or update>UPDATES: continue
            start=time.perf_counter()
            model.learn(remaining,reset_num_timesteps=False)
            path=args.out/f"update-{update:04}.zip"
            model.save(args.out/"pending.zip")
            (args.out/"pending.zip").replace(path)
            link=args.out/"latest-new"
            link.unlink(missing_ok=True)
            link.symlink_to(path.name)
            link.replace(latest)
            print("GPU training",json.dumps(dict(steps=model.num_timesteps,
                  transitions_per_sec=round(remaining/(time.perf_counter()-start)))),flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("probe","train","select"))
    p.add_argument("out",type=Path)
    p.add_argument("--checkpoint",type=Path)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    if args.command=="select":
        select(args.out)
    else:
        run(args)

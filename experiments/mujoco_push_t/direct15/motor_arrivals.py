"""A bounded reset reservoir populated only by a training policy's own rollouts."""
import mujoco
import numpy as np

from env import CENTER, TARGET_YAW, footprint


STATE = mujoco.mjtState.mjSTATE_INTEGRATION


def quadrant(xy):
    x, y = xy-CENTER
    return (1 if x>=0 else 2) if y>=0 else (4 if x>=0 else 3)


class MotorArrivals:
    def __init__(self, seed, capacity=12):
        self.capacity = capacity
        self.rng = np.random.default_rng(seed)
        self.buckets = {}
        self.visits = {}

    def record(self, world, band):
        key = (quadrant(world.goal_xy), band)
        store = self.buckets.setdefault(key, [])
        count = self.visits.get(key, 0)+1
        self.visits[key] = count
        slot = len(store) if len(store)<self.capacity else int(self.rng.integers(count))
        if slot >= self.capacity:
            return
        state = np.empty(mujoco.mj_stateSize(world.model, STATE))
        mujoco.mj_getState(world.model,world.data,state,STATE)
        snapshot = (world.goal_xy.copy(), state)
        if slot == len(store):
            store.append(snapshot)
        else:
            store[slot] = snapshot

    def restore(self, task):
        """Choose a previous arrival in the reset's quadrant and start a fresh 15-second clock."""
        world = task.unwrapped
        q = quadrant(world.goal_xy)
        available = [k for k in ("near-goal","on-goal") if (q,k) in self.buckets]
        if not available:
            return None
        band = available[int(world.np_random.integers(len(available)))]
        bucket = self.buckets[q,band]
        goal,state = bucket[int(world.np_random.integers(len(bucket)))]
        world.goal_xy = goal.copy()
        world.goal_shape = footprint(goal,TARGET_YAW)
        mujoco.mj_setState(world.model,world.data,state,STATE)
        world.data.time = 0.
        mujoco.mj_forward(world.model,world.data)
        world._elapsed_steps = 0
        world.post_step()
        task.start = world.block_pose[0].copy()
        return band

"""Check native rollout parity and the motor action likelihood used in PPO updates."""
from types import SimpleNamespace

import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3.common.vec_env import DummyVecEnv

from delta_control import DeltaXY
from direct_task import rotated
from env import TARGET_YAW, maniskill_pose_reward
from motor_arrivals import MotorArrivals
from motor_ppo import (GAMMA, MOTOR_HORIZON, QUALITY_AT_DEADLINE, QUALITY_PER_TICK, QUALITY_WEIGHTS,
                       MotorPPOEnv, condition_xy_on_lift, placement_potentials,
                       restart_lift, transfer_actor)
from motor_starts import MotorStarts, NATIVE
from ppo_goal_region import GoalRegionBuffer
from train_motor_ppo import make_model


def check_geometry():
    center = np.array([.44, 0.])
    shift = rotated(np.array([.12,0.]), TARGET_YAW)
    world = SimpleNamespace(block_pose=(center, TARGET_YAW), goal_xy=center+shift, overlap=0.)
    def at(px):
        world.tip = np.r_[center+rotated(np.array([px,-.0375]), TARGET_YAW), .018]
        return placement_potentials(world)
    assert at(-.108)[0] < at(.108)[0]
    previous = at(-.108)[1]
    world.block_pose = (center+shift,TARGET_YAW)
    world.overlap = 1.
    assert placement_potentials(world)[1] > previous


def check_native():
    shaped, native = MotorPPOEnv("state", True), DeltaXY("state")
    rng = np.random.default_rng(81)
    try:
        for index,seed in enumerate((701,810,920,1004)):
            settled = index != 0
            moved_credit = index >= 2
            shaped.use_settled_reward(settled, moved_credit)
            discounted_shaping = discounted_quality = original_quality = quality = 0.
            obs,_ = shaped.reset(seed=seed)
            reference,_ = native.reset(seed=seed)
            assert np.array_equal(obs["state"],reference) and not obs["last_action"].any()
            for tick in range(150):
                action = rng.uniform(-1,1,3).astype(np.float32)
                action[2] = 1. if action[2]>0. else -1.
                obs,r,term,trunc,info = shaped.step(action)
                reference,_,nt,nu,ni = native.step(action)
                assert (term,trunc) == (nt,nu) == (tick==149,False)
                assert np.array_equal(obs["state"],reference) and np.array_equal(obs["last_action"],action)
                assert np.isfinite(r) and all(info[k]==ni[k] for k in ("contact","overlap","peak","success"))
                if shaped.settled:
                    discounted_shaping += GAMMA**tick*info["ppo_shaping_reward"]
                    assert np.isclose(r,info["ppo_task_reward"] + info["ppo_shaping_reward"])
                    quality += info["ppo_quality_change"]
                    original_quality += GAMMA**tick*(QUALITY_PER_TICK + QUALITY_AT_DEADLINE*term)*quality
                    discounted_quality += GAMMA**tick*info["ppo_quality_reward"]
            assert abs(discounted_shaping)<1e-8
            assert abs(original_quality-discounted_quality)<1e-8
    finally:
        shaped.close()
        native.close()


def check_curriculum():
    rng = np.random.default_rng(422)
    for level, reference_stage in ((0, "aligned"), (NATIVE, "full")):
        env = DeltaXY("state", reset_task=MotorStarts("state", level, mix=level==NATIVE, fast_ticks=True))
        reference = DeltaXY("state", reference_stage)
        try:
            obs, _ = env.reset(seed=71)
            other, _ = reference.reset(seed=71)
            assert np.allclose(obs, other, atol=1e-7, rtol=0)
            for tick in range(150):
                command = rng.uniform(-1,1,3).astype(np.float32)
                obs, reward, term, trunc, info = env.step(command)
                other, r, t, u, original = reference.step(command)
                assert (term,trunc)==(t,u)==(tick==149,False)
                assert np.allclose(obs, other, atol=1e-7, rtol=0) and abs(r-reward)<1e-8
                assert info["reset_level"]==level and info["success"]==original["success"]
        finally:
            env.close()
            reference.close()


def check_arrival_reset():
    bank = MotorArrivals(91, capacity=2)
    task = MotorStarts("state", 0, mix=False)
    env = DeltaXY("state", reset_task=task)
    try:
        world = env.unwrapped
        world.quadrants = (2,)
        env.reset(seed=44)
        for _ in range(4):
            env.step(np.array([.4,.4,-1.]))
        expected = [a.copy() for a in (world.data.qpos, world.data.qvel, world.data.ctrl, world.goal_xy)]
        bank.record(world,"near-goal")
        env.reset(seed=45)
        assert not np.array_equal(world.data.qpos, expected[0])
        assert bank.restore(task)=="near-goal"
        for actual, old in zip((world.data.qpos,world.data.qvel,world.data.ctrl,world.goal_xy),expected):
            assert np.array_equal(actual, old)
        for tick in range(150):
            _,_,term,trunc,_=env.step(np.zeros(3))
            assert (term,trunc)==(tick==149,False)
        native = MotorStarts("state", NATIVE, True)
        try:
            native.arrivals = bank
            native.practice_arrivals = True
            native.unwrapped.quadrants = (2,)
            native.reset(seed=42)
            assert native.arrival_band is None
        finally:
            native.close()
    finally:
        env.close()


def check_reference_reward():
    from one_push import straight_push
    previous, updated = [MotorPPOEnv("state",True,reset_task=MotorStarts("state",0,False)) for _ in range(2)]
    try:
        updated.use_reference_reward(True)
        for env in (previous,updated):
            env.use_settled_reward(True,True)
            env.reset(seed=37112)
        initial = maniskill_pose_reward(previous.unwrapped)
        successes = 0
        for tick in range(150):
            command = previous.env.action_from_absolute(straight_push(previous))
            a, old, t, u, info = previous.step(command)
            b, new, term, trunc, measured = updated.step(command)
            assert (t,u)==(term,trunc)==(tick==149,False)
            assert np.array_equal(a["state"],b["state"]) and info["overlap"]==measured["overlap"]
            world = previous.unwrapped
            xy,yaw = world.block_pose
            distance = np.linalg.norm(xy-world.goal_xy)
            reach = np.linalg.norm(world.tip-world.data.joint("push_t_joint").qpos[:3])
            reference = (0.5*((1+np.cos(yaw-TARGET_YAW))/2)**2 + 0.5*(1-np.tanh(5*distance))**2
                         + np.sqrt(1-np.tanh(5*reach))/20)/3
            if info["success"]:
                successes += 1
                reference = 1.
            assert abs(measured["maniskill_pose_reward"]-reference)<1e-14
            assert abs(new-old-(reference-initial))<1e-12
        assert 0<successes<150
    finally:
        previous.close()
        updated.close()


def check_placement_credit():
    # A T that gets closer, sits still, then moves away at the deadline.
    changes = np.zeros(MOTOR_HORIZON)
    changes[[8, 61, -1]] = [2., 1., -1.7]
    quality = np.cumsum(changes)
    conventional = QUALITY_PER_TICK*quality
    conventional[-1] += QUALITY_AT_DEADLINE*quality[-1]
    immediate = QUALITY_WEIGHTS*changes
    discounts = GAMMA**np.arange(MOTOR_HORIZON)
    assert abs(discounts@(conventional-immediate)) < 1e-10
    assert conventional[-1]>0 and immediate[-1]<0


def check_policy():
    env = DummyVecEnv([lambda: MotorPPOEnv("state", True)])
    try:
        parent = make_model("state",env)
        child = transfer_actor(parent,make_model("state",env,True))
        obs = parent.policy.obs_to_tensor(env.reset())[0]
        batch = {k:v.expand(128,*v.shape[1:]) for k,v in obs.items()}
        actions,values,rollout_logp = parent.policy(batch)
        assert (actions[:,:2].abs()<=1.).all() and set(actions[:,2].tolist())=={-1.,1.}
        for model in (parent,child):
            value,update_logp,entropy = model.policy.evaluate_actions(batch,actions)
            assert torch.allclose(values.flatten(),value.flatten()) and torch.allclose(rollout_logp,update_logp)
            assert torch.isfinite(entropy).all()
        # A successful update must be able to move the new, initially zero vector head.
        child.learn(2400)
        assert torch.count_nonzero(child.policy.action_net.coefficients.weight).item()>0
        contact = restart_lift(child,make_model("state",env,True,True))
        tap = {k:v.clone() for k,v in obs.items()}
        tap["last_action"][:,2]=1.
        props = contact.policy.get_distribution(tap)
        issued = props.mode().detach().clone()
        assert torch.allclose(props.lift.probs,torch.full_like(props.lift.probs,1/3))
        tap["last_action"][:,2]=-1.
        assert torch.equal(issued,contact.policy.get_distribution(tap).mode())
        joint = condition_xy_on_lift(contact,make_model("state",env,True,True,True))
        actions,values,old_logp = contact.policy(batch)
        new_values,new_logp,_ = joint.policy.evaluate_actions(batch,actions)
        assert torch.equal(values,new_values) and torch.allclose(old_logp,new_logp)
        with torch.no_grad():
            joint.policy.action_net.conditional.bias.copy_(torch.tensor([.4,-.5,-.2,.3,.35,-.1]))
        dist = joint.policy.get_distribution(batch)
        actions = dist.sample()
        for sign,branch in ((-1.,dist.xy),(1.,dist.raised_xy)):
            mask = actions[:,2]==sign
            assert mask.any()
            truth = branch.log_prob(actions[:,:2])+dist.lift.log_prob((actions[:,2:3]+1.)/2.).flatten()
            assert torch.allclose(dist.log_prob(actions)[mask],truth[mask])
        assert torch.isfinite(dist.entropy()).all()
    finally:
        env.close()


def check_goal_rows():
    observations = spaces.Dict({"id":spaces.Box(-np.inf,np.inf,(1,),np.float32)})
    buffer = GoalRegionBuffer(100,observations,spaces.Box(-1.,1.,(3,),np.float32),n_envs=2)
    for t in range(100):
        ids = np.array([t,t+100],np.float32)
        buffer.reached_overlap[t]=[.9 if t in (4,8) else 0.,.51 if t==11 else 0.]
        buffer.add({"id":ids[:,None]},np.zeros((2,3),np.float32),np.zeros(2),
                   np.zeros(2),torch.zeros(2),torch.tensor(ids))
    buffer.compute_returns_and_advantage(torch.zeros(2),np.ones(2))
    batches = list(buffer.get(40))
    ids = torch.cat([b.observations["id"].flatten() for b in batches]).numpy().astype(int)
    likelihood = torch.cat([b.old_log_prob for b in batches]).numpy()
    counts = np.bincount(ids,minlength=200)
    assert len(ids)==225 and np.array_equal(ids,likelihood) and (counts>=1).all()
    assert set(np.flatnonzero(counts>1)) <= {4,8,111}


if __name__=="__main__":
    torch.set_num_threads(1)
    check_geometry()
    check_native()
    check_curriculum()
    check_arrival_reset()
    check_reference_reward()
    check_placement_credit()
    check_goal_rows()
    check_policy()
    print("Passed native rollout parity, scalar reward geometry, and on-policy action likelihood checks.")

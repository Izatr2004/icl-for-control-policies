"""Run the unmodified scripted decisions with fresh GPU PhysX feedback every tick."""
import argparse
import numpy as np
from scipy.spatial.transform import Rotation
import torch
from collect import headless_env, read_rows, restore, sim_env
from ocbench_script import ORIGIN_SHIFT, FiveSecondFeedbackPushT, FiveSecondPandaStick, PlannerView
from protocol import EPISODES, STEPS, groups, write_json, write_npz
from repair_eval import Cohort
from repair_schedule import REPAIR


class ScriptBatch:
    def __init__(self, base, arm, states, seeds):
        self.views = [PlannerView(base, state) for state in states]
        self.drivers = [FiveSecondFeedbackPushT(view, int(seed)+1) for view,seed in zip(self.views,seeds)]
        self.arm = arm

    def act(self, t, states, overlaps):
        rotations = Rotation.from_quat(states[:,[18,19,20,17]]).as_matrix()
        commands = []
        for view,driver,s,overlap,rot in zip(self.views,self.drivers,states,overlaps,rotations):
            view.observe(s, float(overlap))
            target = driver.waypoint({"time":[t/20.], "success":bool(overlap >= .9)})
            commands.append(self.arm.action(s, target-ORIGIN_SHIFT, rotation=rot))
        return np.stack(commands)


@torch.inference_mode()
def record(env,arm,rows,xy,seeds):
    """Record one 300-step batch from native resets, taking a fresh script action each tick."""
    states,_ = restore(env,{k:np.concatenate([r[k] for r in rows]) for k in rows[0]},xy)
    overlap = env.unwrapped.pseudo_render_intersection()
    batch = ScriptBatch(env.unwrapped,arm,states.cpu().numpy(),seeds)
    observations,actions,overlaps = [],[],[]
    for t in range(STEPS):
        observations.append(states.cpu().numpy().copy())
        actions.append(batch.act(t,observations[-1],overlap.cpu().numpy()))
        states,_,_,truncated,info = env.step(torch.from_numpy(actions[-1]).cuda())
        overlap = env.unwrapped.pseudo_render_intersection()
        overlaps.append(overlap.cpu().numpy().copy())
    assert truncated.all() and torch.equal(overlap>=.9,info["success"])
    x,a,o = (np.stack(buf,axis=1) for buf in (observations,actions,overlaps))
    return x,a,o,states.cpu().numpy()


@torch.inference_mode()
def check():
    cohort = Cohort("val")
    env = sim_env(cohort.n, "script")
    kinematics = None
    try:
        kinematics = headless_env()
        arm = FiveSecondPandaStick(kinematics.unwrapped)
        cpu, _ = kinematics.reset(seed=int(cohort.seeds[0]), options={"goal_xy":cohort.xy[0]})
        s = cpu[0].numpy()
        target = s[14:17]+np.array([.02,-.014,.005])
        parity = float(np.max(np.abs(arm.action(s,target)-arm.action(s,target,
            Rotation.from_quat(s[[18,19,20,17]]).as_matrix()))))
        if parity > 2e-5:
            raise ValueError(f"TCP rotation changes the reference action by {parity}")
        ob, reset_error = restore(env,cohort.rows,cohort.xy)
        overlap = env.unwrapped.pseudo_render_intersection()
        batch = ScriptBatch(env.unwrapped, arm, ob.cpu().numpy(), cohort.seeds)
        peak = overlap.clone()
        for t in range(STEPS):
            command = batch.act(t,ob.cpu().numpy(),overlap.cpu().numpy())
            ob,_,_,trunc,info = env.step(torch.from_numpy(command).cuda())
            overlap = env.unwrapped.pseudo_render_intersection()
            peak = torch.maximum(peak,overlap)
            if (t+1)%50 == 0:
                print(t+1,int((overlap>=.9).sum()),flush=True)
        assert trunc.all() and torch.equal(overlap>=.9,info["success"])
        dest = REPAIR/"gpu-feedback"
        write_npz(dest/"validation.npz",query_seed=cohort.seeds,peak=peak.cpu().numpy(),
                  overlap=overlap.cpu().numpy(),finish_cm=((ob[:,24:26]-ob[:,21:23]).norm(dim=-1)*100).cpu().numpy())
        write_json(dest/"validation.json",dict(starts=cohort.n,reached=int((peak>=.9).sum()),
                   finished=int((overlap>=.9).sum()),action_parity_max_abs=parity,
                   reset_max_abs_error=reset_error,sim_backend="physx_cuda",control="live script every tick"))
    finally:
        env.close()
        if kinematics is not None:
            kinematics.close()


def bank_path(group):
    return REPAIR/"gpu-feedback"/"data"/(group.key+".npz")


@torch.inference_mode()
def collect_training(shard):
    # Identical target, initial physical state and script RNG as each CPU training trace.
    gs = [g for g in groups() if g.split == "train" and g.index%3 == shard and not bank_path(g).exists()]
    if not gs:
        return
    env = sim_env(3*EPISODES,"script")
    cpu = None
    try:
        cpu = headless_env()
        arm = FiveSecondPandaStick(cpu.unwrapped)
        for offset in range(0,len(gs),3):
            selected = gs[offset:offset+3]
            slots = selected + [selected[-1]]*(3-len(selected))
            episodes = np.arange(EPISODES)
            rows = [read_rows(g,episodes) for g in slots]
            xy = np.repeat([g.xy for g in slots],EPISODES,axis=0)
            seeds = np.concatenate([g.seed+episodes for g in slots])
            x,a,o,final = record(env,arm,rows,xy,seeds)
            for j,g in enumerate(selected):
                ids = slice(j*EPISODES,(j+1)*EPISODES)
                write_npz(bank_path(g),obs=x[ids],action=a[ids],overlap=o[ids],seed=seeds[ids],
                          final_obs=final[ids],backend="physx_cuda")
                print(g.key,"teacher finishes",int((o[ids,-1]>=.9).sum()),flush=True)
    finally:
        env.close()
        if cpu is not None:
            cpu.close()


if __name__=="__main__":
    torch.set_num_threads(1)
    parser=argparse.ArgumentParser()
    parser.add_argument("--shard",type=int,choices=(0,1,2))
    args=parser.parse_args()
    if args.shard is None:
        check()
    else:
        collect_training(args.shard)

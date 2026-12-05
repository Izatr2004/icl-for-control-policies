"""Fine-tune the direct motor GPT on lift switches; select by unassisted rollouts."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

if len(sys.argv) > 1 and sys.argv[1] in ("dev","test"):
    from camera_runtime import use_collector_runtime
    use_collector_runtime()

import numpy as np
import torch
from torch.nn import functional as F

sys.path.append(str(Path(".local/mujoco-oc/venv/lib/python3.11/site-packages").resolve()))
from benchmark import write
from data import episode_seed, student_state
from delta_control import DeltaXY
from env import TARGET_YAW
from direct15.icl_student import FROZEN_SHA, OUT as PILOT, rows
from state_student import HISTORY, HORIZON, STATE_DIM, SUPPORT, load, sample_arrays, save, tensor, wrong_context


OUT = PILOT.parent / "transition-balanced"
MILESTONES = (400, 1000, 2000)


class Transitions:
    def __init__(self):
        self.states, self.actions, _ = sample_arrays(rows("train"))
        up = self.actions[..., 2] > 0
        previous = np.concatenate((up[:, :, :1], up[:, :, :-1]), axis=2)
        self.pools = [np.argwhere(mask) for mask in (previous & ~up, ~previous & up, ~previous & ~up, previous & up)]

    def batch(self, rng, count, supports):
        counts = rng.multinomial(count, [.24, .16, .31, .29])
        draw = np.concatenate([p[rng.integers(len(p), size=n)] for p, n in zip(self.pools, counts)])
        group, episode, tick = draw[rng.permutation(count)].T
        others = (episode[:, None] + np.array([1, 2])) % 3
        flip = rng.random(count) < .5
        others[flip] = others[flip, ::-1]
        def support(a):
            return a[group[:, None, None], others[:, :supports, None], SUPPORT].reshape(count, -1, a.shape[-1])
        past = tick[:, None] + np.arange(-HISTORY, 0)
        hs = self.states[group[:, None], episode[:, None], past.clip(0)]
        ha = self.actions[group[:, None], episode[:, None], past.clip(0)].copy()
        ha[past < 0] = 0
        ha[rng.random(count) < .55] = 0
        return (np.concatenate((support(self.states), hs), axis=1), np.concatenate((support(self.actions), ha), axis=1),
                self.states[group, episode, tick], self.actions[group, episode, tick])


def train(chunk, device):
    rng = np.random.default_rng(27481)
    torch.manual_seed(27481)
    model, base = load(PILOT / "step-1000.pt")
    if base["teacher_sha256"] != FROZEN_SHA:
        raise ValueError("Wrong teacher source")
    mean = base["mean"].to(device)
    scale = base["scale"].to(device)
    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4)
    resume = OUT / "resume.pt"
    step = 0
    if resume.is_file():
        saved = torch.load(resume, weights_only=False, map_location=device)
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["opt"])
        rng.bit_generator.state = saved["rng"]
        step = saved["step"]
    if step == MILESTONES[-1]:
        return
    data = Transitions()
    target = min(step + chunk, next(s for s in MILESTONES if s > step))
    for step in range(step + 1, target+1):
        k = int(rng.choice([0, 1, 2], p=[.1, .15, .75]))
        s,a,q,y = (tensor(x, device) for x in data.batch(rng, 48, k))
        out = model((s-mean)/scale, a, (q-mean)/scale)
        planar = F.mse_loss(out[:, :2], y[:, :2])
        lift = F.binary_cross_entropy_with_logits(out[:, 2], (y[:, 2]>0).float())
        loss = planar + lift
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
    weight = dict(model=model.state_dict(), mean=mean, scale=scale, config=base["config"],
                  teacher_sha256=FROZEN_SHA, step=step)
    save(resume, dict(**weight, opt=opt.state_dict(), rng=rng.bit_generator.state))
    if step in MILESTONES:
        save(OUT/f"step-{step}.pt", weight)
    write(OUT/"progress.json",dict(step=step,device=device,planar_loss=planar.item(),lift_loss=lift.item()))
    print("completed transition-balanced updates", step, flush=True)


def score_episode(env, row, actor, split, condition, *, reset_seed=None):
    q,i=int(row["quadrant"]),int(row["index"])
    seed=episode_seed(split,q,i,3) if reset_seed is None else reset_seed
    env.unwrapped.quadrants=(q,)
    env.reset(seed=seed, options={"goal_xy":row["goal_xy"]})
    start_xy,_=env.unwrapped.block_pose
    start_distance=float(np.linalg.norm(start_xy-row["goal_xy"]))
    touched=moved=False
    peak=0.
    low=0
    for t in range(HORIZON):
        action=actor(student_state(env.unwrapped))
        _,_,term,trunc,info=env.step(action)
        if bool(term or trunc)!=(t==HORIZON-1):
            raise RuntimeError("Wrong rollout horizon")
        low+=int(action[2]<=0.)
        touched|=bool(info["contact"])
        moved|=bool(info["displacement"]>.02)
        peak=max(float(info["peak"]),peak)
    final_xy,yaw=env.unwrapped.block_pose
    angle=float(abs(np.arctan2(np.sin(yaw-TARGET_YAW),np.cos(yaw-TARGET_YAW))))
    return dict(quadrant=q,index=i,seed=seed,condition=condition,low_ticks=low,contact=touched,
                moved=moved,peak=peak,reached=peak>=.9,finished=bool(info["success"]),final=float(info["overlap"]),
                initial_position_error_cm=100*start_distance,final_position_error_cm=float(100*np.linalg.norm(final_xy-row["goal_xy"])),
                final_yaw_error_deg=float(np.degrees(angle)))


def summarize(records):
    return dict(episodes=len(records), **{k:sum(r[k] for r in records) for k in ("contact","moved","reached","finished")},
                low_ticks=sum(r["low_ticks"] for r in records),mean_peak=float(np.mean([r["peak"] for r in records])))


class GPTActor:
    def __init__(self,model,ck,support,actions):
        self.model=model
        self.mean,self.scale=ck["mean"],ck["scale"]
        s=tensor(support.reshape(1,-1,STATE_DIM),"cpu")
        a=tensor(actions.reshape(1,-1,3),"cpu")
        self.cache=model.cache_context((s-self.mean)/self.scale,a)
        self.history=None
        self.previous=np.zeros((HISTORY,3),np.float32)

    @torch.inference_mode()
    def __call__(self,state):
        if self.history is None:
            self.history=np.repeat(state[None],HISTORY,axis=0)
        output=self.model.predict_query(self.cache,(tensor(self.history[None],"cpu")-self.mean)/self.scale,
            tensor(self.previous[None],"cpu"),(tensor(state[None],"cpu")-self.mean)/self.scale)[0].numpy()
        cmd=np.asarray([*output[:2].clip(-1,1),1. if output[2]>0 else -1.],np.float32)
        self.history=np.concatenate((self.history[1:],state[None]))
        self.previous[:-1]=self.previous[1:].copy()
        self.previous[-1]=cmd
        return cmd


@torch.inference_mode()
def evaluate(step,split="validation"):
    path=OUT/f"step-{step}.pt"
    model,ck=load(path)
    records=[]
    env=DeltaXY("state","full")
    items=rows(split)
    conditions=("correct",) if split=="validation" else ("correct","wrong","none")
    try:
        for row in items:
            for cond in conditions:
                src=wrong_context(items,row) if cond=="wrong" else row
                k=0 if cond=="none" else 2
                act=GPTActor(model,ck,src["state"][:k,SUPPORT],src["action"][:k,SUPPORT])
                records.append(score_episode(env,row,act,split,cond))
    finally:env.close()
    summary={c:summarize([r for r in records if r["condition"]==c]) for c in conditions}
    filename=f"development-{step}" if split=="validation" else split
    write(OUT/f"{filename}.json",dict(summary=summary["correct"] if split=="validation" else summary,rows=records,
                                     sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    print(step,split,summary,flush=True)


def test():
    candidates=[]
    for step in MILESTONES:
        report=json.loads((OUT/f"development-{step}.json").read_text())
        s=report["summary"]
        candidates.append(((s["finished"],s["reached"],s["mean_peak"],s["contact"],-step),step,report["sha256"]))
    _,step,sha=max(candidates)
    if hashlib.sha256((OUT/f"step-{step}.pt").read_bytes()).hexdigest()!=sha:raise ValueError("Checkpoint changed")
    write(OUT/"selection.json",dict(step=step,sha256=sha))
    for split in ("test-in","test-q4"):evaluate(step,split)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("train","dev","register","test"))
    p.add_argument("--chunk",type=int,default=150)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--step",type=int,choices=MILESTONES)
    args=p.parse_args()
    torch.set_num_threads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    if args.mode=="register":
        write(OUT/"protocol.json",dict(teacher=FROZEN_SHA, parent=hashlib.sha256((PILOT/"step-1000.pt").read_bytes()).hexdigest(),
            sample_probabilities=dict(descent=.24,ascent=.16,low=.31,high=.29),query_action_dropout=.55,
            snapshots=MILESTONES,validation="Original 12 starts; report physical contact, movement, reach and finish"))
    elif args.mode=="test":test()
    elif args.mode=="train":
        train(args.chunk,args.device)
    else:
        evaluate(args.step)

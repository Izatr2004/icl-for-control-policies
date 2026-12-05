"""Context-conditioned stroke distillation. The deployed student contains no teacher weights."""
import argparse
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import sys

if (__name__=='__main__' and len(sys.argv)>1 and sys.argv[1] in ('camera-ppo','camera-bc')
        and '--train-only' not in sys.argv):
    from camera_runtime import use_collector_runtime
    use_collector_runtime()

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import GPT2Config, GPT2Model

from data import HORIZON, ROOT, episode_seed, student_state
from state_student import CONDITIONS, SUPPORT, records, save, write, wrong_context


class StrokeStudent(nn.Module):
    """Read the prompt, estimate its goal and score the executor's eight stroke options."""
    def __init__(self):
        super().__init__()
        self.backbone = GPT2Model(GPT2Config(vocab_size=1, n_positions=128, n_embd=64, n_layer=2,
                                              n_head=4, n_inner=256, resid_pdrop=0, attn_pdrop=0,
                                              embd_pdrop=0, use_cache=False))
        self.obs = nn.Linear(9, 64)
        self.act = nn.Linear(3, 64)
        self.reliability = nn.Linear(64, 1)
        self.offset = nn.Linear(64, 2)
        self.prior = nn.Linear(64, 2)
        self.preference = nn.Linear(64, 8)
        for layer in (self.reliability, self.offset, self.preference):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        self.register_buffer("scale", torch.tensor([.2, .3, .10, .2, .3, 1., 1., .2, .3]))

    def forward(self, states, actions, initial):
        batch, k, ticks, _ = states.shape
        embedded = self.obs(states / self.scale)
        pairs = torch.stack((embedded, self.act(actions)), dim=-2).reshape(batch, -1, 64)
        tokens = torch.cat((pairs, self.obs(initial / self.scale)[:, None]), dim=1)
        h = self.backbone(inputs_embeds=tokens).last_hidden_state
        query = h[:, -1]
        if k:
            ends = h[:, 2*ticks-1:-1:2*ticks]
            attention = self.reliability(ends).softmax(dim=1)
            centers = (attention * states[:, :, -1, 3:5]).sum(dim=1)
            goal = centers + .012 * self.offset(query).tanh()
        else:
            goal = .18 * self.prior(query).tanh()
        return goal, self.preference(query)


def examples(rows, source, split):
    combined = []
    for item in rows:
        q, i = int(item["quadrant"]), int(item["index"])
        path = ROOT/("stroke-events" if source.startswith("camera") else "events")/source/split/f"q{q}-{i:03d}.npz"
        with np.load(path) as events:
            if (str(events["checkpoint_sha256"]) != str(item["checkpoint_sha256"]) or
                    not np.array_equal(events["seeds"], item["seeds"])):
                raise ValueError("Event labels do not match this demonstration group")
            combined.append(dict(state=item["state"], action=item["action"], finished=item["finished"],
                                 episode=events["episode"], features=events["options"], face=events["selected_face"]))
    return combined


def training_batch(items, rng, batch, k):
    state, action, initial, target, valid, options, face = [], [], [], [], [], [], []
    for n in rng.integers(len(items), size=batch):
        d = items[n]
        event = rng.integers(len(d["face"]))
        q = d["episode"][event]
        support = rng.permutation(np.flatnonzero(np.arange(3) != q))[:k]
        state.append(d["state"][support][:, SUPPORT])
        action.append(d["action"][support][:, SUPPORT])
        initial.append(d["state"][q, 0])
        # Training target comes from observed motion of a separate successful
        # demonstration. No true target metadata is used as a regression label.
        target.append(d["state"][q, -1, 3:5])
        valid.append(d["finished"][q])
        options.append(d["features"][event])
        face.append(d["face"][event])
    return [torch.from_numpy(np.stack(x)) for x in (state, action, initial, target, valid, options, face)]


def train(source, folder):
    rows = records(source, "train", data_folder=ROOT/"stroke-data" if source.startswith("camera") else None)
    items = examples(rows, source, "train")
    torch.manual_seed(2754)
    rng = np.random.default_rng(2754)
    model = StrokeStudent()
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4)
    for step in range(1, 801):
        k = int(rng.choice([0, 1, 2], p=[.12, .18, .70]))
        s, a, initial, target, valid, options, face = training_batch(items, rng, 24, k)
        goal, weights = model(s, a, initial)
        logits = (options * weights[:, None]).sum(dim=-1)
        goal_loss = F.smooth_l1_loss(goal[valid] / .015, target[valid] / .015) if valid.any() else goal.sum()*0.
        face_loss = F.cross_entropy(logits, face.long())
        loss = goal_loss + face_loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        if step % 200 == 0:
            save(folder / f"step-{step}.pt", dict(model=model.state_dict(), teacher=source, step=step,
                 teacher_sha256=str(rows[0]["checkpoint_sha256"])))
    write(folder / "trained.json", dict(teacher=source, training_goals=len(items), training_events=sum(
          len(d["face"]) for d in items), goal_labels="observed final T center of successful disjoint query episode",
          steps=800, query="initial physical tip and T pose", checkpoint_candidates=[200,400,600,800]))


@torch.inference_mode()
def rollout(env, model, row, support, split, condition, camera=False):
    from env import CENTER
    from strokes import Selector, StrokeActor
    sim = env.unwrapped
    q,i = int(row["quadrant"]), int(row["index"])
    sim.quadrants = (q,)
    seed = episode_seed(split, q, i, 3)
    obs, _ = env.reset(seed=seed, options={"goal_xy":row["goal_xy"]})
    k = {"none": 0, "one": 1, "correct": 2, "wrong": 2}[condition]
    s = torch.from_numpy(support["state"][:k, SUPPORT][None])
    a = torch.from_numpy(support["action"][:k, SUPPORT][None])
    if camera:
        from camera_stroke_data import hidden_initial, rollout_with_goal
        if set(obs) != {"rgb", "proprio"}:
            raise RuntimeError("Camera query must contain only the goal-hidden sensor inputs")
        initial = hidden_initial(obs)
    else:
        initial = student_state(sim)
    estimate, w = model(s, a, torch.from_numpy(initial[None]))
    goal = CENTER + estimate[0].numpy()
    # The shared executor uses a fresh selector populated by the student's own
    # output. Its predicted costs, stopping condition and path use the inferred goal.
    selector = Selector(use_metric=True)
    selector.actor.weight.copy_(w)
    metadata = dict(seed=seed, quadrant=q, index=i, condition=condition,
                    inferred_goal_xy=goal.tolist(), goal_error_mm=float(1000*np.linalg.norm(goal-row["goal_xy"])))
    if camera:
        return dict(**metadata, **rollout_with_goal(env,obs,selector,goal))
    actor = StrokeActor(selector, *sim.block_pose, sim.tip, goal, seed=seed + 1)
    peak = 0.
    for tick in range(HORIZON):
        action = actor.act(*sim.block_pose, sim.tip, goal)
        _, _, t, u, info = env.step(action)
        peak = max(peak, float(info["peak"]))
        if bool(t or u) != (tick == HORIZON-1):
            raise RuntimeError("Unexpected horizon")
    return dict(**metadata, reached=peak>=.9, finished=bool(info["success"]), peak=peak, final=float(info["overlap"]),
                contact_decisions=len(actor.events))


def score(source, split, folder, path, conditions, per_q=None, budget=None):
    sys.path.append(str(Path(".local/mujoco-oc/venv/lib/python3.11/site-packages").resolve()))
    from control import SharedXY
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = StrokeStudent().eval()
    model.load_state_dict(ck["model"])
    camera = source.startswith("camera")
    items = records(source, split, per_q, data_folder=ROOT/"stroke-data" if camera else None)
    if any(str(x["checkpoint_sha256"]) != ck["teacher_sha256"] for x in items):
        raise ValueError("Mismatched teacher source")
    target = folder/f"{split}-{path.stem}.json"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    existing = json.loads(target.read_text()) if target.is_file() else dict(checkpoint_sha256=digest, rows=[])
    if existing["checkpoint_sha256"] != digest:
        raise ValueError("Checkpoint changed after evaluation began")
    rows = existing["rows"]
    done = {(r["quadrant"],r["index"],r["condition"]) for r in rows}
    env = SharedXY(True,"camera" if camera else "state")
    if camera:
        from camera_collect import render_capacity
        env.unwrapped.goal_visible = False
    try:
        for row in items:
            key = (int(row["quadrant"]), int(row["index"]))
            remaining = [c for c in conditions if (*key, c) not in done]
            if not remaining:
                continue
            if budget is not None and budget[0] < len(remaining):
                return None
            # Commit the paired conditions together so a resumed camera job
            # cannot change renderer midway through the same query.
            paired_rows = []
            for cond in remaining:
                ctx = wrong_context(items,row) if cond == "wrong" else row
                with render_capacity() if camera else nullcontext():
                    result = rollout(env,model,row,ctx,split,cond,camera=camera)
                if camera:
                    result["renderer"] = os.environ["ICL_RENDER_BACKEND"]
                paired_rows.append(result)
            rows.extend(paired_rows)
            write(target, dict(checkpoint_sha256=digest,rows=rows))
            if budget is not None:
                budget[0] -= len(remaining)
    finally:
        env.close()
    return rows


def main(source, train_only=False, block=None):
    folder = ROOT/"stroke-student"/source
    folder.mkdir(parents=True,exist_ok=True)
    if not (folder/"trained.json").is_file():
        train(source,folder)
    if train_only:
        return
    budget = [block] if block is not None else None
    selection = folder/"selection.json"
    if not selection.is_file():
        ranks=[]
        for p in sorted(folder.glob("step-*.pt")):
            rows=score(source,"validation",folder,p,["correct"],2,budget)
            if rows is None:
                return
            ranks.append(((sum(r["finished"] for r in rows),sum(r["reached"] for r in rows),
                           float(np.mean([r["peak"] for r in rows]))),p.name))
        key,best=max(ranks)
        write(selection,dict(checkpoint=best,rank=list(key),selection="six development starts, correct context"))
    checkpoint=folder/json.loads(selection.read_text())["checkpoint"]
    for split in ("test-in","test-q4"):
        rows=score(source,split,folder,checkpoint,CONDITIONS,budget=budget)
        if rows is None:
            return
        summary={}
        for c in CONDITIONS:
            subset=[r for r in rows if r["condition"]==c]
            summary[c]=dict(episodes=len(subset),finished=sum(r["finished"] for r in subset),
                            reached=sum(r["reached"] for r in subset),
                            median_goal_error_mm=float(np.median([r["goal_error_mm"] for r in subset])))
        write(folder/f"{split}-summary.json",summary)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("teacher",choices=("state-ppo","state-bc","camera-ppo","camera-bc"))
    p.add_argument("--train-only",action="store_true")
    p.add_argument("--block",type=int)
    args=p.parse_args()
    if args.block is not None and args.block<1:p.error("--block must be positive")
    torch.set_num_threads(1)
    main(args.teacher,args.train_only,args.block)

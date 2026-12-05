"""Supervised, direct motor-action BC on successful independent script demonstrations."""
import argparse
from collections import deque
from contextlib import nullcontext
import fcntl
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from bc_data import CAMERA_DATA, successful
from benchmark import write
from delta_control import DeltaXY
from script_demos import ROOT

BASE = ROOT / "direct-teachers-v2"
DEV = 1_320_000_000
QUALIFICATION = 1_330_000_000
LAGS = np.array([7, 2, 0])
FUTURE = 6
EXECUTE = 2
MODES = 4
SEED = 81937


def signals(obs):
    if isinstance(obs, dict):
        if set(obs) != {"rgb", "proprio", "goal"}:
            raise ValueError("A camera policy accepts only RGB, proprioception and the visible teacher goal")
        return np.concatenate((obs["proprio"], obs["goal"]), axis=-1)
    # Cartesian differences and their change of coordinates use only fields provided by DeltaXY.
    x = np.asarray(obs)
    c, s = x[..., -1], x[..., -2]
    xy = x[..., -7:-5]
    target = x[..., -4:-2]
    local = [part for vector in (xy, target) for part in
             (c * vector[..., 0] + s * vector[..., 1], -s * vector[..., 0] + c * vector[..., 1])]
    return np.concatenate((x, np.stack(local, axis=-1)), axis=-1)


def area_pool(rgb):
    # Keep the original camera field of view. Arithmetic in uint16 avoids overflow.
    if rgb.dtype != np.uint8 or rgb.shape[-3:] != (96, 96, 3):
        raise ValueError("Unexpected RGB sensor")
    cells = rgb.reshape(*rgb.shape[:-3], 48, 2, 48, 2, 3)
    return ((cells.sum(axis=(-4, -2), dtype=np.uint16) + 2) // 4).astype(np.uint8)


def history(rows, actions, episode, t):
    past = t[:, None] - LAGS
    old_actions = actions[episode[:, None], (past - 1).clip(0)].copy()
    old_actions[past < 1] = 0
    return np.concatenate((rows[episode[:, None], past.clip(0)], old_actions), axis=-1).reshape(len(t), -1)


class MotorBC(nn.Module):
    def __init__(self, width, camera):
        super().__init__()
        self.camera = camera
        self.register_buffer("mean", torch.zeros(width))
        self.register_buffer("scale", torch.ones(width))
        if camera:
            self.encoder = nn.Sequential(
                nn.Conv2d(3, 16, 5, stride=2, padding=2), nn.SiLU(),
                nn.Conv2d(16, 24, 3, stride=2, padding=1), nn.SiLU(),
                nn.Conv2d(24, 32, 3, stride=2, padding=1), nn.SiLU(),
                nn.Flatten(), nn.Linear(32 * 6 * 6, 96), nn.LayerNorm(96), nn.SiLU(),
            )
        self.trunk = nn.Sequential(nn.Linear(width + 96 * camera, 256), nn.LayerNorm(256), nn.SiLU(),
                                   nn.Linear(256, 256), nn.LayerNorm(256), nn.SiLU(),
                                   nn.Linear(256, 192), nn.SiLU())
        self.actions = nn.Linear(192, MODES * FUTURE * 3)
        self.scores = nn.Linear(192, MODES)

    def forward(self, x, image=None):
        x = ((x - self.mean) / self.scale).clamp(-8, 8)
        if self.camera:
            image = image.permute(0, 3, 1, 2).float() / 255.
            x = torch.cat((x, self.encoder(image)), axis=-1)
        x = self.trunk(x)
        return self.actions(x).reshape(-1, MODES, FUTURE, 3), self.scores(x)


class Actor:
    def __init__(self, policy):
        self.policy = policy
        self.hist = deque(maxlen=int(LAGS[0]) + 1)
        self.prev = np.zeros(3, np.float32)
        self.pending = deque()

    @torch.inference_mode()
    def step(self, obs):
        row = np.r_[signals(obs), self.prev]
        if not self.hist:
            self.hist.extend([row] * int(LAGS[0]))
        self.hist.append(row)
        if not self.pending:
            x = torch.from_numpy(np.concatenate([self.hist[-1-int(k)] for k in LAGS])[None])
            image = torch.from_numpy(area_pool(obs["rgb"])[None]) if self.policy.camera else None
            actions, scores = self.policy(x, image)
            commands = actions[0, scores[0].argmax(), :EXECUTE].numpy().copy()
            commands[:, :2] = np.clip(commands[:, :2], -1., 1.)
            commands[:, 2] = np.where(commands[:, 2] > 0, 1., -1.)
            self.pending.extend(commands)
        self.prev = self.pending.popleft()
        return self.prev


def files_for(mode, split, count):
    groups = successful(split, count)
    if any(len(group) != count for group in groups):
        return None
    files = [p for group in groups for p in group]
    if mode == "camera":
        files = [CAMERA_DATA / split / p.name for p in files]
    return files if all(p.exists() for p in files) else None


def load_data(files, camera):
    sensors, acts, images = [], [], []
    for path in files:
        with np.load(path) as d:
            if camera:
                images.append(area_pool(d["obs_rgb"]))
                sensors.append(signals(dict(rgb=None, proprio=d["obs_proprio"], goal=d["obs_goal"])))
            else:
                sensors.append(signals(d["obs_state"]))
            acts.append(d["action"])
    return np.stack(sensors), np.stack(acts), np.stack(images) if camera else None


def batch(data, rng, size):
    x, a, im = data
    e = rng.integers(len(x), size=size)
    t = rng.integers(x.shape[1], size=size)
    raw = history(x, a, e, t)
    labels = a[e[:, None], (t[:, None]+np.arange(FUTURE)).clip(0, a.shape[1]-1)]
    frames = torch.from_numpy(im[e, t]) if im is not None else None
    return torch.from_numpy(raw), frames, torch.from_numpy(labels)


def loss(model, data, rng, n):
    x, frames, y = batch(data, rng, n)
    actions, scores = model(x, frames)
    y = y[:, None].expand_as(actions)
    xy = F.smooth_l1_loss(actions[..., :2], y[..., :2], reduction="none", beta=.2).mean((-1, -2))
    lift = F.binary_cross_entropy_with_logits(actions[..., 2], (y[..., 2] > 0).float(), reduction="none").mean(-1)
    costs = xy + .3 * lift
    best = costs.detach().argmin(dim=1)
    return costs.gather(1, best[:, None]).mean() + .24 * F.cross_entropy(scores, best)


def save(path, data):
    tmp = path.with_suffix(".tmp")
    torch.save(data, tmp)
    tmp.replace(path)


def train(mode, perq, val_perq, steps):
    folder = BASE / ("bc-" + mode) / f"q{perq}"
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "trained.json").exists():
        return
    train_files, val_files = (files_for(mode, split, n) for split, n in
                              (("train", perq), ("validation", val_perq)))
    if train_files is None or val_files is None:
        raise FileNotFoundError("Waiting for matched script trajectories")
    design = dict(modality=mode, seed=SEED, epochs="uniform episode/tick SGD", updates=steps,
                  train=[p.name for p in train_files], validation=[p.name for p in val_files],
                  action="per-tick DeltaXY displacement and lift", future=FUTURE, executed=EXECUTE,
                  history_lags=LAGS.tolist(), mixture_modes=MODES, batch_size=64,
                  labels="the direct motor commands executed by the independent script on successful episodes",
                  candidate_updates=[steps // 2, steps], stock_renderer_for_evaluation=True)
    config = folder / "design.json"
    if config.exists() and json.loads(config.read_text()) != design:
        raise ValueError("Existing BC fit has a different configuration")
    write(config, design)
    camera = mode == "camera"
    data = load_data(train_files, camera)
    valid = load_data(val_files, camera)
    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)
    width = (data[0].shape[-1]+3)*len(LAGS)
    model = MotorBC(width, camera)
    t = np.tile(np.arange(150), len(data[0]))
    e = np.repeat(np.arange(len(data[0])), 150)
    st = history(data[0], data[1], e, t)
    model.mean.copy_(torch.from_numpy(st.mean(0, dtype=np.float64).astype(np.float32)))
    model.scale.copy_(torch.from_numpy(st.std(0, dtype=np.float64).clip(.025).astype(np.float32)))
    opt = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=1e-4)
    latest = folder / "resume.pt"
    start = 0
    if latest.exists():
        ck = torch.load(latest, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start = ck["step"]
        rng.bit_generator.state = ck["rng"]
    for step in range(start + 1, steps + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        cost = loss(model, data, rng, 64)
        cost.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2.)
        opt.step()
        if step % 250 == 0 or step in design["candidate_updates"]:
            model.eval()
            val_rng = np.random.default_rng(SEED+21)
            with torch.inference_mode():
                score = np.mean([loss(model, valid, val_rng, 64).item() for _ in range(10)])
            ck = dict(model=model.state_dict(), width=width, camera=camera, step=step)
            if step in design["candidate_updates"]:
                save(folder / f"step-{step}.pt", ck)
            save(latest, dict(**ck, opt=opt.state_dict(), rng=rng.bit_generator.state))
            print(mode, perq, step, "validation supervised loss", score, flush=True)
    write(folder / "trained.json", design)


def evaluate(mode, perq, step, qualification=False, block=None):
    sub = BASE / ("bc-"+mode)
    folder = sub / f"q{perq}"
    ckpath = folder / f"step-{step}.pt"
    if qualification:
        selection = json.loads((sub / "selection.json").read_text())
        ckpath = Path(selection["checkpoint"])
        if selection["sha256"] != hashlib.sha256(ckpath.read_bytes()).hexdigest():
            raise ValueError("Test requires the frozen qualified model")
    output = sub / "qualification.json" if qualification else folder / f"development-{step}.json"
    if qualification:
        with (sub / "qualification.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            return score_checkpoint(ckpath, output, mode, True, block)
    return score_checkpoint(ckpath, output, mode, False, block)


def score_checkpoint(ckpath,output,mode,qualification=False,block=None,fast_optics=False,allowed=None):
    if fast_optics and (mode != "camera" or qualification):
        raise ValueError("Training optics are restricted to a separate camera diagnostic")
    if mode == "camera" and qualification and os.getenv("ICL_BC_RENDERER") != "Mesa software EGL":
        raise ValueError("Qualification requires the preregistered stock Mesa software renderer")
    digest = hashlib.sha256(ckpath.read_bytes()).hexdigest()
    report = json.loads(output.read_text()) if output.exists() else dict(sha256=digest, rows=[])
    if report["sha256"] != digest:
        raise ValueError("Evaluation checkpoint changed")
    n = 10 if qualification else 3
    if len(report["rows"]) == 4*n:
        return report
    ck = torch.load(ckpath, map_location="cpu", weights_only=True)
    variant=ck.get("variant","mixture")
    if variant=="rest":
        from rest_motor_bc import RestMotor, RestActor
        model=RestMotor(ck["dim"],mode=="camera").eval()
        actor_type=RestActor
    elif variant=="diffusion":
        from motor_diffusion import Denoiser, DiffusionActor
        model=Denoiser(ck["dim"],mode=="camera").eval()
        actor_type=DiffusionActor
    elif variant=="local" or ckpath.parent.parent.name=="bc-state-local":
        from local_motor_bc import LocalMotor, LocalActor
        model=LocalMotor(ck["dim"]).eval()
        actor_type=LocalActor
    else:
        model=MotorBC(ck["width"], ck["camera"]).eval()
        actor_type=Actor
    model.load_state_dict(ck["model"])
    camera = mode == "camera"
    if camera:
        from camera_collect import assert_hidden_target
        from render_turn import camera_turn
    env = DeltaXY(mode)
    if fast_optics:
        from bc_data import training_images
        training_images(env.unwrapped)
    try:
        done = {r["seed"] for r in report["rows"]}
        base = QUALIFICATION if qualification else DEV
        for i in range(n):
            for q in range(1, 5):
                seed = base + q*10000+i
                if seed in done or (allowed is not None and seed not in allowed):
                    continue
                env.unwrapped.quadrants = (q,)
                with camera_turn() if camera else nullcontext():
                    obs, _ = env.reset(seed=seed)
                    if camera:
                        assert_hidden_target(env)
                    actor = actor_type(model)
                    peak = moved = 0.
                    touch = False
                    for tick in range(150):
                        a = actor.step(obs)
                        obs, _, term, trunc, info = env.step(a)
                        assert (term or trunc) == (tick == 149)
                        peak = max(peak, float(info["peak"]))
                        moved = max(moved, float(info["displacement"]))
                        touch |= bool(info["contact"])
                report["rows"].append(dict(seed=seed, quadrant=q, renderer=os.environ["ICL_BC_RENDERER"] if camera else None,
                                           reached=peak>=.9, finished=bool(info["success"]),
                                           peak=peak, final=float(info["overlap"]), touched=touch, moved=moved))
                report.update(n=len(report["rows"]), reached=sum(r["reached"] for r in report["rows"]),
                              finished=sum(r["finished"] for r in report["rows"]),
                              mean_peak=float(np.mean([r["peak"] for r in report["rows"]])))
                write(output, report)
                print(output, seed, report["rows"][-1], flush=True)
                if block is not None:
                    block -= 1
                    if block == 0:
                        return report
    finally:
        env.close()
    return report


def choose(mode):
    sub = BASE / ("bc-"+mode)
    with (sub / "selection.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _choose(mode, sub)


def _choose(mode, sub):
    selection = sub / "selection.json"
    if selection.exists():
        return
    rows = []
    candidates = [sub, BASE / f"bc-{mode}-diffusion", BASE / f"bc-{mode}-rest"]
    if mode == "state":
        candidates.append(BASE / "bc-state-local")
    for p in (p for cohort in candidates for p in cohort.glob("q*/development-*.json")):
        d=json.loads(p.read_text())
        if d["n"] == 12:
            step=int(p.stem.split("-")[1])
            ck=p.parent/f"step-{step}.pt"
            rows.append((d["finished"], d["reached"], d["mean_peak"], str(ck), d["sha256"]))
    if rows and max(rows)[0]>=9:
        finish, reached, peak, path, digest=max(rows)
        write(selection, dict(checkpoint=path, sha256=digest, dev_finishes=finish, dev_reaches=reached,
                              dev_mean_peak=peak, qualification_threshold="32 of 40"))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("ready","train","dev","select","test"))
    p.add_argument("mode",choices=("state","camera"))
    p.add_argument("--per-q", type=int, default=16)
    p.add_argument("--val-per-q",type=int,default=4)
    p.add_argument("--updates",type=int,default=1500)
    p.add_argument("--step",type=int)
    p.add_argument("--block",type=int)
    a=p.parse_args()
    torch.set_num_threads(1)
    if a.stage=="ready":
        ok=files_for(a.mode,"train",a.per_q) and files_for(a.mode,"validation",a.val_per_q)
        raise SystemExit(0 if ok else 75)
    if a.stage=="train":
        train(a.mode,a.per_q,a.val_per_q,a.updates)
    elif a.stage=="select":
        choose(a.mode)
    elif a.stage=="test":
        choice=json.loads((BASE/("bc-"+a.mode)/"selection.json").read_text())
        path=Path(choice["checkpoint"])
        evaluate(a.mode,int(path.parent.name[1:]),int(path.stem.split("-")[1]),True,a.block)
    else:
        evaluate(a.mode,a.per_q,a.step,block=a.block)

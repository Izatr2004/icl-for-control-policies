"""Train and evaluate matched state/camera BC and PPO policies."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from env import PushT


class BC(nn.Module):
    def __init__(self, size, camera):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 5, 3), nn.ReLU(), nn.Conv2d(32, 64, 3, 2), nn.ReLU(),
            nn.Conv2d(64, 64, 3, 2), nn.ReLU(), nn.AdaptiveAvgPool2d(3), nn.Flatten(),
        ) if camera else None
        self.actor = nn.Sequential(nn.Linear(size + (576 if camera else 0), 256), nn.ReLU(),
                                   nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 7), nn.Tanh())
        self.register_buffer("mean", torch.zeros(size))
        self.register_buffer("scale", torch.ones(size))

    def forward(self, vector, image):
        value = (vector - self.mean) / self.scale
        if self.encoder is not None:
            value = torch.cat((value, self.encoder(image.permute(0, 3, 1, 2).float()/255)), dim=-1)
        return self.actor(value)

    @torch.inference_mode()
    def act(self, obs):
        if isinstance(obs, dict):
            x = np.concatenate((obs["proprio"], obs["goal"]))
            image = obs["rgb"][None]
        else:
            x, image = obs, np.zeros((1, 0), dtype=np.uint8)
        return self(torch.from_numpy(x[None]), torch.from_numpy(image))[0].numpy()


def load_batches(directory, modality, selection):
    numerics, commands, images = [], [], []
    for path in sorted(directory.glob("q*-*.npz")):
        with np.load(path) as d:
            if selection != "all" and not bool(d[selection]):
                continue
            state = d["proprio"] if modality == "camera" else d["state"]
            vector = np.column_stack((state, np.broadcast_to(d["goal"], (len(state), 2))))
            numerics.append(vector)
            commands.append(d["action"])
            images.append(d["rgb"] if modality == "camera" else np.zeros((len(state), 0), dtype=np.uint8))
    if not numerics:
        raise ValueError(f"No eligible trajectories in {directory} for {selection}")
    return TensorDataset(*(torch.from_numpy(np.concatenate(parts)) for parts in (numerics, images, commands)))


def bc(args):
    if args.train_data.resolve() == args.validation_data.resolve():
        raise ValueError("Training and validation need separate collections")
    train = load_batches(args.train_data, args.modality, args.selection)
    val = load_batches(args.validation_data, args.modality, args.selection)
    model = BC(train.tensors[0].shape[1], args.modality == "camera")
    model.mean.copy_(train.tensors[0].mean(0))
    model.scale.copy_(train.tensors[0].std(0, unbiased=False).clamp_min(.01))
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    train_loader = DataLoader(train, batch_size=128, shuffle=True)
    val_loader = DataLoader(val, batch_size=128)
    best = float("inf")
    for i in range(args.epochs):
        model.train()
        for x, rgb, action in train_loader:
            optimizer.zero_grad()
            loss = nn.functional.mse_loss(model(x, rgb), action)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_mse = sum(nn.functional.mse_loss(model(x, rgb), a).item()*len(x)
                          for x,rgb,a in val_loader) / len(val)
        if val_mse < best:
            best = val_mse
            torch.save(dict(model=model.state_dict(), modality=args.modality, validation_mse=best), args.out/"best.pt")
        print(f"Epoch {i+1}: validation MSE {val_mse:.6f}", flush=True)


def ppo(args):
    env = PushT(modality=args.modality)
    try:
        policy = "MultiInputPolicy" if args.modality == "camera" else "MlpPolicy"
        model = PPO(policy, env, n_steps=args.rollout, batch_size=min(64,args.rollout),
                    gamma=.99, seed=args.seed, verbose=1, device="cpu")
        callback = CheckpointCallback(args.checkpoint_every, str(args.out / "checkpoints")) if args.checkpoint_every else None
        model.learn(total_timesteps=args.steps, callback=callback)
        model.save(args.out/"ppo")
    finally:
        env.close()


def evaluate(args):
    if args.checkpoint.suffix == ".zip":
        model = PPO.load(args.checkpoint,device="cpu")
        policy = lambda obs: model.predict(obs,deterministic=True)[0]
    else:
        weights = torch.load(args.checkpoint,weights_only=True,map_location="cpu")
        if weights["modality"] != args.modality:
            raise ValueError("The requested modality differs from the BC checkpoint")
        model = BC(weights["model"]["mean"].numel(),args.modality=="camera").eval()
        model.load_state_dict(weights["model"])
        policy = model.act
    env = PushT(modality=args.modality)
    rows=[]
    try:
        for q in range(1,5):
            env.quadrants=(q,)
            for i in range(args.episodes):
                obs,_=env.reset(seed=args.seed+10000*q+i)
                peak=0.
                done=False
                while not done:
                    obs,_,term,trunc,info=env.step(policy(obs))
                    peak=max(peak,info["overlap"])
                    done=term or trunc
                rows.append(dict(quadrant=q,peak_overlap=peak,success_once=peak>=.90,success_end=info["success"]))
    finally:
        env.close()
    (args.out/"evaluation.json").write_text(json.dumps(rows,indent=2))
    for q in range(1,5):
        r=[x for x in rows if x["quadrant"]==q]
        print(f"Q{q}: {sum(x['success_once'] for x in r)}/{len(r)} reached, {sum(x['success_end'] for x in r)}/{len(r)} finished")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    for name in ("bc","ppo","eval"):
        p=sub.add_parser(name)
        p.add_argument("out",type=Path)
        p.add_argument("--modality",choices=("state","camera"),default="state")
        p.add_argument("--seed",type=int,default=1)
        if name=="bc":
            p.add_argument("--train-data",type=Path,required=True)
            p.add_argument("--validation-data",type=Path,required=True)
            p.add_argument("--epochs",type=int,default=25)
            p.add_argument("--selection",choices=("all","success_once","success_end"),default="success_end")
        elif name=="ppo":
            p.add_argument("--steps",type=int,default=1_000_000)
            p.add_argument("--rollout",type=int,default=2048)
            p.add_argument("--checkpoint-every", type=int, default=0)
        else:
            p.add_argument("checkpoint",type=Path)
            p.add_argument("--episodes",type=int,default=25)
    args=parser.parse_args()
    if args.command=="ppo" and args.rollout < 2:
        parser.error("--rollout must be at least 2")
    args.out.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(args.seed)
    {"bc":bc,"ppo":ppo,"eval":evaluate}[args.command](args)

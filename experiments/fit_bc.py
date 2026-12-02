"""Fit RGB BC on fresh expert rollouts or aggregated expert labels."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from camera_bc import Policy, mse


def load(paths):
    all_rgb, all_state, all_action = [], [], []
    for path in paths:
        with np.load(path) as batch:
            all_rgb.append(batch["rgb"].reshape(-1, 128, 128, 3))
            all_state.append(batch["proprio"].reshape(-1, 21))
            all_action.append(batch["expert_action"].reshape(-1, 7))
    return TensorDataset(*(torch.from_numpy(np.concatenate(parts))
                           for parts in (all_rgb, all_state, all_action)))


def main(args):
    torch.manual_seed(args.seed)
    paths = sorted(path for directory in args.data for path in directory.glob("batch-*.npz"))
    if len(paths) < 2:
        raise ValueError("Need at least two rollout batches")
    heldout = max(len(paths) // 8, 1)
    order = np.random.default_rng(args.seed).permutation(len(paths))
    validation_paths = [paths[i] for i in order[:heldout]]
    training_paths = [paths[i] for i in order[heldout:]]
    train = DataLoader(load(training_paths), batch_size=128, shuffle=True, pin_memory=True)
    validation = DataLoader(load(validation_paths), batch_size=128, pin_memory=True)
    device = torch.device("cuda")
    model = Policy().to(device)
    if args.initialize:
        model.load_state_dict(torch.load(args.initialize, weights_only=True)["model"])
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    best = float("inf")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(args.epochs):
        model.train()
        for batch in train:
            optimizer.zero_grad()
            loss = mse(model, batch, device)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            error = sum(mse(model, batch, device).item() * len(batch[0])
                        for batch in validation) / len(validation.dataset)
        print(f"Epoch {epoch + 1}: held-out MSE {error:.6f}", flush=True)
        if error < best:
            best = error
            torch.save({"model": model.state_dict(), "train_batches": list(map(str, training_paths)),
                        "validation_batches": list(map(str, validation_paths)),
                        "seed": args.seed}, args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("data", nargs="+", type=Path)
    parser.add_argument("--initialize", type=Path)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=15)
    main(parser.parse_args())

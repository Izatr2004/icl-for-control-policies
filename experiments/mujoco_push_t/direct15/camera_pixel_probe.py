"""Episode-disjoint frozen-feature readouts against visible RGB silhouette centroids."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

from benchmark import write


ROOT = Path("runs/mujoco-pusht/direct15")
PPO_ROOT = ROOT / "ppo-camera-reward"


def silhouette_centers(rgb):
    c = rgb.astype(np.int16)
    mask = (c[..., 0] - c[..., 1] > 45) & (c[..., 0] - c[..., 2] > 35) & (c[..., 0] > 100)
    mass = mask.sum(axis=(1, 2))
    pixels = np.arange(96, dtype=float)
    x = mask.sum(axis=1) @ pixels / np.maximum(mass, 1)
    y = mask.sum(axis=2) @ pixels / np.maximum(mass, 1)
    return np.column_stack([x,y]), mass


def cohorts(source):
    if source == "demo-images":
        base = ROOT / "demos-rgb-direct-bc"
        return tuple([p for q in (1,2,3,4) for p in sorted((base/split).glob(f"q{q}-*.npz"))[:limit]]
                     for split, limit in (("train",32),("validation",4)))
    paths = sorted((PPO_ROOT/"probe-frames").glob("episode-*.npz"))[:64]
    if len(paths) != 64:
        raise RuntimeError(f"Only {len(paths)} of the 64 preregistered on-policy episodes are available")
    order = np.random.default_rng(441).permutation(len(paths))
    testing = set(order[:16])
    return [p for i,p in enumerate(paths) if i not in testing], [p for i,p in enumerate(paths) if i in testing]


@torch.inference_mode()
def encode(paths, source, models):
    images, sensors, labels, area, episodes = {k:[] for k in models}, [], [], [], []
    for p in paths:
        with np.load(p) as d:
            if source == "demo-images":
                rgb, prop, goal = (d[k][::15] for k in ("obs_rgb","obs_proprio","obs_goal"))
                episode = int(d["seed"])
            else:
                rgb, prop, goal = (d[k] for k in ("rgb","proprio","goal"))
                episode = int(d["episode"])
        centers, mass = silhouette_centers(rgb)
        visible = mass >= 12
        area.extend(mass)
        sensor = np.column_stack([prop[visible], goal[visible]])
        x = torch.as_tensor(rgb[visible].transpose(0,3,1,2).copy()).float()/255.
        for name, model in models.items():
            if len(x):
                images[name].append(model.policy.features_extractor.camera(x).numpy())
        sensors.append(sensor)
        labels.append(centers[visible])
        episodes.extend([episode]*int(visible.sum()))
    return ({k:np.concatenate(v) for k,v in images.items()}, np.concatenate(sensors), np.concatenate(labels),
            np.array(episodes), np.array(area))


def metrics(pred, y, episodes):
    error = np.linalg.norm(pred-y,axis=1)
    frac = ((pred-y)**2).sum()/((y-y.mean(axis=0))**2).sum()
    per_episode=[error[episodes==s].mean() for s in np.unique(episodes)]
    return dict(mean_error_px=float(error.mean()), median_error_px=float(np.median(error)),
                mean_episode_error_px=float(np.mean(per_episode)), r_squared=float(1-frac))


def fit(x, y):
    mean = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0),1e-4)
    z = (x - mean) / scale
    center = y.mean(axis=0)
    ridge = .003*len(z)
    w = np.linalg.solve(z.T@z + ridge*np.eye(z.shape[1]), z.T@(y-center))
    return lambda q: (q-mean)/scale@w+center


def main(source):
    selected = {"initial":PPO_ROOT/"initial.zip","trained_9600":PPO_ROOT/"step-000009600.zip"}
    models = {k:PPO.load(p,device="cpu") for k,p in selected.items()}
    for model in models.values():
        model.policy.set_training_mode(False)
    train, test = cohorts(source)
    if set(train) & set(test):
        raise ValueError("Episodes crossed the split")
    tr, x, y, ids, areas = encode(train,source,models)
    te, u, v, held_ids, held_area = encode(test,source,models)
    if set(ids) & set(held_ids):
        raise ValueError("Duplicate episode identities across splits")
    scores = {"constant_train_mean": metrics(np.broadcast_to(y.mean(axis=0),v.shape),v,held_ids),
              "goal_proprio_only": metrics(fit(x,y)(u),v,held_ids)}
    for k in models:
        scores[k+"_image_only"]=metrics(fit(tr[k],y)(te[k]),v,held_ids)
        predict=fit(np.column_stack((tr[k],x)),y)
        scores[k+"_image_goal_proprio"]=metrics(predict(np.column_stack((te[k],u))),v,held_ids)
        shuffled=te[k][np.random.default_rng(431).permutation(len(v))]
        scores[k+"_joint_shuffled_test_images"]=metrics(predict(np.column_stack((shuffled,u))),v,held_ids)
    report=dict(source=source, policy_sha256={k:hashlib.sha256(p.read_bytes()).hexdigest() for k,p in selected.items()},
                protocol="linear ridge on frozen image activations and/or robot proprio + goal; inputs standardized on fit episodes",
                label="visible red silhouette centroid in 96x96 image coordinates; R-G>45, R-B>35, R>100, at least 12 exposed pixels",
                read_arrays="RGB, proprioception, explicit teacher goal and episode ID",
                episode_splits={"train":[p.name for p in train],"test":[p.name for p in test]},
                counts=dict(train_episodes=len(train),test_episodes=len(test),train_visible=len(y),test_visible=len(v),
                            train_frames=len(areas),test_frames=len(held_area)),metrics=scores)
    write(PPO_ROOT/f"perception-probe-{source}.json",report)
    print(json.dumps({k:round(s["mean_error_px"],2) for k,s in scores.items()},indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",choices=("demo-images","on-policy"))
    torch.set_num_threads(1)
    main(p.parse_args().source)

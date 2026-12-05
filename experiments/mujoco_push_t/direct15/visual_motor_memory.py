"""Supplementary camera BC with a hand-designed silhouette estimator and motor retrieval.

The camera calibration and the untextured T silhouette are public constants. The
estimator takes only overhead RGB, fitting the red pixels in the current image.
The control policy retrieves motor commands from independent scripted RGB demos.
"""
import argparse
import ctypes
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess

import numpy as np

from bc_data import CAMERA_DATA, successful
from benchmark import write
from camera_collect import assert_hidden_target
from render_turn import camera_turn
from delta_control import DeltaXY
from memory_bc import MemoryBC
from script_demos import ROOT, store


OUT = ROOT / "camera-motor-retrieval"
DEV = 1_320_000_000
TEST = 1_345_000_000
TABLE_CENTER = np.array([.44, 0.])
CAMERA_XY = np.array([.46, 0.])
PIXEL_ORIGIN = 47.5
PIXELS_PER_METER = 128.6  # Public 96x96 overhead intrinsics, projected onto the top face.
FIELD_KEYS = {"rgb", "proprio", "goal"}
SOURCE = Path(__file__).resolve().with_name("visual_t_pose.c")
PROTOCOL = dict(training_successes_per_quadrant=[16, 64, 128, 256], development_base=DEV,
                qualification_base=TEST, development_per_quadrant=3, qualification_per_quadrant=10,
                gate_finishes=9, strong_finishes=32, commit=3, affine=False,
                position_labels=False, rest_mode=True, camera="stock 96x96 RGB + proprio + goal",
                features="public camera calibration, T outline fitted to visible red foreground and prior image estimate")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compile_estimator():
    directory = OUT / "compiled"
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / (digest(SOURCE)[:16] + ".so")
    with (directory / "compiler.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not target.exists():
            tmp = target.with_suffix(".tmp")
            subprocess.run(["cc", "-std=c99", "-O3", "-ffast-math", "-fPIC", "-shared",
                            str(SOURCE), "-lm", "-o", str(tmp)], check=True)
            tmp.replace(target)
    lib = ctypes.CDLL(str(target.resolve()))
    evidence = np.ctypeslib.ndpointer(dtype=np.float32, shape=(96,96), flags="C_CONTIGUOUS")
    pose = np.ctypeslib.ndpointer(dtype=np.float64, shape=(3,), flags="C_CONTIGUOUS")
    lib.estimate.argtypes = [evidence, ctypes.c_int, pose, pose]
    lib.estimate.restype = None
    return lib


class Silhouette:
    def __init__(self, lib):
        self.lib = lib
        self.prior = np.zeros(3)
        self.have_prior = False

    def tail(self, image, proprio, goal):
        if image.shape != (96,96,3) or proprio.shape != (16,) or goal.shape != (2,):
            raise ValueError("Expected the original camera teacher observation")
        im = image.astype(np.int16)
        red = im[:, :, 0] - np.maximum(im[:, :, 1], im[:, :, 2])
        # Median edge samples estimate the table/room color for each raster row.
        rim = np.concatenate((im[:, :7], im[:, -7:]), axis=1)
        baseline = np.median(rim, axis=1)[:, None]
        clear = (np.abs(im - baseline).max(axis=2) < 9)
        evidence = np.where(red >= 35, 1., np.where(clear, -.78, -.09)).astype(np.float32)
        pose = np.zeros(3)
        self.lib.estimate(evidence, self.have_prior, self.prior, pose)
        self.prior = pose
        self.have_prior = True
        xy = CAMERA_XY + (pose[:2] - PIXEL_ORIGIN) * np.array([1., -1.]) / PIXELS_PER_METER
        goal_xy = TABLE_CENTER + goal / 5.
        return np.r_[5*(proprio[12:14]-xy), 10*proprio[14], 5*(goal_xy-xy),
                     np.sin(pose[2]), np.cos(pose[2])].astype(np.float32)


def features_for(paths):
    lib = compile_estimator()
    result = []
    version = digest(SOURCE)[:12] + "-" + digest(Path(__file__))[:12]
    cache = OUT / "features" / version
    for source in paths:
        path = cache / source.parent.name / source.name
        if not path.exists():
            with np.load(source) as d:
                # Public RGB, robot proprio, explicitly supplied goal and executed labels only.
                images, proprio, goals, actions = (d[k] for k in
                                                   ("obs_rgb", "obs_proprio", "obs_goal", "action"))
            tracker = Silhouette(lib)
            x = np.stack([tracker.tail(im, p, g) for im, p, g in zip(images, proprio, goals)])
            # MemoryBC calls its numerical key "obs_state". In these adapter files
            # every column derives from camera pixels, proprio, or explicitly visible goal.
            store(path, dict(obs_state=x, action=actions, observations="derived from RGB / proprio / goal",
                             origin=str(source), recorded_sha256=digest(source)))
            print("encoded observed images", source.name, flush=True)
        result.append(path)
    return result


def manifest_path(n):
    return OUT / f"camera-{4*n}-manifest.json"


def create(n):
    groups = successful("train", n)
    paths = [CAMERA_DATA / "train" / p.name for group in groups for p in group]
    if any(len(group) < n for group in groups) or not all(p.exists() for p in paths):
        raise SystemExit(75)
    caches = features_for(paths)
    manifest = manifest_path(n)
    payload = dict(protocol=PROTOCOL, observations="RGB, robot proprio, visible goal",
                   code={str(p):digest(p) for p in (SOURCE, Path(__file__), Path(__file__).with_name("memory_bc.py"))},
                   demonstrations={str(p):digest(p) for p in caches})
    freeze(manifest, payload)


def freeze(path, data):
    if path.exists():
        if json.loads(path.read_text()) != data:
            raise ValueError(f"Frozen artifact changed: {path}")
    else:
        write(path,data)


def score(n, test, block):
    manifest = manifest_path(n)
    meta = json.loads(manifest.read_text())
    out = OUT / ("qualification.json" if test else f"development-{n*4}.json")
    if test:
        selection = json.loads((OUT / "selection.json").read_text())
        if selection["per_quadrant"] != n or selection["manifest_sha256"] != digest(manifest):
            raise ValueError("Supplementary qualification requires a frozen qualified policy")
        if os.environ["ICL_BC_RENDERER"] != "Mesa software EGL":
            raise ValueError("Stock Mesa EGL is required for camera qualification")
    for path, expected in meta["code"].items():
        if digest(Path(path)) != expected:
            raise ValueError(f"Frozen code changed: {path}")
    inputs = []
    for path, expected in meta["demonstrations"].items():
        p = Path(path)
        if digest(p) != expected:
            raise ValueError(f"Frozen training data changed: {p}")
        inputs.append(p)
    policy = MemoryBC(inputs, commit=3, affine=False, position_labels=False, rest_mode=True)
    lib = compile_estimator()
    count, base = (10,TEST) if test else (3,DEV)
    report = json.loads(out.read_text()) if out.exists() else dict(manifest_sha256=digest(manifest),rows=[])
    if report["manifest_sha256"] != digest(manifest):
        raise ValueError("Resume requested for a different camera policy")
    done = {r["seed"] for r in report["rows"]}
    env = DeltaXY("camera","full")
    try:
        for i in range(count):
            for q in range(1,5):
                seed = base + 10000*q + i
                if seed in done:
                    continue
                env.unwrapped.quadrants = (q,)
                policy.reset()
                vision = Silhouette(lib)
                peak = move = 0.
                contact = False
                with camera_turn():
                    obs,_ = env.reset(seed=seed)
                    assert_hidden_target(env)
                    for t in range(150):
                        if set(obs) != FIELD_KEYS:
                            raise ValueError("Unexpected camera observation fields")
                        tail = vision.tail(obs["rgb"], obs["proprio"], obs["goal"])
                        obs,_,term,trunc,info = env.step(policy.act(tail))
                        if (term or trunc) != (t==149):
                            raise RuntimeError("Episode horizon mismatch")
                        peak = max(peak,info["peak"])
                        move = max(move,info["displacement"])
                        contact |= bool(info["contact"])
                report["rows"].append(dict(seed=seed, quadrant=q, renderer=os.environ["ICL_BC_RENDERER"],
                                           peak=float(peak),final=float(info["overlap"]),contact=contact,
                                           moved=move>.02,reached=peak>=.9,finished=bool(info["success"])))
                report.update(n=len(report["rows"]), **{k:sum(r[k] for r in report["rows"])
                              for k in ("finished","reached","contact","moved")})
                write(out,report)
                print(out,seed,report["rows"][-1],flush=True)
                block -= 1
                if block == 0:
                    return
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prepare","dev","select","test"))
    p.add_argument("per_q", type=int, choices=PROTOCOL["training_successes_per_quadrant"])
    p.add_argument("--block", type=int, default=100)
    a = p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    freeze(OUT / "protocol.json", PROTOCOL)
    if a.stage=="prepare":
        create(a.per_q)
    elif a.stage=="select":
        r=json.loads((OUT/f"development-{a.per_q*4}.json").read_text())
        if r["n"] != 12:
            raise ValueError("Qualification requires all development starts")
        if r["finished"] >= PROTOCOL["gate_finishes"]:
            freeze(OUT/"selection.json",dict(per_quadrant=a.per_q, manifest_sha256=digest(manifest_path(a.per_q))))
    else:
        score(a.per_q, a.stage=="test", a.block)

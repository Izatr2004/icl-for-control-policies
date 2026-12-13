"""Train and score a 15-second adaptation of Neil's variable-goal camera PPO."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import sys
from time import time_ns

if (__name__ == "__main__" and len(sys.argv) > 1
        and sys.argv[1] in ("preflight", "train", "parallel-stage", "score")
        and not {"--help", "-h"}.intersection(sys.argv)):
    from neil_camera_resources import prepare_stage
    prepare_stage()

import gymnasium as gym
import torch
from mani_skill.utils import gym_utils
from mani_skill.utils.wrappers.flatten import FlattenRGBDObservationWrapper

from branch_ppo import BATCH, checkpoints, save_report, train
from evaluate import evaluate
from task import NEIL_15S_ENV_ID, STEPS

ROOT = Path("runs/maniskill-neil-camera-15s")
SOURCE = "d9d8a0677666aab02917183906cd10d0ab618f6d"
TIP_LIBRARY = Path(".local/vargoal/state_rl/assets/tip_start_qpos.npz")
TIP_SHA = "1c3100a73d29aa9c811cf61a02a6c70f4c08ecb4f31ad46023eaba19b1c847d5"
# Completed PPO updates, effective Adam rate and reset-on-success flag. The
# original launcher restored Adam's old rate in cont2. The saved cont3 state
# still had 3e-4; Neil explicitly edited that state to 1e-4 before cont4.
STAGES = (
    (400, 3e-4, True), (488, 3e-4, True), (488, 3e-4, True), (55, 3e-4, True),
    (292, 1e-4, True), (130, 3e-5, True), (175, 3e-5, False),
)
VAL_SEED, TEST_SEED = 1001, 5001


def parallel_stage(stage, devices, benchmark):
    """Resume a synced worker team from the newest complete model and Adam pair."""
    directory = ROOT / "camera" / f"stage-{stage}"
    size = STAGES[stage][0]
    saved = checkpoints(directory, size)
    done = max(saved, default=0)
    if done == size:
        return
    parent = saved.get(done)
    if parent is None and stage:
        previous_size = STAGES[stage-1][0]
        parent = checkpoints(ROOT / "camera" / f"stage-{stage-1}", previous_size)[previous_size]
    if parent is None:
        raise RuntimeError("A saved PPO and Adam pair is needed for a distributed continuation")
    if benchmark:
        out = ROOT / "scaling" / f"{devices}gpu-stage{stage}-from{done}-{time_ns()}"
        updates = min(5, size-done)
    else:
        out = directory / f"from-{done:04d}-try-{len(list(directory.glob('from-*-try-*'))):03d}"
        updates = size-done
    out.mkdir(parents=True)
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nnodes=1",
           f"--nproc-per-node={devices}", str(Path(__file__).with_name("neil_camera_distributed.py")),
           "--checkpoint", str(parent), "--out", str(out), "--stage", str(stage), "--completed", str(done),
           "--updates", str(updates)]
    if benchmark:
        cmd.append("--benchmark")
    print(f"Starting {devices}-GPU PPO from {parent}, writing to {out}", flush=True)
    subprocess.run(cmd, check=True)
    if not benchmark and size not in checkpoints(directory, size):
        raise RuntimeError("Missing completed distributed stage weights or Adam state")


@torch.inference_mode()
def preflight():
    if hashlib.sha256(TIP_LIBRARY.read_bytes()).hexdigest() != TIP_SHA:
        raise RuntimeError("The Panda start library differs from Neil's recorded asset")
    env = gym.make(NEIL_15S_ENV_ID, obs_mode="rgb", num_envs=4, sim_backend="physx_cuda",
                   control_mode="pd_joint_delta_pos")
    try:
        base = env.unwrapped
        assert torch.cuda.device_count() == 1 and base.control_freq == 20
        assert gym_utils.find_max_episode_steps_value(env) == STEPS == 300
        raw, _ = env.reset(seed=21)
        assert set(raw["extra"]) == {"goal_pos", "tcp_pose"} and set(raw["agent"]) == {"qpos", "qvel"}
        assert torch.equal(raw["extra"]["goal_pos"], base.goal_tee.pose.p)
        assert tuple(base.goal_quadrants) == (1, 2, 3, 4)
        visible = raw["sensor_data"]["base_camera"]["rgb"].clone()
        base.goal_tee.hide_visual()
        try:
            hidden = base.get_obs()["sensor_data"]["base_camera"]["rgb"]
            changed = ((visible.int() - hidden.int()).abs().amax(-1) > 25).sum((1, 2))
        finally:
            base.goal_tee.show_visual()
        assert changed.max().item() >= 10, "No goal marker visible in the native camera"
        env = FlattenRGBDObservationWrapper(env, rgb=True, depth=False, state=True)
        obs, _ = env.reset(seed=21)
        assert obs["rgb"].shape == (4, 128, 128, 3) and obs["rgb"].dtype == torch.uint8
        assert obs["state"].shape == (4, 24) and env.action_space.shape == (4, 7)
        action = torch.zeros((4, 7), device=base.device)
        for step in range(1, STEPS + 1):
            _, _, _, truncated, info = env.step(action)
            assert torch.all(truncated == (step == STEPS))
        assert torch.all(info["elapsed_steps"] == STEPS)
        return dict(environment=NEIL_15S_ENV_ID, source_commit=SOURCE, start_library_sha256=TIP_SHA,
                    control_hz=base.control_freq, horizon_steps=STEPS, rgb_shape=list(obs["rgb"].shape[1:]),
                    numeric_input_size=obs["state"].shape[-1], goal_marker_pixels=changed.tolist(),
                    seed=2, rollout_steps=100, training_envs=1024, minibatches=32, epochs=8,
                    gamma=.99, target_kl=.2, transitions=sum(n for n, _, _ in STAGES)*BATCH,
                    stages=[dict(updates=n, adam_lr=lr, reset_on_success=partial) for n, lr, partial in STAGES])
    finally:
        env.close()


def score():
    target = ROOT / "evaluation.json"
    if target.is_file():
        return
    # Neil compared the last success-reset checkpoint against the last two
    # no-reset checkpoints. Evaluate those same training offsets on the new task.
    camera = ROOT / "camera"
    last = checkpoints(camera / "stage-6", STAGES[6][0])
    previous = checkpoints(camera / "stage-5", STAGES[5][0])
    candidates = [previous[130], last[170], last[175]]
    args = dict(env_id=NEIL_15S_ENV_ID, horizon=STEPS, score_steps=(100, STEPS))
    validation = evaluate("camera", candidates, 100, VAL_SEED, **args)
    best = max(validation, key=lambda row: (row["overall"]["finished_15s"], row["overall"]["reached_15s"]))
    selected = Path(best["checkpoint"])
    test, = evaluate("camera", [selected], 100, TEST_SEED, **args)
    save_report(target, dict(environment=NEIL_15S_ENV_ID, horizon_steps=STEPS,
                             validation_seed=VAL_SEED, test_seed=TEST_SEED, selected=str(selected),
                             sha256=hashlib.sha256(selected.read_bytes()).hexdigest(),
                             validation=validation, test=test))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("preflight")
    commands.add_parser("train").add_argument("stage", type=int, choices=range(len(STAGES)))
    parallel = commands.add_parser("parallel-stage")
    parallel.add_argument("stage", type=int, choices=range(len(STAGES)))
    parallel.add_argument("devices", type=int, choices=(2,4))
    parallel.add_argument("--benchmark", action="store_true")
    commands.add_parser("score")
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    if args.command == "preflight":
        report = preflight()
        save_report(ROOT / "preflight.json", report)
        print(report, flush=True)
    elif args.command == "train":
        train("camera", args.stage, stages=STAGES, root=ROOT, env_id=NEIL_15S_ENV_ID, eval_steps=STEPS)
    elif args.command == "parallel-stage":
        parallel_stage(args.stage, args.devices, args.benchmark)
    else:
        score()

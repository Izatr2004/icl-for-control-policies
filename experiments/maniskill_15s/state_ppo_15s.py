"""Train and validate a from-scratch sim-state PPO on full 15-second ManiSkill episodes."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from neil_camera_resources import RUN as CAMERA, cpu_pool, host_sample, pressure_level, read_status

ROOT = Path("runs/maniskill-state-ppo-15s-scratch")
UPDATES = (30,) * 16 + (9,)
STAGES = tuple((updates, 3e-4, False) for updates in UPDATES)
VALIDATION_SEED, TEST_SEED = 1350001, 2850001
PHASES = ["preflight"] + [f"{action}-{i:02d}" for i in range(len(STAGES))
                           for action in ("train", "validate")] + ["test"]


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(data, indent=2) + "\n")
    pending.replace(path)


def preflight():
    import gymnasium as gym
    import torch
    from mani_skill.utils import gym_utils
    from task import ENV_ID, STEPS

    env = gym.make(ENV_ID, obs_mode="state", control_mode="pd_joint_delta_pos",
                   num_envs=4, sim_backend="physx_cuda")
    try:
        obs, _ = env.reset(seed=1)
        assert obs.shape == (4, 31) and env.unwrapped.single_action_space.shape == (7,)
        assert tuple(env.unwrapped.goal_quadrants) == (1, 2, 3, 4)
        assert gym_utils.find_max_episode_steps_value(env) == STEPS == 300
        assert env.unwrapped.control_freq == 20 and env.unwrapped.intersection_thresh == .9
        reward_mode = env.unwrapped.reward_mode
        assert reward_mode == "normalized_dense"
        assert torch.equal(obs[:, 21:23], env.unwrapped.goal_tee.pose.p[:, :2])
        action = torch.zeros((4, 7), device=env.unwrapped.device)
        for step in range(1, STEPS + 1):
            _, _, _, truncated, _ = env.step(action)
            assert bool(truncated.any()) == (step == STEPS)
        assert truncated.all()
    finally:
        env.close()
    write_json(ROOT / "config.json", dict(environment=ENV_ID, training_horizon_steps=STEPS,
               control_hz=20, state_dim=31, action_dim=7, control_mode="pd_joint_delta_pos",
               initialization="random", first_seed=1, seed_per_block="1 + block index",
               reset_on_success=False, quadrants=[1, 2, 3, 4], reward=reward_mode,
               num_envs=1024, rollout_steps=100, minibatches=32, update_epochs=8,
               gamma=.99, learning_rate=.0003, updates_per_block=list(UPDATES),
               planned_transitions=sum(UPDATES)*102400, overlap_threshold=.9, eval_horizon=300,
               validation_episodes=200, validation_seed=VALIDATION_SEED, test_episodes=400,
               test_seed=TEST_SEED, selection="finish at 15 s, then reach by 15 s, then earliest checkpoint"))


def work(phase):
    if phase == "preflight":
        preflight()
        return
    from branch_ppo import checkpoints, train
    from evaluate import evaluate
    from task import ENV_ID, STEPS

    assert STEPS == 300
    if phase == "test":
        records = [row for i in range(len(STAGES)) for row in
                   json.loads((ROOT / "validation" / f"stage-{i:02d}.json").read_text())]
        best = max(records, key=lambda row: (row["overall"]["finished_15s"], row["overall"]["reached_15s"]))
        weight = Path(best["checkpoint"])
        write_json(ROOT / "selected.json", best)
        result, = evaluate("state", [weight], 100, TEST_SEED, env_id=ENV_ID,
                           horizon=STEPS, score_steps=(100, 300))
        write_json(ROOT / "evaluation.json", dict(selected=str(weight), validation=best, test=result))
        return
    action, index = phase.split("-")
    i = int(index)
    if action == "train":
        train("state", i, stages=STAGES, root=ROOT, env_id=ENV_ID,
              eval_steps=STEPS, seed=1+i, eval_frequency=15)
    else:
        saved = checkpoints(ROOT / "state" / f"stage-{i}", UPDATES[i])
        assert UPDATES[i] in saved
        # Exclude the untrained network and the weight already scored in the previous block.
        candidates = [saved[n] for n in sorted(saved) if n > 0]
        results = evaluate("state", candidates, 50, VALIDATION_SEED, env_id=ENV_ID,
                           horizon=STEPS, score_steps=(100, 300))
        write_json(ROOT / "validation" / f"stage-{i:02d}.json", results)


def resources(phase, cpu_ids, worker_pid=None):
    metrics = host_sample()
    level, reasons = pressure_level(metrics)
    camera_status = CAMERA / "resources.json"
    if camera_status.exists() and time.time() - camera_status.stat().st_mtime < 120:
        camera_mode = read_status(CAMERA).get("mode", "normal")
        if camera_mode != "normal":
            level = camera_mode
            reasons = [*reasons, f"camera host watchdog is in {camera_mode} mode"]
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    try:
        apps = subprocess.check_output(["nvidia-smi", "-i", gpu, "--query-compute-apps=pid",
                                       "--format=csv,noheader,nounits"], text=True, timeout=8)
        others = {int(pid.strip()) for pid in apps.splitlines() if pid.strip().isdigit()} - {worker_pid}
        if others:
            level, reasons = "hold", [*reasons, "another compute process is on the reserved GPU"]
    except (OSError, subprocess.SubprocessError):
        level, reasons = "hold", [*reasons, "could not verify GPU occupancy"]
    write_json(ROOT / "resources.json", dict(**metrics, mode=level, reasons=reasons, phase=phase,
               cpu_ids=cpu_ids, gpu_index=os.environ.get("ICL_STATE_GPU_INDEX"),
               gpu_uuid=os.environ.get("CUDA_VISIBLE_DEVICES"), slot=os.environ.get("ICL_STATE_SLOT"),
               checked_at_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())))
    if level != "normal":
        print("Deferring for host headroom:", ", ".join(reasons), flush=True)
    return level


def supervise(phase):
    camera_lock = CAMERA / "pipeline.lock"
    if os.environ.get("ICL_STATE_SLOT") == "training" and camera_lock.exists():
        with camera_lock.open("rb") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                print("Yielding the primary slot between active camera stages.", flush=True)
                return 75
    allowed = sorted(os.sched_getaffinity(0))
    camera_cpus = set(read_status(CAMERA).get("cpu_ids", []))
    ordered = list(dict.fromkeys(cpu_pool(os.environ["CUDA_VISIBLE_DEVICES"]) + allowed))
    cpus = ([cpu for cpu in ordered if cpu not in camera_cpus] or ordered)[:2]
    os.sched_setaffinity(0, cpus)
    if resources(phase, cpus) != "normal":
        return 75
    process = subprocess.Popen([sys.executable, "-u", __file__, "work", phase])
    interrupted = False

    def terminate(signum, frame):
        nonlocal interrupted
        interrupted = True
        if process.poll() is None:
            process.terminate()

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, terminate)
    try:
        while True:
            try:
                code = process.wait(timeout=25)
                return 75 if interrupted else code
            except subprocess.TimeoutExpired:
                if resources(phase, cpus, process.pid) != "normal":
                    return 75
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "guard", "work"))
    parser.add_argument("phase", nargs="?", choices=PHASES)
    args = parser.parse_args()
    if args.action == "plan":
        print("\n".join(PHASES))
    elif args.phase is None:
        parser.error("a phase is required")
    elif args.action == "guard":
        raise SystemExit(supervise(args.phase))
    else:
        work(args.phase)

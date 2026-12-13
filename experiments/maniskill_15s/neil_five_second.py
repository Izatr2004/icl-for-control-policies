"""Train Neil's five-second native camera PPO recipe and score the untouched actor at both deadlines."""
import fcntl
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from neil_camera_resources import cpu_pool, host_sample, pressure_level

ROOT = Path("runs/maniskill-neil-camera-5s-native")
INITIAL = Path("runs/maniskill-branch-ppo/camera/stage-0/from-0000-try-000/ckpt_1.pt")
TARGET = 488  # 49,971,200 native transitions, matching the size of Jimmy's original state run.
BATCH = 102400
SCREEN, CONFIRM, TEST = 218107, 716533, 921017
HERE = Path(__file__).resolve()


def write(name, value):
    path = ROOT / name
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def one_gpu(phase):
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = env["CUDA_VISIBLE_DEVICES"].split(",")[0]
    subprocess.run([sys.executable, "-u", str(HERE), phase], env=env, check=True)


def initial_path():
    if INITIAL.is_file() and Path(str(INITIAL) + ".optim").is_file():
        return INITIAL
    return ROOT / "initial.pt"


def initialize():
    import gymnasium as gym
    import torch
    from mani_skill.utils.wrappers.flatten import FlattenRGBDObservationWrapper
    from neil_camera_distributed import Agent, save_pair
    from task import BRANCH_ENV_ID
    torch.manual_seed(2)
    env = gym.make(BRANCH_ENV_ID, obs_mode="rgb", num_envs=4, sim_backend="physx_cuda",
                   control_mode="pd_joint_delta_pos")
    try:
        env = FlattenRGBDObservationWrapper(env, rgb=True, depth=False, state=True)
        obs, _ = env.reset(seed=2)
        actor = Agent(env, obs)
        optimizer = torch.optim.Adam(actor.parameters(), lr=.0003, eps=1e-5)
        save_pair(ROOT / "initial.pt", actor, optimizer)
    finally:
        env.close()


def state():
    p = ROOT / "progress.json"
    return json.loads(p.read_text()) if p.exists() else dict(updates=0, checkpoint=str(initial_path()))


def score(final):
    import torch
    from evaluate import evaluate
    from task import NEIL_15S_ENV_ID
    torch.backends.cuda.matmul.allow_tf32 = False
    args = dict(env_id=NEIL_15S_ENV_ID, horizon=300, score_steps=(100, 300))
    current = state()
    p = ROOT / "validation.json"
    rows = json.loads(p.read_text()) if p.exists() else []
    if not any(row["updates"] == current["updates"] for row in rows):
        row, = evaluate("camera", [Path(current["checkpoint"])], 32, SCREEN, **args)
        rows.append(dict(**row, updates=current["updates"]))
        write("validation.json", rows)
    if not final:
        return
    offsets = {row["checkpoint"]: row["updates"] for row in rows}
    def rank(row):
        counts = row["overall"]
        return (counts["finished_15s"], counts["reached_15s"], counts["finished_5s"],
                counts["reached_5s"], offsets[row["checkpoint"]])
    top = [Path(row["checkpoint"]) for row in sorted(rows, key=rank, reverse=True)[:3]]
    latest = Path(current["checkpoint"])
    if latest not in top:
        top.append(latest)
    confirmation = evaluate("camera", top, 100, CONFIRM, **args)
    selected = max(confirmation, key=rank)
    if current["updates"] < TARGET and selected["overall"]["finished_15s"] <= 320:
        return
    write("selected.json", selected)
    from neil_camera_repair import compare_test_starts
    difference = compare_test_starts(TEST)
    result, = evaluate("camera", [Path(selected["checkpoint"])], 100, TEST, record_trials=True, **args)
    jimmy = Path("runs/maniskill-branch-ppo/jimmy-reference/reference.pt")
    state_ref, = evaluate("state", [jimmy], 100, TEST, record_trials=True, **args)
    controls = []
    pilot_file = Path("runs/maniskill-neil-camera-repair/evaluation.json")
    if pilot_file.is_file():
        from neil_camera_precision import PrecisionActor
        for reference in json.loads(pilot_file.read_text())["test_profiles"]:
            weight = Path(reference["checkpoint"])
            keys = torch.load(weight, map_location="cpu", weights_only=True).keys()
            factory = PrecisionActor if "parent.actor_logstd" in keys else None
            row, = evaluate("camera", [weight], 100, TEST, camera_factory=factory, record_trials=True, **args)
            controls.append(dict(**row, variant=reference["variant"]))
    write("evaluation.json", dict(train_steps=100, eval_steps=300, control_hz=20,
          validation_seed=SCREEN, confirmation_seed=CONFIRM, test_seed=TEST,
          selected=selected["checkpoint"], confirmation=confirmation, test=result, test_jimmy=state_ref, test_camera_references=controls,
          max_initial_state_difference=difference, passed=result["overall"]["finished_15s"] > 320))


def next_chunk():
    from branch_ppo import checkpoints
    from neil_camera_15s import STAGES
    import torch

    if (ROOT / "evaluation.json").exists():
        return
    initial = initial_path()
    if not initial.is_file() or not Path(str(initial) + ".optim").is_file():
        one_gpu("initialize")
    initial_optim = torch.load(str(initial) + ".optim", weights_only=True, map_location="cpu")
    if initial_optim["state"]:
        raise RuntimeError("Expected a random pre-update parent with empty Adam state")
    write("config.json", dict(
          recipe_url="https://github.com/Izatr2004/icl-for-control-policies/blob/e2dc3a3a89be82be1655b4a4a77762b8924c28ad/Train_PushT_RGB_VarGoal_PPO_Long.ipynb",
          maniskill_commit=subprocess.check_output(["git","-C",".local/ManiSkill","rev-parse","HEAD"],text=True).strip(),
          packages={name: version(name) for name in ("torch", "mani-skill", "sapien")},
          environment="PushTVarGoalBranch5s-v1", test_environment="PushTVarGoalNeil15s-v1",
          training_steps=100, evaluation_steps=[100,300], control_hz=20, quadrants=[1,2,3,4],
          actor="ManiSkill ppo_rgb.Agent", rgb_shape=[128,128,3], numeric_inputs=24, action_dim=7,
          initialization=str(initial), initialization_sha256=hashlib.sha256(initial.read_bytes()).hexdigest(),
          parent_completed_optimizer_updates=0, learning_rate=.0003, gamma=.99, seed=2,
          envs=1024, rollout_steps=100, minibatches=32, epochs=8, target_kl=.2,
          reset_on_success_during_training=True, native_reward="normalized_dense",
          evaluation="deterministic camera actor called every step through 300; native overlap >= .90",
          max_transitions=TARGET*BATCH, screen_seed=SCREEN, confirmation_seed=CONFIRM, test_seed=TEST))
    record = state()
    # Recover a fully published checkpoint if the watchdog interrupted the worker before scoring.
    latest = 0
    parent = initial
    for k, offset in ((0, 0), (1, STAGES[0][0])):
        saved = checkpoints(ROOT / f"stage-{k}", STAGES[k][0])
        for n, file in saved.items():
            if latest < offset+n <= TARGET:
                latest, parent = offset+n, file
    if latest < record["updates"]:
        raise RuntimeError("Saved native PPO progress has no matching model and optimizer")
    if latest > record["updates"]:
        write("progress.json", dict(updates=latest, transitions=latest*BATCH, checkpoint=str(parent)))
    if latest and latest % 50 == 0:
        one_gpu("screen")
    if latest >= TARGET:
        one_gpu("final")
        return
    k = 0 if latest < STAGES[0][0] else 1
    completed = latest if k == 0 else latest - STAGES[0][0]
    stop = min(TARGET, (latest//50+1)*50, STAGES[0][0] if k == 0 else TARGET)
    directory = ROOT / f"stage-{k}"
    directory.mkdir(exist_ok=True)
    out = directory / f"from-{completed:04d}-try-{len(list(directory.glob('from-*-try-*'))):03d}"
    count = len(os.environ["CUDA_VISIBLE_DEVICES"].split(","))
    common = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nnodes=1", f"--nproc-per-node={count}"]
    cmd = [*common, str(HERE.with_name("neil_camera_distributed.py")), "--checkpoint", str(parent),
           "--out", str(out), "--stage", str(k), "--completed", str(completed), "--updates", str(stop-latest),
           "--horizon", "100", "--interval", "5", "--save-chunk"]
    print(f"Five-second native PPO, updates {latest} to {stop} on {count} GPUs", flush=True)
    subprocess.run(cmd, check=True)
    found = checkpoints(directory, STAGES[k][0])
    end = completed + stop-latest
    if end not in found:
        raise RuntimeError("The native PPO chunk did not publish both weights and optimizer")
    write("progress.json", dict(updates=stop, transitions=stop*BATCH, checkpoint=str(found[end])))
    one_gpu("screen")
    rows = json.loads((ROOT/"validation.json").read_text())
    if stop == TARGET or any(r["updates"] == stop and r["overall"]["finished_15s"] > .80 * r["overall"]["episodes"]
                            for r in rows):
        one_gpu("final")


def belongs_to_worker(pid, ancestor):
    while pid > 1:
        if pid == ancestor:
            return True
        try:
            # torchrun gives ranks their own process groups; ownership follows the parent tree.
            pid = int(Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1].split()[1])
        except (FileNotFoundError, ProcessLookupError):
            return True
    return False


def worker_processes(ancestor):
    result = []
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            pid = int(proc.name)
            if proc.stat().st_uid == os.getuid() and belongs_to_worker(pid, ancestor):
                birth = int((proc / "stat").read_text().rsplit(") ", 1)[1].split()[19])
                result.append((pid, birth, "PPO"))
        except (OSError, IndexError, ValueError):
            continue
    return result


def gpu_others(devices, group):
    for gpu in devices.split(","):
        pids = subprocess.check_output(["nvidia-smi", "-i", gpu, "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
                                       text=True, timeout=8).splitlines()
        for pid in pids:
            if pid.strip().isdigit():
                try:
                    if not belongs_to_worker(int(pid), group):
                        return True
                except ProcessLookupError:
                    pass
    return False


def guard():
    devices = os.environ["CUDA_VISIBLE_DEVICES"]
    cpus = cpu_pool(devices)[:2 * len(devices.split(","))]
    os.sched_setaffinity(0, cpus)
    def safe(group=None):
        sample = host_sample(worker_processes(group) if group is not None else ())
        if group is None:
            sample.pop("job_cpu_equivalents", None)
        level, why = pressure_level(sample)
        try:
            if gpu_others(devices, group):
                level, why = "hold", [*why, "another compute process occupies an assigned GPU"]
        except (OSError, subprocess.SubprocessError) as err:
            level, why = "hold", [*why, str(err)]
        write("resources.json", dict(**sample, level=level, reasons=why, devices=devices, cpu_ids=cpus, at=time.time()))
        return level == "normal"
    if not safe():
        return 75
    proc = subprocess.Popen([sys.executable, "-u", str(HERE), "work"], start_new_session=True)
    def leave(signum, frame):
        raise SystemExit(75)
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, leave)
    started = time.time()
    try:
        while True:
            try:
                return proc.wait(timeout=25)
            except subprocess.TimeoutExpired:
                if not safe(proc.pid):
                    return 75
                last_output = max(started, (ROOT / "pipeline.log").stat().st_mtime)
                if time.time() - last_output > 12 * 60:
                    print("Restarting the unresponsive native PPO worker from its last checkpoint", flush=True)
                    return 1
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()


def watchdog(action):
    from neil_camera_watchdog import schedule
    enabled = ROOT / "watchdog.enabled"
    def install(on):
        schedule(on, script=HERE, run=ROOT.resolve(), action="watch", marker="icl-neil-native-five-watchdog")
    if action == "enable-watchdog":
        if (ROOT / "evaluation.json").is_file():
            return
        enabled.touch()
        install(True)
        return
    if action == "disable-watchdog" or (ROOT / "evaluation.json").exists() or (ROOT / "launcher-failed").exists():
        install(False)
        enabled.unlink(missing_ok=True)
        return
    if not enabled.is_file():
        return
    with (ROOT / "pipeline.lock").open("a") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
    session = f"icl-neil-five-recovery-{time.time_ns()}"
    subprocess.run(["tmux", "new-session", "-d", "-s", session, "-c", str(HERE.parents[2]),
                    "bash experiments/maniskill_15s/run_neil_five_second.sh"], check=True)
    print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "resumed native camera PPO", flush=True)


if __name__ == "__main__":
    os.chdir(HERE.parents[2])
    ROOT.mkdir(exist_ok=True)
    phase = sys.argv[1]
    if phase in ("enable-watchdog", "disable-watchdog", "watch"):
        watchdog(phase)
    elif phase == "guard":
        sys.exit(guard())
    elif phase == "initialize":
        initialize()
    elif phase == "work":
        next_chunk()
    elif phase in ("screen", "final"):
        score(phase == "final")
    else:
        raise SystemExit(f"Unknown training phase {phase}")

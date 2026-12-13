"""Recover the 15-second ManiSkill camera teacher using Clifford's user cron."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import select
import shlex
import signal
import subprocess
import time

from neil_camera_resources import observe


HERE = Path(__file__).resolve()
REPO = HERE.parents[2]
RUN = REPO / "runs/maniskill-neil-camera-15s"
LAUNCHER = HERE.with_name("run_neil_camera_15s.sh")
ENTRY = HERE.with_name("neil_camera_15s.py")
DISTRIBUTED = HERE.with_name("neil_camera_distributed.py")
TRAIN_TIMEOUT = 15 * 60
EVAL_TIMEOUT = 30 * 60


def log(message):
    with (RUN / "watchdog.log").open("a") as stream:
        print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), message, file=stream)


def schedule(enable, *, script=HERE, run=RUN, action="check", marker="icl-neil-camera-15s-watchdog"):
    command = shlex.join(["/usr/bin/python3", str(script), action])
    entry = f"* * * * * {command} >> {shlex.quote(str(run / 'watchdog.log'))} 2>&1"
    entry = entry.replace("%", r"\%") + " # " + marker
    env = {**os.environ, "LC_ALL": "C"}
    existing = subprocess.run(["crontab", "-l"], capture_output=True, text=True, env=env)
    if existing.returncode and not (existing.returncode == 1 and "no crontab for" in existing.stderr):
        raise RuntimeError(existing.stderr.strip() or "Could not read the user crontab")
    lines = existing.stdout.splitlines(keepends=True)
    matches = [line for line in lines if line.rstrip("\r\n") == entry]
    if len(matches) == int(enable):
        return
    updated = "".join(line for line in lines if line not in matches)
    if enable:
        if updated and not updated.endswith("\n"):
            updated += "\n"
        updated += entry + "\n"
    subprocess.run(["crontab", "-"], input=updated, text=True, check=True, env=env)


def workspace_path(argument):
    return Path(os.path.normpath(REPO / argument))


def worker(pid):
    """Match this user's production Python entry points, including orphaned torch ranks."""
    proc = Path("/proc") / str(pid)
    try:
        if proc.stat().st_uid != os.getuid():
            return None
        if os.readlink(proc / "cwd") != str(REPO):
            return None
        argv = [os.fsdecode(a) for a in (proc / "cmdline").read_bytes().split(b"\0") if a]
        if len(argv) < 3 or not Path(argv[0]).name.startswith("python") or "--benchmark" in argv:
            return None
        args = argv[1:]
        if args[0] == "-u":
            args = args[1:]
        if len(args) >= 2 and workspace_path(args[0]) == ENTRY and args[1] in ("train", "parallel-stage", "preflight", "score"):
            phase = "training" if args[1] in ("train", "parallel-stage") else args[1]
        else:
            if args[:2] == ["-m", "torch.distributed.run"]:
                args = next((args[i:] for i, a in enumerate(args[2:], 2) if workspace_path(a) == DISTRIBUTED), [])
            if not args or workspace_path(args[0]) != DISTRIBUTED or "--out" not in args:
                return None
            output = workspace_path(args[args.index("--out") + 1])
            if output.parent.parent != RUN / "camera" or not output.parent.name.startswith("stage-") or not output.name.startswith("from-"):
                return None
            phase = "training"
        start_ticks = int((proc / "stat").read_text().rsplit(") ", 1)[1].split()[19])
        return pid, start_ticks, phase
    except (FileNotFoundError, PermissionError, ProcessLookupError, IndexError):
        return None


def pipeline_locked():
    with (RUN / "pipeline.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def last_activity(phase):
    if phase == "training":
        camera = RUN / "camera"
        # Distributed updates publish progress atomically. The single-GPU trainer saves Adam every five updates.
        files = [*camera.glob("stage-*/from-*/progress.json"), *camera.glob("stage-*/from-*/*.pt.optim")]
    else:
        files = [RUN / "pipeline.log"]
    return max((p.stat().st_mtime for p in files if p.is_file()), default=0)


def stop_workers(workers):
    # pidfds pin the verified identities even if a process exits and Linux later reuses its PID.
    handles = []
    pending = set()
    poll = select.poll()
    try:
        for info in workers:
            try:
                fd = os.pidfd_open(info[0])
            except ProcessLookupError:
                continue
            handles.append(fd)
            if worker(info[0]) != info:
                continue
            try:
                signal.pidfd_send_signal(fd, signal.SIGTERM)
                poll.register(fd, select.POLLIN)
                pending.add(fd)
            except ProcessLookupError:
                continue
        deadline = time.monotonic() + 10
        while pending and time.monotonic() < deadline:
            for fd, _ in poll.poll(max(1, int((deadline - time.monotonic()) * 1000))):
                poll.unregister(fd)
                pending.discard(fd)
        for fd in pending:
            try:
                signal.pidfd_send_signal(fd, signal.SIGKILL)
            except ProcessLookupError:
                pass
    finally:
        for fd in handles:
            os.close(fd)


def save(state, phase):
    if state.get("phase") != phase:
        log(phase)
    state.update(phase=phase, checked_at_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    temp = RUN / "watchdog.json.tmp"
    temp.write_text(json.dumps(state, indent=2) + "\n")
    temp.replace(RUN / "watchdog.json")


def check():
    enabled = RUN / "watchdog.enabled"
    if not enabled.exists():
        return
    try:
        state = json.loads((RUN / "watchdog.json").read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        state = {}
    if (RUN / "evaluation.json").is_file() and (RUN / "evaluation.json").stat().st_size:
        schedule(False)
        enabled.unlink(missing_ok=True)
        save(state, "evaluation complete")
        return
    now = time.time()
    workers = [w for p in Path("/proc").iterdir() if p.name.isdecimal() and (w := worker(int(p.name)))]
    resources = observe(RUN, workers, worker)
    mode = resources["mode"]
    if mode != state.get("resource_mode"):
        log(f"Host resource mode {mode}, CPU IDs {resources['cpu_ids']}, reasons {resources['reasons']}")
    state["resource_mode"] = mode
    if mode == "hold":
        # The persisted hold also blocks any single-GPU fallback in an already running launcher.
        if workers:
            stop_workers(workers)
        save(state, "paused for host headroom")
        return
    if workers:
        pid, start_ticks, phase = min(workers, key=lambda w: (w[1], w[0]))
        identity = f"{pid}/{start_ticks}"
        if identity != state.get("worker"):
            state.update(worker=identity, observed_since=now)
        activity = max(state["observed_since"], last_activity(phase))
        state["seconds_without_progress"] = int(max(0, now - activity))
        if now - activity >= (TRAIN_TIMEOUT if phase == "training" else EVAL_TIMEOUT):
            log(f"Recovering stalled {phase} after {state['seconds_without_progress']} seconds, PIDs {[w[0] for w in workers]}")
            stop_workers(workers)
            save(state, "waiting for restart after a stall")
        else:
            if now - state["observed_since"] >= TRAIN_TIMEOUT and now - activity < TRAIN_TIMEOUT:
                state["consecutive_launches"] = 0
            save(state, phase)
        return
    state.pop("worker", None)
    state.pop("observed_since", None)
    state.pop("seconds_without_progress", None)
    if mode != "normal":
        save(state, "waiting for host headroom")
        return
    if pipeline_locked():
        save(state, "launcher active or waiting for resources")
        return
    if now < state.get("retry_after", 0):
        save(state, "waiting to retry")
        return
    attempts = state.get("consecutive_launches", 0) + 1
    delay = min(15, 2 ** min(4, attempts - 1)) * 60
    state.update(consecutive_launches=attempts, retry_after=int(now + delay))
    save(state, "restarting launcher")
    session = f"camera-ppo-recovery-{time.time_ns()}"
    command = "exec " + shlex.join(["/usr/bin/bash", str(LAUNCHER)])
    subprocess.run(["tmux", "-L", "icl-neil-15s", "new-session", "-d", "-s", session, "-c", str(REPO), command],
                   check=True, cwd=REPO)
    log(f"Started {session} through the checkpoint-resuming GPU launcher")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("enable", "disable", "check", "status"))
    action = parser.parse_args().action
    if action == "status":
        print((RUN / "watchdog.json").read_text().strip())
        return
    RUN.mkdir(parents=True, exist_ok=True)
    with (RUN / "watchdog.lock").open("a") as lock:
        flags = fcntl.LOCK_EX | (fcntl.LOCK_NB if action == "check" else 0)
        try:
            fcntl.flock(lock, flags)
        except BlockingIOError:
            return
        enabled = RUN / "watchdog.enabled"
        if action == "disable":
            enabled.unlink(missing_ok=True)
            schedule(False)
            save({}, "disabled")
            return
        if action == "enable":
            schedule(True)
            enabled.touch()
        check()


if __name__ == "__main__":
    main()

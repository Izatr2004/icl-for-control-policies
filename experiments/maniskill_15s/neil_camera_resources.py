"""Host headroom and aggregate CPU affinity for the Neil camera PPO job on Linux."""
import json
import os
from pathlib import Path
import time


NORMAL_CPUS, THROTTLED_CPUS = 8, 2
SAMPLE_SECONDS = 1
RUN = Path(__file__).resolve().parents[2] / "runs/maniskill-neil-camera-15s"


def cpu_ticks(workers):
    lines = Path("/proc/stat").read_text().splitlines()
    values = [int(v) for v in lines[0].split()[1:9]]
    jobs = {}
    for pid, birth, _ in workers:
        try:
            stat = (Path("/proc") / str(pid) / "stat").read_text().rsplit(") ", 1)[1].split()
        except (FileNotFoundError, ProcessLookupError):
            continue
        if int(stat[19]) == birth:
            jobs[pid] = int(stat[11]) + int(stat[12])
    cpus = sum(line.startswith("cpu") and line[3:4].isdigit() for line in lines)
    return sum(values), values[3], values[4], cpus, jobs


def pressure(kind, row):
    try:
        lines = (Path("/proc/pressure") / kind).read_text().splitlines()
    except FileNotFoundError:
        return None
    for line in lines:
        name, *fields = line.split()
        if name == row:
            return float(dict(field.split("=") for field in fields)["avg10"])
    return None


def host_sample(workers=()):
    start = time.monotonic()
    a = cpu_ticks(workers)
    time.sleep(SAMPLE_SECONDS)
    b = cpu_ticks(workers)
    elapsed = time.monotonic() - start
    total = b[0] - a[0]
    if total <= 0 or not b[3]:
        raise ValueError("Host CPU counters did not advance")
    idle = 100 * (b[1] - a[1]) / total
    iowait = 100 * (b[2] - a[2]) / total
    job_ticks = sum(b[4][pid] - ticks for pid, ticks in a[4].items() if pid in b[4])
    mem = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
    available, capacity = (int(mem[key].split()[0]) for key in ("MemAvailable", "MemTotal"))
    return dict(logical_cpus=b[3], load_1m=round(os.getloadavg()[0], 2),
                idle_pct=round(idle, 2), busy_pct=round(100-idle-iowait, 2),
                cpu_psi10=pressure("cpu", "some"), memory_full_psi10=pressure("memory", "full"),
                available_gib=round(available / 2**20, 2), available_pct=round(100*available/capacity, 2),
                job_cpu_equivalents=round(job_ticks / os.sysconf("SC_CLK_TCK") / elapsed, 2))


def pressure_level(sample):
    load = sample["load_1m"] / sample["logical_cpus"]
    idle, avail = sample["idle_pct"], sample["available_pct"]
    cpu_psi, mem_psi = sample["cpu_psi10"] or 0, sample["memory_full_psi10"] or 0
    for level, checks in (
        ("hold", ((load >= .90, "load ≥90% of CPU count"), (idle <= 5, "CPU idle ≤5%"),
                  (cpu_psi >= 25, "CPU pressure ≥25%"), (avail <= 5, "available RAM ≤5%"),
                  (mem_psi >= 2, "memory full pressure ≥2%"))),
        ("throttle", ((load >= .625, "load ≥62.5% of CPU count"), (idle < 20, "CPU idle <20%"),
                      (cpu_psi >= 10, "CPU pressure ≥10%"), (avail < 10, "available RAM <10%"),
                      (mem_psi >= .5, "memory full pressure ≥0.5%"))),
    ):
        reasons = [message for active, message in checks if active]
        if reasons:
            return level, reasons
    return "normal", []


def next_mode(previous, level, now):
    prior = previous.get("mode", "normal")
    if level != "normal":
        return ("hold" if "hold" in (level, prior) else "throttle"), 0, 0
    if prior == "normal":
        return "normal", 0, 0
    last, count = previous.get("last_clear_check", 0), previous.get("clear_checks", 0)
    if not count or not 0 <= now - last <= 90:
        count, last = 1, now
    elif now - last >= 50:
        count, last = count + 1, now
    return ("normal" if count >= 3 else prior), count, last


def cpu_list(spec):
    result = set()
    for entry in spec.strip().split(","):
        low, _, high = entry.partition("-")
        result.update(range(int(low), int(high or low) + 1))
    return result


def cpu_pool(devices):
    allowed = os.sched_getaffinity(0)
    local = set()
    uuids = set(devices.split(","))
    if devices:
        for info in Path("/proc/driver/nvidia/gpus").glob("*/information"):
            try:
                fields = dict(line.split(":", 1) for line in info.read_text().splitlines() if ":" in line)
                if fields.get("GPU UUID", "").strip() in uuids:
                    cpus = Path("/sys/bus/pci/devices") / info.parent.name / "local_cpulist"
                    local.update(cpu_list(cpus.read_text()))
            except (OSError, ValueError):
                continue
    topology = []
    for cpu in allowed:
        base = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        try:
            core, package = (int((base / name).read_text()) for name in ("core_id", "physical_package_id"))
        except (OSError, ValueError):
            core, package = cpu, 0
        topology.append((cpu not in local, core, package, cpu))
    ordered, siblings, used = [], [], set()
    for _, core, package, cpu in sorted(topology):
        (siblings if (core, package) in used else ordered).append(cpu)
        used.add((core, package))
    return (ordered + siblings)[:NORMAL_CPUS]


def reserved_devices(workers):
    for pid, _, _ in workers:
        try:
            items = (Path("/proc") / str(pid) / "environ").read_bytes().split(b"\0")
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
        for item in items:
            if item.startswith(b"CUDA_VISIBLE_DEVICES="):
                return os.fsdecode(item.split(b"=", 1)[1])
    return ""


def limit_threads(workers, cpus, identify):
    target = set(cpus)
    checked = 0
    errors = []
    for info in workers:
        if identify(info[0]) != info:
            continue
        for thread in (Path("/proc") / str(info[0]) / "task").glob("[0-9]*"):
            tid = int(thread.name)
            try:
                if os.sched_getaffinity(tid) != target:
                    if not thread.exists():
                        continue
                    os.sched_setaffinity(tid, target)
                checked += 1
            except ProcessLookupError:
                continue
            except OSError as err:
                errors.append(f"Could not cap thread {tid}: {err}")
    return checked, errors


def read_status(run):
    try:
        return json.loads((run / "resources.json").read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def observe(run, workers, identify):
    previous = read_status(run)
    try:
        metrics = host_sample(workers)
        level, reasons = pressure_level(metrics)
    except (OSError, ValueError) as err:
        metrics = {}
        level, reasons = "throttle", [f"Host telemetry unavailable: {err}"]
    now = time.time()
    mode, clears, last = next_mode(previous, level, now)
    pool = cpu_pool(reserved_devices(workers))
    # Cap the entire job on one shared mask, including NCCL and simulator helper threads.
    cpus = pool if mode == "normal" else pool[:THROTTLED_CPUS]
    count, errors = limit_threads(workers, cpus, identify)
    if errors:
        mode, clears, last = "hold", 0, 0
        reasons.extend(errors)
    report = dict(**metrics, mode=mode, measured_level=level, reasons=reasons, cpu_ids=cpus,
                  threads_checked=count, clear_checks=clears, last_clear_check=last,
                  checked_at_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)))
    tmp = run / "resources.json.tmp"
    tmp.write_text(json.dumps(report, indent=2) + "\n")
    tmp.replace(run / "resources.json")
    with (run / "resource-history.jsonl").open("a") as history:
        print(json.dumps(report, separators=(",", ":")), file=history)
    return report


def prepare_stage():
    """Run before simulator and tensor libraries create their helper threads."""
    prior = read_status(RUN)
    if (RUN / "watchdog.enabled").exists() and prior.get("mode", "normal") != "normal":
        raise SystemExit(75)
    try:
        level, reasons = pressure_level(host_sample())
    except (OSError, ValueError) as err:
        level, reasons = "throttle", [str(err)]
    if level != "normal":
        print("Waiting for host headroom:", ", ".join(reasons), flush=True)
        raise SystemExit(75)
    os.sched_setaffinity(0, set(cpu_pool(os.environ.get("CUDA_VISIBLE_DEVICES", ""))))

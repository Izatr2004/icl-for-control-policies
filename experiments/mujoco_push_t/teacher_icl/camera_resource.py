"""Select a compatible backend for interrupted paired visual trials and CPU training."""
import json
import os
from pathlib import Path
import sys
import time


def cpu_headroom():
    affinity = os.sched_getaffinity(0)
    if os.getloadavg()[0] >= .625 * len(affinity):
        return False
    def ticks():
        samples = []
        for line in Path("/proc/stat").read_text().splitlines():
            name, *parts = line.split()
            if name.startswith("cpu") and name[3:].isdigit() and int(name[3:]) in affinity:
                values = list(map(int,parts[:8]))
                samples.append((sum(values), values[3]))
        return tuple(map(sum,zip(*samples)))
    total0,idle0 = ticks()
    time.sleep(.35)
    total1,idle1 = ticks()
    return total1>total0 and (idle1-idle0) / (total1-total0) >= .2


def partial_renderer(flag, stage):
    if stage == "train":
        return "any"
    if stage == "select":
        paths = sorted(flag.parent.glob("candidate-*-validation.json"))
        total = 4
    else:
        paths = [flag.with_suffix(".json")]
        total = 5
    by_seed = {}
    for path in paths:
        if not path.exists(): continue
        for row in json.loads(path.read_text())["rows"]:
            backend = "software" if row["renderer"] == "stock software EGL" else row["renderer_pci_bus"]
            by_seed.setdefault(row["seed"],[]).append(backend)
    for renderers in by_seed.values():
        if len(set(renderers))!=1:
            raise RuntimeError("Multiple stock renderers recorded for the same paired seed")
        if len(renderers) < total:
            return renderers[0]
    return "any"


if __name__ == "__main__":
    if sys.argv[1] == "train-headroom":
        raise SystemExit(0 if cpu_headroom() else 1)
    print(partial_renderer(Path(sys.argv[1]),sys.argv[2]))

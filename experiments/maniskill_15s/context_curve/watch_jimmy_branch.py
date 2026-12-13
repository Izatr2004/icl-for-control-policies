"""Look for a Run B teacher added to Jimmy's branch while the local run is pending."""
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import re
import time
import urllib.request
import zipfile

from fair_design import OUT, REPLICA, RUN_B
from jimmy_15s_teacher import INPUT, PIN, incoming
from protocol import write_json


API = "https://api.github.com/repos/Izatr2004/icl-for-control-policies/git"
STATUS = RUN_B / "branch_status.json"
RECEIPT = RUN_B / "github_receipt.json"


def fetch(path, limit):
    request = urllib.request.Request(API + path, headers={"User-Agent":"ICL-RunB-checkpoint"})
    with urllib.request.urlopen(request, timeout=20) as r:
        raw = r.read(limit+1)
    if len(raw) > limit:
        raise ValueError("Oversized GitHub response")
    return json.loads(raw)


def blob(entry):
    sha = entry["sha"]
    assert re.fullmatch("[0-9a-f]{40}", sha)
    data = fetch("/blobs/"+sha, 48*1024**2)
    payload = base64.b64decode(data["content"])
    assert len(payload) == entry["size"]
    assert hashlib.sha1(f"blob {len(payload)}\0".encode()+payload).hexdigest() == sha
    return payload


def select(entries):
    # Disambiguate Run A and B even if both are uploaded to the branch.
    assets = [i for i in entries if i["type"] == "blob" and i["path"].startswith("state_rl/")]
    def marked(s):
        s = s.lower()
        return bool(re.search(r"15[_ -]?s",s) and re.search(r"anneal|run[_ -]?b|15s[_ -]b\b|15s_b_",s))
    models = [i for i in assets if i["path"].endswith(".pt") and 400000 <= i["size"] <= 32*1024**2
              and "50m" not in i["path"].lower() and "const" not in i["path"].lower()
              and not re.search(r"/ckpt_(?!631\.pt$)\d+\.pt",i["path"])]
    explicit = [i for i in models if marked(i["path"]) and Path(i["path"]).name in ("teacher.pt","ckpt_631.pt")]
    for name in ("teacher.pt","ckpt_631.pt"):
        candidates = [i for i in explicit if Path(i["path"]).name == name]
        if len(candidates) == 1:
            return candidates[0]
    selections = []
    if models:
        for i in assets:
            if not i["path"].endswith("selection.json") or i["size"] > 1024**2:
                continue
            val = json.loads(blob(i))
            if Path(val.get("selected", "")).name == "ckpt_631.pt":
                selections.append(i["path"])
    matched = [i for i in models if i["path"][:-3]+"_selection.json" in selections]
    if len(matched) == 1:
        return matched[0]
    named = [i for i in models if marked(i["path"]) and "final_ckpt" not in i["path"]]
    if len(named) == 1:
        return named[0]
    if len(models) == len(selections) == 1:
        return models[0]
    return None


def check():
    info = fetch("/trees/jimmy-state-rl?recursive=1", 8*1024**2)
    if info.get("truncated"):
        raise ValueError("Incomplete branch tree")
    record = dict(checked_at=time.time(), branch="jimmy-state-rl", commit=info["sha"])
    model = select(info["tree"])
    if model is None:
        record["status"] = "waiting for Run B weights"
    else:
        payload = blob(model)
        dest = INPUT / "ckpt_631.pt"
        temp = INPUT / ".pending-github"
        temp.write_bytes(payload)
        if not zipfile.is_zipfile(temp):
            raise ValueError("The branch file is not a PyTorch weight archive")
        record.update(path=model["path"], blob=model["sha"], sha256=hashlib.sha256(payload).hexdigest())
        if not PIN.exists() and incoming() is None and not dest.exists():
            write_json(RECEIPT,record)
            # Only materialize the data file. Do not overwrite a supplied checkpoint.
            os.link(temp,dest)
            temp.unlink()
            record["status"] = "queued original for validation"
        else:
            record["status"] = "preserved existing input"
    write_json(STATUS,record)
    print(record, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    while not PIN.exists() and not (OUT / REPLICA / "standardized_and_continuous.zip").exists():
        try:
            check()
        except (OSError, ValueError, KeyError, AssertionError) as exc:
            write_json(STATUS,dict(checked_at=time.time(),status="retry",error=str(exc)))
            if not args.watch:
                raise
        if not args.watch or RECEIPT.exists():
            break
        time.sleep(600)

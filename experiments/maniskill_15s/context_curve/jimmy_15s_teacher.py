"""Pin Jimmy's selected 15-second run B policy before collecting any new labels."""
import hashlib
import io
import json
import os
import sys
import zipfile
from pathlib import Path

from fair_design import JIMMY_15S, OUT, RUN_B, STATE_15S
from protocol import JIMMY, write_json


COMMIT = "161d2955ab8a7434942a91355829a723d265429f"
KAGGLE_RUN = "train-pusht-state-ppo-15s-anneal"
SHARED_NAME = "teacher_15s_B_anneal_ckpt631.pt"
SHARED_SHA256 = "3738a56bf659fd79883ce624bf9933e8e6911e569123f19a2a9df949fb9870bb"
INPUT = RUN_B / "input"
REQUEST = RUN_B / "request.json"
PIN = RUN_B / "teacher.json"
REJECTED = RUN_B / "rejected_input.json"


def register():
    INPUT.mkdir(parents=True, exist_ok=True)
    write_json(REQUEST, dict(source=JIMMY_15S, github_commit=COMMIT, kaggle_run=KAGGLE_RUN,
               selected_checkpoint="ckpt_631.pt", incoming_files=["teacher.pt", "ckpt_631.pt", "*.zip"],
               protocol="shared fair-curve20, all 3 student seeds, 0 through 20 nudges and continuous approach"))


def incoming():
    for path in (INPUT / "ckpt_631.pt", INPUT / "teacher.pt", *sorted(INPUT.glob("*.zip"))):
        if path.is_file() and zipfile.is_zipfile(path):
            info = path.stat()
            key = [path.name, info.st_size, info.st_mtime_ns]
            if REJECTED.is_file() and json.loads(REJECTED.read_text())["input"] == key:
                continue
            return path, key
    return None


def waiting():
    if REQUEST.is_file() and not PIN.is_file():
        return [str(INPUT / "teacher.pt")]
    return []


def pinned(source=JIMMY_15S):
    if source not in STATE_15S:
        raise ValueError(source)
    record = json.loads((OUT / source / "teacher.json").read_text())
    if record["source"] != source or record["teacher_episode_seconds"] != 15:
        raise ValueError("Mismatched 15-second teacher")
    if source == JIMMY_15S and (record["sha256"] != SHARED_SHA256 or
                              record["selected_checkpoint"] != "ckpt_631.pt"):
        raise ValueError("This run is pinned to a different teacher. Use a fresh directory for Run B.")
    return record


def extract_checkpoint(path):
    if path.suffix == ".pt":
        if path.stat().st_size > 32 * 1024**2:
            raise ValueError("Unexpectedly large state PPO checkpoint")
        return path.read_bytes(), path.name
    # Resolve the selection record inside a Kaggle output. A ZIP of a whole
    # training run contains ckpt_631 even for the wrong, constant-LR run.
    with zipfile.ZipFile(path) as archive:
        found = []
        for item in archive.infolist():
            if not item.filename.endswith("eval/selection.json") or item.file_size > 1024**2:
                continue
            selection = json.loads(archive.read(item))
            if Path(selection["selected"]).name != "ckpt_631.pt":
                continue
            base = item.filename[:-len("eval/selection.json")]
            name = base + "teacher.pt"
            if name not in archive.namelist():
                continue
            if "test" in selection:
                rates = [(round(100*selection["test"][q]["success_once"]),
                          round(100*selection["test"][q]["success_at_end"])) for q in ("Q1","Q2","Q3","Q4")]
                if rates != [(100,69), (100,71), (96,67), (99,80)]:
                    continue
            found.append(name)
        if len(found) != 1:
            raise ValueError("Expected one matching Run B teacher.pt with eval/selection.json in this ZIP")
        name = found[0]
        if archive.getinfo(name).file_size > 32 * 1024**2:
            raise ValueError("Unexpectedly large state PPO checkpoint")
        return archive.read(name), name


def state_actor(payload, device):
    import torch
    from pusht_state_ppo import PPOActor
    state = torch.load(io.BytesIO(payload), weights_only=True, map_location="cpu")
    actor = PPOActor(31, 7)
    weights = {k: state[k] for k in actor.state_dict()}
    if not all(torch.isfinite(v).all().item() for v in weights.values()):
        raise ValueError("The state actor contains non-finite parameters")
    actor.load_state_dict(weights)
    return actor.to(device).eval()


def freeze(input_path=None):
    import torch
    if PIN.is_file():
        load_frozen("cpu")
        return
    if input_path is None:
        candidate = incoming()
    else:
        info = input_path.stat()
        candidate = (input_path, [input_path.name, info.st_size, info.st_mtime_ns])
    if candidate is None:
        raise SystemExit(75)
    path, key = candidate
    try:
        payload, member = extract_checkpoint(path)
        actor = state_actor(payload, "cpu")
        previous = state_actor(JIMMY.read_bytes(), "cpu")
        if all(torch.equal(a, b) for a, b in zip(actor.parameters(), previous.parameters())):
            raise ValueError("These are the earlier five-second PPO parameters")
        if hashlib.sha256(payload).hexdigest() != SHARED_SHA256:
            raise ValueError("Checkpoint does not match Jimmy's selected Run B ckpt_631.pt")
        selection = INPUT / "eval" / "selection.json"
        if selection.is_file() and Path(json.loads(selection.read_text())["selected"]).name != "ckpt_631.pt":
            raise ValueError("The Kaggle selection record selects a different checkpoint")
    except Exception as error:
        write_json(REJECTED, dict(input=key, error=str(error)))
        print("Waiting for a replacement run B checkpoint:", error, flush=True)
        raise SystemExit(75)
    digest = hashlib.sha256(payload).hexdigest()
    receipt = RUN_B / "github_receipt.json"
    github = json.loads(receipt.read_text()) if receipt.exists() else {}
    if github.get("sha256") != digest:
        github = {}
    relpath = Path("frozen") / (digest + ".pt")
    dest = RUN_B / relpath
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_suffix(f".{os.getpid()}.tmp")
    temp.write_bytes(payload)
    temp.replace(dest)
    write_json(PIN, dict(source=JIMMY_15S, github_commit=COMMIT, kaggle_run=KAGGLE_RUN,
               selected_checkpoint="ckpt_631.pt", received_as=path.name, member=member, sha256=digest,
               origin="Jimmy’s branch" if github else "Jimmy’s shared 15-second Run B checkpoint", github_artifact=github,
               shared_checkpoint_verified=True,
               selection_checked=path.suffix == ".zip" or selection.is_file(),
               file=str(relpath), teacher_episode_seconds=15))
    print("Pinned run B", digest, flush=True)


def load_frozen(device, source=JIMMY_15S):
    record = pinned(source)
    payload = (OUT / source / record["file"]).read_bytes()
    if hashlib.sha256(payload).hexdigest() != record["sha256"]:
        raise ValueError("The frozen PPO checkpoint differs from its recorded SHA-256")
    return state_actor(payload, device)


if __name__ == "__main__":
    if sys.argv[1:] == ["register"]:
        register()
    elif sys.argv[1:] == ["freeze"]:
        freeze()
    else:
        raise SystemExit("Use register or freeze")

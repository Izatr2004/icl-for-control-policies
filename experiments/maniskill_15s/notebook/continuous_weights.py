"""Prepare frozen checkpoints in independent, verifiable ZIPs."""
from pathlib import Path
import hashlib
import zipfile

DATA = Path('runs/maniskill-fair-curve20')
EVAL = Path('runs/maniskill-continuous-approach')
OUT = Path('runs/maniskill-colab-continuous')
ARMS = ('jimmy', 'camera', 'script')
SEEDS = (11, 29, 47)
HISTORY = Path("runs/maniskill-context20")

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def weights():
    OUT.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        for source in (*ARMS,"historical"):
            p = DATA/'models'/source/f'seed-{seed}'/'final.pt'
            if source=="historical":
                p=HISTORY/"models/jimmy"/f"seed-{seed}"/"best.pt"
            dst = OUT/f'{source}-{seed}.zip'
            if not dst.exists():
                tmp = dst.with_suffix('.tmp')
                with zipfile.ZipFile(tmp, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
                    z.write(p, p.as_posix())
                tmp.replace(dst)
            with zipfile.ZipFile(dst) as z:
                assert z.namelist() == [str(p)] and z.read(str(p)) == p.read_bytes()
            print(dst.name, dst.stat().st_size, sha(dst), flush=True)

if __name__=='__main__':
    weights()

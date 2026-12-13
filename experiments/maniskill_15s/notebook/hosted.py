"""Notebook launcher. Only the isolated Python interpreter imports the training stack."""
from pathlib import Path
import concurrent.futures
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import zipfile


FAIR = Path("runs/maniskill-fair-curve20")
APPROACH = Path("runs/maniskill-continuous-approach")
ORIGINAL, LOCAL = "jimmy-15s-b", "jimmy-15s-b-reproduction"
SEEDS = (11, 29, 47)
MS_COMMIT = "a4a4f9272ad64b1564035874b605ceb687b63ed8"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def copy_atomic(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name+".tmp")
    shutil.copyfile(src, tmp)
    tmp.replace(dst)


def atomic_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2)+"\n")
    tmp.replace(path)


def install(root, cache):
    """Use Jimmy's pinned baseline and Python 3.11, independent of the notebook kernel."""
    cache.mkdir(parents=True, exist_ok=True)
    venv = cache / "python311"
    py = venv / "bin/python"
    ms = cache / "ManiSkill"
    def run(*cmd):
        subprocess.run(list(map(str,cmd)), check=True)
    if not shutil.which("nvidia-smi"):
        raise RuntimeError("Choose a GPU runtime, then run all cells again.")
    run("nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv")
    if not (cache/"installed-v1").is_file() or not py.exists():
        if os.geteuid()==0:
            run("apt-get","update","-qq")
            run("apt-get","install","-y","-qq","libvulkan1","libvulkan-dev","libglvnd-dev","vulkan-tools")
        if not (ms/".git").exists():
            run("git","init","-q",ms)
        if not (ms/"examples/baselines/ppo/ppo.py").is_file():
            run("git","-C",ms,"fetch","-q","--depth=1","https://github.com/mani-skill/ManiSkill.git",MS_COMMIT)
            run("git","-C",ms,"checkout","-q","--detach",MS_COMMIT)
        assert subprocess.check_output(["git","-C",str(ms),"rev-parse","HEAD"], text=True).strip()==MS_COMMIT
        run(sys.executable,"-m","pip","install","-q","uv==0.9.11")
        if not py.exists():
            run(sys.executable,"-m","uv","venv","--python","3.11","--seed",venv)
        pip = [py,"-m","pip","install","--disable-pip-version-check","-q"]
        run(*pip,"torch==2.6.0","--index-url","https://download.pytorch.org/whl/cu124")
        # Keep the base notebook's Python and packages untouched.
        run(*pip,"-e",ms,"torch==2.6.0","numpy==1.26.4","opencv-python==4.11.0.86",
            "sapien==3.0.3","h5py","tensorboard","imageio[ffmpeg]","matplotlib","scipy",
            "transformers==4.49.0","tokenizers==0.21.4","tyro==1.0.17","gymnasium==1.4.0")
        (cache/"installed-v1").touch()
    dest = root / FAIR / LOCAL / "ppo.py"
    cfg = json.loads((dest.parent/"protocol.json").read_text())
    if not dest.exists():
        copy_atomic(ms/"examples/baselines/ppo/ppo.py", dest)
    assert sha(dest)==cfg["file_sha256"]["ppo.py"]
    for file, lib, vk in (("/usr/share/vulkan/icd.d/nvidia_icd.json","libGLX_nvidia.so.0",True),
                          ("/usr/share/glvnd/egl_vendor.d/10_nvidia.json","libEGL_nvidia.so.0",False)):
        path = Path(file)
        if not path.exists():
            icd = {"library_path":lib}
            if vk:
                icd["api_version"]="1.2.155"
            atomic_json(path, {"file_format_version":"1.0.0","ICD":icd})
        if vk:
            os.environ["VK_ICD_FILENAMES"]=str(path)
    return py


class Experiment:
    def __init__(self, root, py, backup=None, devices=("0",)):
        self.root = Path(root)
        self.py = Path(py)
        self.backup = Path(backup) if backup else None
        self.devices = tuple(devices)
        self.out = self.root / "exports"
        self.out.mkdir(exist_ok=True)
        self.logs = self.root / "logs"
        self.logs.mkdir(exist_ok=True)
        self.source = None
        self.lock = threading.Lock()
        self.sent = {}
        self.env = os.environ.copy()
        self.env.update(PYTHONPATH=str(self.root/"lib"),PYTHONUNBUFFERED="1",
            OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",
            NUMEXPR_NUM_THREADS="1",TOKENIZERS_PARALLELISM="false",MS_SKIP_ASSET_DOWNLOAD_PROMPT="1",
            MPLBACKEND="Agg",HF_HUB_OFFLINE="1")
        if self.backup:
            self.backup.mkdir(parents=True, exist_ok=True)
            self.restore()

    def folder(self, source=None):
        return self.root / FAIR / (source or self.source)

    def restore(self):
        # Restored files are data only. No Python modules or environment files are read from Drive.
        saved = self.backup/"resume"
        count=0
        if saved.is_dir():
            for p in saved.rglob("*"):
                if not p.is_file() or p.suffix not in {".pt",".optim",".json",".jsonl",".npz",".csv"}:
                    continue
                rel=p.relative_to(saved)
                if ".." in rel.parts or rel.parts[0]!="runs":
                    continue
                dest=self.root/rel
                if not dest.exists():
                    copy_atomic(p,dest)
                    count+=1
        print(f"Restored {count} checkpoint and result files.")

    def sync(self):
        if not self.backup:
            return
        with self.lock:
            files=[]
            for source in (LOCAL,ORIGINAL):
                d=self.folder(source)
                for pattern in ("runs/*/*.pt","runs/*/*.pt.optim","teacher.pt","teacher.json","attempts.jsonl",
                                "eval/*.json","frozen/*.pt"):
                    files.extend(d.glob(pattern))
                for prefix in ("models","evaluation","query","clips"):
                    d2=self.root/FAIR/prefix/source
                    files.extend(p for p in d2.glob("**/*") if p.is_file() and p.suffix in {".pt",".npz",".csv",".json"} and p.name!="progress.json")
                files.extend((self.root/APPROACH/"evaluation"/source).glob("**/*.npz"))
                files.extend((self.root/APPROACH/"demos"/source).glob("**/*.npz"))
            files += list(self.out.glob("*.zip"))
            for p in files:
                if not p.is_file():
                    continue
                st=p.stat()
                stamp=(st.st_size,st.st_mtime_ns)
                if self.sent.get(p)==stamp:
                    continue
                if p.suffix in (".pt",".optim",".zip",".npz") and not zipfile.is_zipfile(p):
                    continue
                if p.parent==self.out:
                    dst=self.backup/p.name
                else:
                    dst=self.backup/"resume"/p.relative_to(self.root)
                copy_atomic(p,dst)
                self.sent[p]=stamp

    def checkpoint(self):
        try:
            self.sync()
        except OSError as exc:
            print("Drive backup incomplete. Local files remain available.",exc,flush=True)

    def runtime(self):
        env = dict(self.env, CUDA_VISIBLE_DEVICES=",".join(self.devices))
        data = subprocess.check_output([self.py, "-c", RUNTIME_CHECK], cwd=self.root, env=env, text=True)
        record = json.loads(data.splitlines()[-1])
        assert len(record["gpus"])==len(self.devices)
        old=self.backup/"runtime.json" if self.backup else self.root/"runtime.json"
        if old.exists() and json.loads(old.read_text())["icl_precision"]!=record["icl_precision"]:
            raise ValueError("Choose the same GPU precision as the prior run, or change the run name for a fresh study.")
        atomic_json(self.root/"runtime.json",record)
        if self.backup:
            copy_atomic(self.root/"runtime.json",old)
        print(json.dumps(record,indent=2))

    def run(self, tool, *args, slot=0):
        label="-".join([tool,*map(str,args)]).replace("/","_")
        log=self.logs/(label+".log")
        cmd=[str(self.py),str(self.root/"lib"/(tool+".py")),*map(str,args)]
        env=dict(self.env,CUDA_VISIBLE_DEVICES=self.devices[slot])
        started=time.monotonic()
        print(f"GPU {self.devices[slot]}  |  {label}",flush=True)
        with log.open("w") as out:
            proc=subprocess.Popen(cmd,cwd=self.root,env=env,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
            try:
                while proc.poll() is None:
                    try:
                        proc.wait(timeout=60)
                    except subprocess.TimeoutExpired:
                        self.checkpoint()
                        tail=log.read_text(errors="replace").splitlines()
                        info=tail[-1][:160] if tail else "running"
                        if tool=="reproduce_jimmy" and args==("train",):
                            epochs=[int(m[1]) for line in tail if (m:=re.match(r"Epoch: (\d+),",line))]
                            if len(epochs)>=3:
                                rate=(len(epochs)-1)/(time.monotonic()-started)
                                remaining=(652-epochs[-1])/rate/60
                                info=f"update {epochs[-1]} / 651    about {remaining:.0f} min left in PPO training"
                        if tool=="fair_train":
                            p=self.root/FAIR/"models"/args[0]/f"seed-{args[1]}"/"progress.json"
                            if p.exists():
                                status=json.loads(p.read_text())
                                info=f"update {status['step']} / {status['total']}    {status['seconds_left']/60:.1f} min remaining"
                        print(f"{label}   {(time.monotonic()-started)/60:.1f} min   {info}",flush=True)
            finally:
                if proc.poll() is None:
                    os.killpg(proc.pid,signal.SIGTERM)
                    proc.wait(timeout=30)
                self.checkpoint()
        if proc.returncode:
            print(log.read_text(errors="replace")[-3400:])
            raise RuntimeError(f"{label} failed. Check {log}. Rerun the cell to resume.")

    def pack(self, name, paths):
        dest=self.out/name
        tmp=dest.with_suffix(".tmp")
        with zipfile.ZipFile(tmp,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=2) as z:
            for p,member in paths:
                if not p.is_file():
                    raise FileNotFoundError(p)
                z.write(p,member)
            z.write(self.root/"runtime.json","runtime.json")
        with zipfile.ZipFile(tmp) as z:
            assert z.testzip() is None
        tmp.replace(dest)
        self.checkpoint()
        print("Exported",dest,flush=True)
        return dest

    def teacher(self, original_file=""):
        original=self.folder(ORIGINAL)
        inbox=original/"input"
        inbox.mkdir(exist_ok=True,parents=True)
        if not (original/"teacher.json").is_file():
            if original_file:
                p=Path(original_file).expanduser()
                if not p.is_file() or (p.name not in ("teacher.pt","ckpt_631.pt") and p.suffix!=".zip"):
                    raise ValueError("Supply Jimmy’s original teacher.pt, ckpt_631.pt or Run B output ZIP.")
                copy_atomic(p,inbox/p.name)
            else:
                try:
                    self.run("watch_jimmy_branch")
                except RuntimeError:
                    print("Public branch check unavailable. Continuing with the embedded training recipe.")
            if any(p.suffix in (".pt",".zip") for p in inbox.iterdir()):
                self.run("jimmy_15s_teacher","freeze")
        self.source=ORIGINAL if (original/"teacher.json").is_file() else LOCAL
        d=self.folder()
        if self.source==LOCAL and not (d/"teacher.json").exists():
            self.run("reproduce_jimmy","preflight")
            final=d/"runs/vargoal_state_seed1_100M/final_ckpt.pt"
            if not final.exists() or not zipfile.is_zipfile(final):
                self.run("reproduce_jimmy","train")
            self.run("reproduce_jimmy","select")
        record=json.loads((d/"teacher.json").read_text())
        pt=d/record["file"]
        assert sha(pt)==record["sha256"] and record["source"]==self.source
        print("Teacher",record["origin"],record["selected_checkpoint"],record["sha256"])
        paths=[(pt,"teacher.pt"),(d/"teacher.json","teacher.json")]
        if self.source==LOCAL:
            paths += [(d/"eval/selection.json","eval/selection.json"),(d/"protocol.json","protocol.json")]
            test=record["held_out_test"]
            print("Mean teacher reach and finish", f"{test['mean_success_once']:.1%}",f"{test['mean_success_at_end']:.1%}")
        return self.pack("01_"+self.source+"_teacher.zip",paths)

    def collect(self):
        assert self.source
        for mode in ("training","clips","test"):
            self.run("fair_data",self.source,mode,0,1)

    def student(self, index, slot):
        seed=SEEDS[index]
        path=self.root/FAIR/"models"/self.source/f"seed-{seed}"
        if not (path/"final.pt").is_file():
            self.run("fair_train",self.source,seed,slot=slot)
        self.run("fair_eval",self.source,seed,0,1,slot=slot)
        assert len(list((self.root/FAIR/"evaluation"/self.source/f"seed-{seed}").glob("*/*.npz")))==48
        print("Finished standardized evaluation, seed",seed,flush=True)

    def students(self, first_only=False):
        flag="--reproduction" if self.source==LOCAL else "--run-b"
        tasks=[0] if first_only else [0,1,2]
        n=min(len(self.devices),len(tasks))
        def lane(slot):
            for i in tasks[slot::n]:
                self.student(i,slot)
                if i==0:
                    self.run("fair_report",flag,"first-seed",slot=slot)
                    self.pack("02_"+self.source+"_seed11.zip",[(self.folder()/"first-seed"/p,p) for p in
                             ("first_seed_figures.pdf","student_metrics.csv","success.png","distance.png")])
        with concurrent.futures.ThreadPoolExecutor(max_workers=n) as pool:
            list(pool.map(lane,range(n)))
        if first_only:
            return
        self.run("fair_report",flag)
        report=self.folder()/"report"
        self.pack("03_"+self.source+"_standardized.zip",[
            (report/"maniskill_icl_results.zip","full_metrics_and_graphs.zip"),
            (report/"maniskill_icl_figures.pdf","standardized.pdf"),
            *[(self.root/FAIR/"models"/self.source/f"seed-{s}"/"final.pt",f"student_{s}.pt") for s in SEEDS]])

    def continuous(self):
        for mode in ("approach","approach_extra"):
            self.run("fair_data",self.source,mode,0,1)
        jobs=[(s,p) for s in SEEDS for p in ("id","q4")]
        def lane(slot):
            for seed,split in jobs[slot::len(self.devices)]:
                self.run("approach_eval",self.source,seed,split,slot=slot)
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(self.devices)) as pool:
            list(pool.map(lane,range(len(self.devices))))
        self.run("approach_state_report",self.source)
        self.pack("04_"+self.source+"_continuous.zip",[
            (self.folder()/"standardized_and_continuous.zip","all_evaluations.zip"),
            (self.folder()/"continuous/continuous.pdf","continuous.pdf")])


RUNTIME_CHECK = """
import json, torch, numpy, transformers, importlib.metadata as m
from fair_train import make_model
assert torch.cuda.is_available(), 'A hosted NVIDIA GPU is required'
gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
modes=['BF16' if torch.cuda.get_device_capability(i)[0]>=8 else 'FP32' for i in range(len(gpus))]
assert len(set(modes))==1, 'Use a single GPU for mismatched devices'
print(json.dumps(dict(gpus=gpus,icl_precision=modes[0],packages={k:m.version(k) for k in
    ('torch','mani_skill','sapien','gymnasium','transformers','numpy')},
    reference='Archived camera and script students on Clifford used BF16. Notebook PPO uses FP32.')))
"""

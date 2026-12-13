"""Schedule CPU collection and independent GPU jobs on idle Clifford hardware."""
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import zipfile

from neil_camera_resources import cpu_pool, host_sample, pressure_level, next_mode
from protocol import COUNTS, NEIL, ROOT, write_json

HERE = Path(__file__).resolve().parent
SEEDS = (11, 29, 47)
CPU_WORKERS = 6
GPU_SHARDS = 6
EVAL_SHARDS = 6


def neil_ready():
    # A tensor checkpoint is a ZIP container. Wait for the central directory
    # so an in-progress upload cannot start the camera collectors.
    return NEIL.is_file() and zipfile.is_zipfile(NEIL)


def jobs():
    items = []
    def add(key, gpu, deps, *args):
        items.append((key, gpu, deps, [str(x) for x in args]))
    add("starts", False, [], "collect","starts")
    scripts = [f"script-{s}" for s in range(CPU_WORKERS)]
    for s,name in enumerate(scripts):
        add(name,False,[],"collect","script",s,CPU_WORKERS)
    add("pack",False,scripts,"collect","pack")
    add("fit-bc",True,["pack","starts"],"model_training","bc")
    for src in ("jimmy","neil","script","script_bc"):
        if src == "neil" and not neil_ready():
            continue
        if src == "script":
            ready = ["pack","starts"]
        else:
            ready = []
            for s in range(GPU_SHARDS):
                name=f"collect-{src}-{s}"
                deps=["starts"] + (["fit-bc"] if src == "script_bc" else [])
                add(name,True,deps,"collect",src,s,GPU_SHARDS)
                ready.append(name)
        for seed in SEEDS:
            train=f"train-{src}-{seed}"
            add(train,True,ready,"model_training","train",src,seed)
            for part in range(EVAL_SHARDS):
                add(f"eval-{src}-{seed}-{part}",True,[train],"evaluate",src,seed,part,EVAL_SHARDS)
        evals=[f"eval-{src}-{seed}-{s}" for seed in SEEDS for s in range(EVAL_SHARDS)]
        add(f"report-{src}",False,evals,"report",src)
    return items


def nvidia_rows(query, columns):
    try:
        result = subprocess.run(["nvidia-smi", query, "--format=csv,noheader,nounits"],
                                capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode:
        return None
    rows = [tuple(part.strip() for part in line.split(",")) for line in result.stdout.splitlines()]
    # NVML can emit a device diagnostic beside valid CSV records when one card is offline.
    return [row for row in rows if len(row) == columns and row[0].startswith("GPU-")]


def nvidia():
    rows = nvidia_rows("--query-gpu=uuid,memory.used,utilization.gpu", 3)
    return [(uid, int(mb), int(util)) for uid, mb, util in rows or [] if mb.isdecimal() and util.isdecimal()]


def priority_demand(status_path):
    """Only reserve for runnable work in a live, healthy higher-priority queue."""
    if status_path is None:
        return 0
    try:
        record=json.loads(status_path.read_text())
    except (OSError,ValueError):
        return 0
    if record.get("mode")!="normal" or not 0 <= time.time()-record.get("time",0) < 60:
        return 0
    active=sum(bool(info["gpu"]) for info in record["running"].values())
    room=max(0,record["gpu_admission_limit"]-active)
    return min(room,len(record.get("ready_gpu_jobs",[])))


def gpu_claim(exclude,shared_limit=None,priority_status=None):
    # Count the GPU locks held by both the continuous and standardized
    # experiment queues under the same admission lock. Never share a GPU.
    with open(".local/teacher-gpu-admission.lock","a") as admission:
        try:
            fcntl.flock(admission,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            return "",None
        cards=nvidia()
        locked=set()
        if shared_limit is not None:
            for uid,_,_ in cards:
                with open(f".local/teacher-{uid}.lock","a") as lock:
                    try:
                        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError:
                        locked.add(uid)
            if len(locked)>=shared_limit:
                return "",None
        free=[uid for uid,mb,util in cards if uid not in exclude and uid not in locked and mb<128 and util==0]
        if not free:
            return "",None
        # A new process can exist before its first allocation appears in memory.used.
        apps=nvidia_rows("--query-compute-apps=gpu_uuid,pid",2)
        if apps is None:
            return "",None
        occupied={uid for uid,_ in apps}
        free=[uid for uid in free if uid not in occupied]
        reserve=priority_demand(priority_status)
        if len(free)<=reserve or (shared_limit is not None and shared_limit-len(locked)<=reserve):
            return "",None
        for uid in free:
            lock=open(f".local/teacher-{uid}.lock","a")
            try:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                lock.close()
                continue
            return uid,lock
    return "",None


def tree(p):
    found={p}
    stack=[p]
    while stack:
        pid=stack.pop()
        try:
            children=Path(f"/proc/{pid}/task/{pid}/children").read_text().split()
        except OSError:
            continue
        for child in map(int,children):
            if child not in found:
                found.add(child)
                stack.append(child)
    return found


def tracked_workers(running):
    rows=[]
    for proc, *_ in running.values():
        for pid in tree(proc.pid):
            try:
                fields=Path(f"/proc/{pid}/stat").read_text().rsplit(") ",1)[1].split()
                rows.append((pid,int(fields[19]),""))
            except (FileNotFoundError,ProcessLookupError):
                continue
    return rows


def main(run_root=ROOT, plan=jobs, wait_for_neil=True, max_devices=None, initial_mode="normal",
         adapt_to_occupied_devices=False, pending_inputs=None, preempt_removed_jobs=False, priority_status=None):
    run_root.mkdir(parents=True,exist_ok=True)
    lock=(run_root/"scheduler.lock").open("a")
    try:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        return
    dirs = [run_root/"logs",run_root/"done"]
    for d in dirs:
        d.mkdir(exist_ok=True)
    running,failures = {},{}
    pool=cpu_pool("")
    status_path=run_root/"status.json"
    previous=json.loads(status_path.read_text()) if status_path.is_file() else {}
    # The eight-core experiment pool reached Clifford's pressure threshold
    # with nine simultaneous GPU drivers. Learn a lower ceiling if necessary.
    max_gpu=previous.get("gpu_admission_limit",len(pool))
    if max_devices is not None:
        max_gpu=min(max_gpu,max_devices)
    if adapt_to_occupied_devices and previous.get("mode") in ("throttle","hold"):
        max_gpu=min(max_gpu,3)
    last_limit_change=time.time()
    stopping=False
    def stop(_sig,_frame):
        nonlocal stopping
        stopping=True
    signal.signal(signal.SIGTERM,stop)
    signal.signal(signal.SIGINT,stop)
    prev_sample=0
    previous.setdefault("mode",initial_mode)
    previous_mode=previous["mode"]
    mode=previous_mode
    telemetry={}
    gpu_activity_known=False
    try:
        while not stopping:
            done={p.name for p in (run_root/"done").iterdir() if p.is_file()}
            for key,(p,uid,fd,log,args) in list(running.items()):
                code=p.poll()
                if code is None:
                    continue
                log.close()
                if fd: fd.close()
                del running[key]
                if code==0:
                    write_json(run_root/"done"/key,{"completed":time.time(),"command":args})
                    done.add(key)
                elif code not in (-signal.SIGTERM,75):
                    failures[key]=failures.get(key,0)+1
                    print(key,"exit",code,flush=True)
            now=time.time()
            if adapt_to_occupied_devices or now-prev_sample>=25:
                telemetry=host_sample(tracked_workers(running))
                level,reasons=pressure_level(telemetry)
                mode,clear,last=next_mode(previous,level,now)
                gpu_count=sum(bool(r[1]) for r in running.values())
                if level!="normal" and gpu_count>2 and (gpu_count>=max_gpu or adapt_to_occupied_devices):
                    decrement=2 if adapt_to_occupied_devices and level=="hold" else 1
                    max_gpu=min(max_gpu,max(2,gpu_count-decrement))
                    last_limit_change=now
                if adapt_to_occupied_devices and level!="normal":
                    last_limit_change=now
                ramp_pressure=3 if adapt_to_occupied_devices else 1
                if (mode=="normal" and gpu_count>=max_gpu and now-last_limit_change>300 and
                        telemetry["cpu_psi10"] is not None and telemetry["cpu_psi10"]<ramp_pressure and
                        (not adapt_to_occupied_devices or (telemetry["memory_full_psi10"] or 0)<.1) and
                        telemetry["job_cpu_equivalents"]<len(pool)*.65):
                    max_gpu=max_gpu+1 if max_devices is None else min(max_gpu+1,max_devices)
                    last_limit_change=now
                previous=dict(mode=mode,clear_checks=clear,last_clear_check=last)
                prev_sample=now
                with (run_root/"resource-history.jsonl").open("a") as h:
                    print(json.dumps(dict(time=now,mode=mode,level=level,reasons=reasons,**telemetry)),file=h)
                foreign=nvidia_rows("--query-compute-apps=gpu_uuid,pid", 2)
                gpu_activity_known=foreign is not None
                own=set().union(*(tree(p.pid) for p,_,_,_,_ in running.values())) if running else set()
                foreign_gpus={g for g,p in foreign or [] if p.isdecimal() and int(p) not in own}
                keep=set(list(running)[:2]) if mode=="throttle" else set(running)
                for key,(p,uid,*_) in running.items():
                    if mode=="hold" or key not in keep or (uid and (not gpu_activity_known or uid in foreign_gpus)):
                        print("yielding",key,mode,flush=True)
                        try: os.killpg(p.pid,signal.SIGTERM)
                        except ProcessLookupError: pass
                    elif mode=="throttle":
                        for pid in tree(p.pid):
                            for t in Path(f"/proc/{pid}/task").glob("[0-9]*"):
                                try: os.sched_setaffinity(int(t.name),set(pool[:2]))
                                except ProcessLookupError: pass
                    elif previous_mode != "normal":
                        for pid in tree(p.pid):
                            for t in Path(f"/proc/{pid}/task").glob("[0-9]*"):
                                try: os.sched_setaffinity(int(t.name),set(pool))
                                except ProcessLookupError: pass
            waiting=pending_inputs() if pending_inputs is not None else []
            items=plan()
            if preempt_removed_jobs:
                planned={i[0] for i in items}
                for key,(proc,*_) in running.items():
                    if key not in planned:
                        print("Yielding superseded job",key,flush=True)
                        try: os.killpg(proc.pid,signal.SIGTERM)
                        except ProcessLookupError: pass
            if mode=="normal":
                eval_count=sum(k.startswith("eval-") for k in running)
                def priority(item):
                    key=item[0]
                    if key.startswith("collect-") or key in ("fit-bc","starts","pack"): return 0
                    if key.startswith("eval-"): return 1 if eval_count<2 else 3
                    return 2
                no_device=not gpu_activity_known
                for key,gpu,deps,args in sorted(items,key=priority):
                    if key in done or key in running or failures.get(key,0)>=2 or not set(deps)<=done:
                        continue
                    uid,fd="",None
                    scripts_running=[k for k in running if k.startswith("script-")]
                    collectors_remain=any(job[0].startswith("script-") and job[0] not in done for job in items)
                    if key.startswith("script-") and len(scripts_running)>=3: continue
                    if gpu and collectors_remain and sum(bool(r[1]) for r in running.values())>=3: continue
                    if gpu and (no_device or sum(bool(r[1]) for r in running.values())>=max_gpu): continue
                    if (telemetry.get("cpu_psi10") or 0)>6 and (running or adapt_to_occupied_devices): continue
                    if gpu:
                        uid,fd=gpu_claim({r[1] for r in running.values()},max_devices if adapt_to_occupied_devices else None,
                                         priority_status=priority_status)
                        if not fd:
                            no_device=True
                            continue
                    cfg=os.environ.copy()
                    cfg["CUDA_VISIBLE_DEVICES"]=uid
                    log=(run_root/"logs"/f"{key}.log").open("a",buffering=1)
                    print(f"\nStarting {time.ctime()} device={uid or 'CPU'}",file=log,flush=True)
                    # A common pool bounds every process and every simulator helper thread together.
                    cpus=pool
                    if collectors_remain:
                        if key.startswith("script-"):
                            used={int(k.split("-")[-1])%3 for k in scripts_running}
                            slot=int(key.split("-")[-1])%3
                            if slot in used:
                                log.close()
                                continue
                            cpus=[pool[slot]]
                        else:
                            cpus=pool[3:]
                    p=subprocess.Popen(["taskset","-c",",".join(map(str,cpus)),"bash",str(HERE/"worker.sh"),*args],
                        stdout=log,stderr=subprocess.STDOUT,env=cfg,start_new_session=True,
                        pass_fds=((fd.fileno(),) if fd else ()))
                    running[key]=(p,uid,fd,log,args)
                    if gpu: break  # stagger CUDA contexts at admission
            ready_gpu_jobs=[key for key,gpu,deps,_ in items if gpu and key not in done and key not in running
                            and failures.get(key,0)<2 and set(deps)<=done]
            write_json(run_root/"status.json",dict(time=time.time(),mode=mode,resources=telemetry,
                ready_gpu_jobs=ready_gpu_jobs,priority_reserve=priority_demand(priority_status),
                running={k:{"pid":r[0].pid,"gpu":r[1]} for k,r in running.items()},done=sorted(done),
                failures=failures,gpu_admission_limit=max_gpu,clear_checks=previous.get("clear_checks",0),last_clear_check=previous.get("last_clear_check",0),
                waiting_for_neil=wait_for_neil and not neil_ready(),waiting_for_inputs=waiting,total_ready_source_jobs=len(items)))
            previous_mode=mode
            if not wait_for_neil and not running and any(failures.get(i[0], 0) >= 2 for i in items):
                if not any(i[0] not in done and failures.get(i[0], 0) < 2 and set(i[2]) <= done for i in items):
                    raise RuntimeError(f"Experiment stages exhausted their retries: {failures}")
            if all(i[0] in done for i in items) and (not wait_for_neil or neil_ready()) and not waiting:
                break
            if adapt_to_occupied_devices:
                # Sample the host on every admission. Poll faster during active runs.
                time.sleep(5 if running else (8 if ready_gpu_jobs else 20))
            else:
                time.sleep(8 if running else 20)
    finally:
        for p,uid,fd,log,args in running.values():
            try: os.killpg(p.pid,signal.SIGTERM)
            except ProcessLookupError: pass
            log.close()
            if fd: fd.close()


if __name__=="__main__":
    previous_mode="normal"
    main()

# Kaggle: gripper-space ("ee") PPO on OCBench block-lite-single-task1 with random goals, 2 configs on 2 T4s.
import os, subprocess, time, json, glob
W = "/kaggle/working"; os.chdir(W); t0 = time.time()
def sh(c): print("$", c, flush=True); subprocess.run(c, shell=True, check=True)
sh("pip install -q uv && uv venv -q --python 3.11 /kaggle/venv311 && uv pip install -q --python /kaggle/venv311/bin/python "
   "'ocbench @ git+https://github.com/seohongpark/ocbench.git@ab6a2c2602b9ac2196e786aea7b7fab2fe779d98' 'mujoco==4.0.1' "
   "'mujoco-warp==4.0.1' 'dm-control==1.0.52' 'shapely==2.1.2' gymnasium scipy numpy")
# torch with CUDA 12.4 (Kaggle's driver does not support the newest default CUDA wheels)
sh("uv pip install -q --python /kaggle/venv311/bin/python torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124")
PY = "/kaggle/venv311/bin/python"
sh(f"{PY} -c \"import ocbench, mujoco_warp, torch, warp; assert torch.cuda.is_available(), 'torch has no CUDA'; "
   f"print('imports ok', torch.__version__, torch.cuda.device_count(), 'GPUs'); warp.init(); print('warp devices', warp.get_cuda_device_count())\"")
COMMON = ("--action ee --w-prec 3 --w-reach-prec 1 --lr-schedule const --total-steps 200000000 "
          "--max-hours 10.3 --gate-steps 25000000 --gate-success 0.02")
CFG = {"ee_a_std022": f"--seed 0 --init-log-std -1.5 {COMMON}",
       "ee_b_std037": f"--seed 1 --init-log-std -1.0 {COMMON}"}
procs = {}
for gpu, (name, args) in enumerate(CFG.items()):
    log = open(f"{W}/{name}.log", "w")
    procs[name] = subprocess.Popen(f"CUDA_VISIBLE_DEVICES={gpu} {PY} ppo_ee.py --out {W}/runs/{name} {args}",
                                   shell=True, stdout=log, stderr=subprocess.STDOUT)
def summary():
    out = []
    for name in CFG:
        h = f"{W}/runs/{name}/history.jsonl"
        rows = [json.loads(l) for l in open(h)] if os.path.exists(h) else []
        ev = [r for r in rows if "eval" in r]
        last = rows[-1] if rows else {}
        best = max(ev, key=lambda r: r["eval"]["success"]) if ev else None
        s = f"{name}: steps {last.get('steps', 0):,}  sps {last.get('sps')}  std {last.get('std')}"
        if ev:
            e = ev[-1]["eval"]; s += (f"\n   last eval @ {ev[-1]['steps']:,}: success {e['success']:.1%}  within 8cm {e['within_8cm']:.1%}  "
                                     f"within 15cm {e['within_15cm']:.1%}  median {e['median_final_cm']:.1f} cm  Q {e['per_quadrant']}")
            s += f"\n   best eval: {best['eval']['success']:.1%} @ {best['steps']:,}"
        for f in ("early_stop.txt", "timeout.txt", "done.txt"):
            p = f"{W}/runs/{name}/{f}"
            if os.path.exists(p): s += "\n   " + open(p).read().strip()
        out.append(s)
    return "\n".join(out)
while any(p.poll() is None for p in procs.values()):
    time.sleep(600); print(f"--- {(time.time()-t0)/3600:.2f} h\n" + summary(), flush=True)
for name in CFG:
    print(f"==== tail {name}.log"); print("".join(open(f"{W}/{name}.log").readlines()[-5:]))
res = summary(); print(res); open(f"{W}/RESULTS.txt", "w").write(res + "\n")

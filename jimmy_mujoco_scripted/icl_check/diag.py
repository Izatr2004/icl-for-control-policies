import sys, os; sys.path.insert(0,os.environ.get("MJ_ENV_DIR", "../../experiments/mujoco_push_t")); sys.path.insert(0,".")
import numpy as np, bc_roll as b, scripted_fast
from env import PushT
for who in ("script","bc"):
  for j in range(3):
    g=b.GOALS[j]; env=PushT(horizon=250); obs,_=env.reset(seed=7_300_000+j, options=dict(goal_xy=g))
    ctl=scripted_fast.LowStall(env,7_300_001+j); xy0,_=env.block_pose; rows=[]
    for t in range(250):
        a=ctl.act(obs,env.get_reset_info()) if who=="script" else b.f(obs)
        obs,_,_,_,info=env.step(np.clip(a,-1,1))
        if t%25==24: xy,_=env.block_pose; rows.append(f"{env.tip[2]*100:.0f}cm/{np.linalg.norm(env.tip[:2]-xy)*100:.0f}cm/{np.linalg.norm(xy-xy0)*100:.0f}")
    print(who,j,"tip z / tip-block xy / block moved (cm) every 0.5 s:", " ".join(rows), f"overlap {info['overlap']:.2f}")

import numpy as np
from one_push import Curriculum, straight_push, ROOT
from control import CENTER_XY, HALF_RANGE
from stable_baselines3 import PPO
m=PPO.load(ROOT/'aligned/latest.zip',device='cpu')
sigma=m.policy.log_std.detach().exp().cpu().numpy()
print('sigma',sigma,'cm',100*sigma[:2]*HALF_RANGE,flush=True)
env=Curriculum('aligned')
try:
 for treatment in ('ppo','straight','straight-xy-noise','straight-xy-tenth-noise','ppo-xy-straight-height','straight-xy-ppo-height'):
  rows=[]
  for q in range(1,5):
   env.unwrapped.quadrants=(q,)
   for i in range(2):
    seed=3860000+q*10000+i;rng=np.random.default_rng(seed+1)
    obs,_=env.reset(seed=seed)
    diffs=[]; highs=[];touched=False; tip=[env.unwrapped.tip.copy()]
    for t in range(150):
     p=m.predict(obs,deterministic=True)[0];s=straight_push(env);diffs.append(100*np.linalg.norm((s[:2]-p[:2])*HALF_RANGE));highs.append(p[2]>0)
     a=s.copy()
     if treatment=='ppo': a=p
     elif treatment in ('straight-xy-noise','straight-xy-tenth-noise'):
      a[:2]+=rng.normal(0,sigma[:2]*(.1 if treatment=='straight-xy-tenth-noise' else 1))
     elif treatment=='ppo-xy-straight-height': a[:2]=p[:2]
     elif treatment=='straight-xy-ppo-height': a[2]=p[2]
     obs,r,term,trunc,info=env.step(a)
     touched|=info['contact'];tip.append(env.unwrapped.tip.copy())
    rows.append([info['success'],touched,np.mean(diffs),np.mean(highs),env.unwrapped.overlap])
  print(treatment,'finish,contact,det.xy-cm,det.high,overlap',np.round(np.mean(rows,axis=0),3),flush=True)
finally:env.close()

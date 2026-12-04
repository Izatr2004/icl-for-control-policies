"""Train independent 15-second Push-T experts and select on common rollout seeds."""
import argparse
import json
from pathlib import Path
import time
from zipfile import ZipFile

import mujoco
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from torch.utils.data import DataLoader, TensorDataset

from demos import ROOT, SPLITS
from env import PushT, TARGET_YAW
from train import BC

PPO_STEPS = 2097152
EVAL_INTERVAL = PPO_STEPS // 4


class TrainingEnv(PushT):
    """Fade aligned, contact-ready starts out of reward-only PPO training."""
    def initialize_episode(self):
        super().initialize_episode()
        ratio = max(0., 1 - self.training_steps / (.55 * PPO_STEPS))
        if ratio and self.np_random.random() < .80 * ratio:
            angle = TARGET_YAW + self.np_random.uniform(-.08, .08) * (2 - ratio)
            axis = np.array([-np.sin(angle), np.cos(angle)])
            side = np.array([np.cos(angle), np.sin(angle)])
            xy = self.goal_xy - axis * self.np_random.uniform(.025, .08 + .06*(1-ratio))
            self.data.joint("push_t_joint").qpos[:] = [*xy, .021, np.cos(angle/2),0,0,np.sin(angle/2)]
            tip = np.r_[xy - .084*axis + self.np_random.uniform(-.04,.04)*side, .028]
            bounds = self._arm_sampling_bounds
            self._arm_sampling_bounds = np.stack((tip,tip))
            try:
                self.initialize_arm()
            finally:
                self._arm_sampling_bounds = bounds
            self.set_control(np.zeros(7))
            self._elapsed_steps -= 1
            self.post_step()
        self.previous = self.potential()

    def potential(self):
        xy, yaw = self.block_pose
        distance = np.linalg.norm(xy - self.goal_xy)
        reach = np.linalg.norm(self.tip - np.r_[xy, .027])
        return 2*self.overlap - 2*distance - .25*(1-np.cos(yaw-TARGET_YAW)) - .3*reach

    def step(self, action):
        obs, _, term, trunc, info = super().step(action)
        now = self.potential()
        reward = 12*(now-self.previous) + .2*self.overlap + 2*float(info["success"])
        self.previous = now
        self.training_steps += 1
        return obs, float(reward), term, trunc, info


def last_checkpoint(directory):
    candidates = [(int(p.stem.split("-")[1]), p) for p in directory.glob("step-*.zip")]
    latest = directory/"latest.zip"
    if latest.exists():
        with ZipFile(latest) as archive:
            candidates.append((int(json.loads(archive.read("data"))["num_timesteps"]),latest))
    return max(candidates,key=lambda pair:pair[0],default=(0,None))


class FirstUpdates(BaseCallback):
    def __init__(self, directory):
        super().__init__()
        self.directory = directory

    def _on_step(self):
        return True

    def _on_rollout_start(self):
        if self.model.num_timesteps in (256,2048):
            tmp = self.directory / "pilot-saving.zip"
            self.model.save(tmp)
            tmp.replace(self.directory / f"step-{self.model.num_timesteps}.zip")


def ppo(mode, limit):
    out = ROOT / ("ppo-" + mode)
    out.mkdir(exist_ok=True)
    step, checkpoint = last_checkpoint(out)
    stop = min(PPO_STEPS, step + limit, (step//EVAL_INTERVAL+1)*EVAL_INTERVAL)
    if step >= stop:
        return
    assert (stop-step)%256 == 0
    env = TrainingEnv(modality=mode)
    env.training_steps = step
    try:
        if step:
            model = PPO.load(checkpoint, env=env, device="cpu")
            model.set_random_seed(530001 + step)
        else:
            model = PPO("MultiInputPolicy" if mode=="camera" else "MlpPolicy", env,
                        n_steps=256, batch_size=64, n_epochs=5, gamma=.995,
                        learning_rate=2e-4, target_kl=.025, seed=530001, device="cpu",
                        policy_kwargs=dict(net_arch=dict(pi=[256,256],vf=[256,256]),
                                           log_std_init=-.8), verbose=1)
        model.learn(stop-step, reset_num_timesteps=False, log_interval=8,callback=FirstUpdates(out))
        assert model.num_timesteps == stop
        tmp = out / "saving.zip"
        model.save(tmp)
        name = f"step-{stop}.zip" if stop in (256,2048) or stop%EVAL_INTERVAL==0 else "latest.zip"
        tmp.replace(out / name)
        print("SAVED",mode,stop,flush=True)
        if stop==PPO_STEPS:
            (out / "complete").touch()
    finally:
        env.close()
    if stop % EVAL_INTERVAL == 0:
        evaluate(mode, "ppo", progress=True)


def dataset(split, mode, quota):
    records = []
    for q in range(1,5):
        files = sorted((ROOT/"data"/split).glob(f"q{q}-*.npz"))[:quota]
        if len(files) < quota:
            return None
        for path in files:
            rgbpath = ROOT/"rgb"/split/path.name
            if mode=="camera" and not rgbpath.exists():
                return None
            records.append((path,rgbpath))
    vectors, commands, images = [], [], []
    for path,rgbpath in records:
        with np.load(path) as d:
            idx = d["indices"]
            state = d["state" if mode=="state" else "proprio"][idx]
            vectors.append(np.column_stack((state,np.broadcast_to(d["goal"],(len(idx),2)))))
            commands.append(d["action"][idx])
            if mode=="camera":
                with np.load(rgbpath) as im:
                    np.testing.assert_array_equal(idx,im["indices"])
                    images.append(im["rgb"])
    n = sum(map(len,commands))
    arrays = (np.concatenate(vectors),np.concatenate(images) if images else np.empty((n,0),np.uint8),
              np.concatenate(commands))
    return TensorDataset(*(torch.from_numpy(a) for a in arrays))


def bc(mode):
    out = ROOT / ("bc-"+mode)
    out.mkdir(exist_ok=True)
    for stage,ntrain,nval,epochs in [("pilot",2,1,5),("full",100,12,30)]:
        if (out/(stage+".done")).exists():
            continue
        while True:
            # Check for the last required file in every quadrant before loading any tensors.
            ok = True
            for split,quota in [("train",ntrain),("validation",nval)]:
                for q in range(1,5):
                    paths = sorted((ROOT/"data"/split).glob(f"q{q}-*.npz"))[:quota]
                    ok &= len(paths)==quota and (mode=="state" or all((ROOT/"rgb"/split/p.name).exists() for p in paths))
            if ok: break
            time.sleep(10)
        train = dataset("train",mode,ntrain)
        val = dataset("validation",mode,nval)
        torch.manual_seed(540001)
        model = BC(train.tensors[0].shape[1],mode=="camera")
        model.mean.copy_(train.tensors[0].mean(0))
        model.scale.copy_(train.tensors[0].std(0,unbiased=False).clamp_min(.01))
        optim = torch.optim.AdamW(model.parameters(),lr=3e-4)
        loader = DataLoader(train,batch_size=128,shuffle=True)
        valid = DataLoader(val,batch_size=256)
        best = float("inf")
        print(stage,"episodes",ntrain*4,nval*4,"transitions",len(train),len(val),flush=True)
        for epoch in range(1,epochs+1):
            model.train()
            for x,rgb,a in loader:
                optim.zero_grad()
                loss = torch.nn.functional.mse_loss(model(x,rgb),a)
                loss.backward()
                optim.step()
            model.eval()
            with torch.inference_mode():
                mse = sum(torch.nn.functional.mse_loss(model(x,img),a).item()*len(a) for x,img,a in valid)/len(val)
            weights = dict(model=model.state_dict(),modality=mode,validation_mse=mse,epoch=epoch)
            if mse < best:
                best = mse
                torch.save(weights,out/(stage+"-best.tmp"))
                (out/(stage+"-best.tmp")).replace(out/(stage+"-best.pt"))
            if stage=="full" and epoch in (10,20,30):
                torch.save(weights,out/f"epoch-{epoch}.pt")
            print(stage,epoch,"validation_mse",mse,flush=True)
        (out/(stage+".done")).touch()
        del train,val,loader,valid
    (out/"complete").touch()


def evaluate(mode, algo, progress=False):
    out=ROOT/(algo+"-"+mode)
    if (out/"evaluation.json").exists():
        return
    if not progress and not (out/"complete").exists():
        raise RuntimeError(f"{out} still training")
    paths = ([out/f"step-{n}.zip" for n in range(EVAL_INTERVAL,PPO_STEPS+1,EVAL_INTERVAL)] if algo=="ppo"
             else [out/f"epoch-{n}.pt" for n in [10,20,30]]+[out/"full-best.pt"])
    env = PushT(modality=mode)
    def score(path,seed,n,tag):
        result = out/f"{tag}-{path.stem}.json"
        if result.exists():
            return json.loads(result.read_text())
        if algo=="ppo":
            model = PPO.load(path,device="cpu")
            act = lambda ob:model.predict(ob,deterministic=True)[0]
        else:
            w=torch.load(path,map_location="cpu",weights_only=True)
            if algo=="bc-chunk":
                from chunk import ChunkBC
                model=ChunkBC(w["model"]["mean"].numel(),mode=="camera").eval()
            else:
                model=BC(w["model"]["mean"].numel(),mode=="camera").eval()
            model.load_state_dict(w["model"])
            act=(lambda ob: model.next_action(ob,env)) if algo=="bc-chunk" else model.act
        rows=[]
        for q in range(1,5):
            env.quadrants=(q,)
            for i in range(n):
                s=seed+q*10000+i
                obs,_=env.reset(seed=s)
                if algo=="bc-chunk": model.reset()
                peak=0.
                for t in range(env.horizon):
                    obs,_,term,trunc,info=env.step(act(obs))
                    peak=max(peak,info["overlap"])
                    if bool(trunc) != (t+1 == env.horizon):
                        raise RuntimeError(f"Unexpected timeout on seed {s} at step {t+1}")
                    if term or trunc: break
                rows.append(dict(seed=s,quadrant=q,steps=t+1,reached=peak>=.9,finished=bool(info["success"]),overlap=info["overlap"]))
        summary=dict(checkpoint=path.name,horizon_steps=env.horizon,
                     deadline_seconds=env.horizon*env.control_timestep(),episodes=len(rows),reached=sum(r["reached"] for r in rows),
                     finished=sum(r["finished"] for r in rows),mean_end_overlap=np.mean([r["overlap"] for r in rows]),rows=rows)
        tmp=result.with_suffix(".tmp")
        tmp.write_text(json.dumps(summary,indent=2));tmp.replace(result)
        return summary
    try:
        valid=[score(p,1011000,4,"validation") for p in paths if p.exists()]
        if progress:
            return
        best=max(valid,key=lambda r:(r["finished"],r["reached"],r["mean_end_overlap"]))
        test=score(out/best["checkpoint"],1111000,25,"test")
        tmp=out/"evaluation.tmp"
        tmp.write_text(json.dumps(dict(selected=best["checkpoint"],validation=valid,test=test),indent=2))
        tmp.replace(out/"evaluation.json")
    finally: env.close()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=["ppo","bc","eval"])
    p.add_argument("mode",choices=["state","camera"])
    p.add_argument("--limit",type=int,default=32768)
    p.add_argument("--algo",choices=["ppo","bc","bc-chunk"],default="ppo")
    a=p.parse_args()
    if a.command=="ppo": ppo(a.mode,a.limit)
    elif a.command=="bc": bc(a.mode)
    else: evaluate(a.mode,a.algo)

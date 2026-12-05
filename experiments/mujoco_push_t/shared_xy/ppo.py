"""Reward-only PPO. Select on validation starts, then evaluate paired held-out starts."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from benchmark import OUT, evaluate, write
from control import ApproachXY, ProgressXY, SharedXY

PROGRESS = OUT/"progress-reward"
APPROACH = OUT/"approach-reward"
APPROACH_STEPS = 80_000
ROOTS = {'baseline': OUT, 'progress': PROGRESS, 'approach': APPROACH}


def save(model, path, *, exclude=None):
    pending = path.with_name(path.stem+'-pending.zip')
    model.save(pending, exclude=exclude)
    pending.replace(path)


def reliable(report):
    return report['finished'] >= .70*report['episodes'] and min(report['contact'],report['moved']) >= .80*report['episodes']


def new_model(mode, env):
    return PPO(
        'MlpPolicy' if mode=='state' else 'MultiInputPolicy',env,learning_rate=3e-4,
        n_steps=100 if mode=="state" else 200,batch_size=50 if mode=="state" else 25,n_epochs=8,
        gamma=.99**2,gae_lambda=.9,clip_range=.2,vf_coef=.25,ent_coef=0.,
        target_kl=.1/1.5,policy_kwargs=dict(net_arch=dict(pi=[256]*3,vf=[256]*3),
        activation_fn=torch.nn.Tanh,log_std_init=-.5),device='cpu',seed=21,verbose=0)


def train(mode, block_updates=None, reward="baseline"):
    progress = reward == "progress"
    lift = json.loads((OUT/'interface.json').read_text())['selected']=='lift'
    folder = ROOTS[reward]/mode
    folder.mkdir(parents=True,exist_ok=True)
    latest = folder/'latest.zip'
    if (folder/'test.json').exists():
        return
    nenv = 16 if mode=='state' else 4
    def make_env():
        if reward == "approach":
            return ApproachXY(lift, mode)
        return ProgressXY(lift, mode) if progress else SharedXY(lift, mode, training=True)

    env = DummyVecEnv([make_env for _ in range(nenv)])
    try:
        model = PPO.load(latest,env=env,device='cpu') if latest.exists() else new_model(mode, env)
        if latest.exists() and mode == "camera":
            model.set_random_seed(21 + model.num_timesteps)
        block_end = None if block_updates is None else model.num_timesteps + block_updates * nenv * model.n_steps
        while True:
            step=model.num_timesteps
            if step and (step==1600 or step%80000==0 or step==50000000):
                valpath=folder/f'validation-{step}.json'
                if not valpath.exists():
                    report=evaluate(lift,1601000,10,model,mode)
                    report['training_steps']=step
                    write(valpath,report)
                report=json.loads(valpath.read_text())
                best=folder/'best-validation.json'
                old=json.loads(best.read_text()) if best.exists() else None
                rank=lambda r:(r['finished'],r['reached'],r['mean_peak'])
                if old is None or rank(report)>rank(old):
                    save(model,folder/'best.zip')
                    write(best,report)
                qualifies = reliable(report)
                if reward != 'baseline':
                    baseline = OUT/mode/valpath.name
                    if baseline.exists():
                        prior = json.loads(baseline.read_text())
                        assert [row['seed'] for row in prior['rows']] == [row['seed'] for row in report['rows']]
                        keys = ('episodes', 'contact', 'moved', 'reached', 'finished', 'mean_peak')
                        comparison = {'training_steps': step, 'baseline': {k: prior[k] for k in keys},
                                      reward: {k: report[k] for k in keys}}
                        if reward == 'approach':
                            previous = json.loads((PROGRESS/mode/valpath.name).read_text())
                            assert [row['seed'] for row in previous['rows']] == [row['seed'] for row in report['rows']]
                            comparison['progress'] = {k: previous[k] for k in keys}
                        write(folder/f'comparison-{step}.json', comparison)
                    if reward == 'approach' and step >= APPROACH_STEPS:
                        return
                    if progress and mode == 'state' and qualifies:
                        confirmation = folder/f'confirmation-{step}.json'
                        if not confirmation.exists():
                            write(confirmation, evaluate(lift, 1701000, 10, model, mode))
                        qualifies = reliable(json.loads(confirmation.read_text()))
                        if qualifies:
                            save(model, folder/'confirmed.zip')
                            write(folder/'camera-ready.json', {'state_steps': step, 'confirmation': confirmation.name})
                if qualifies or step>=50000000:
                    checkpoint = 'confirmed.zip' if progress and mode == 'state' and qualifies else 'best.zip'
                    best_model=PPO.load(folder/checkpoint,device='cpu')
                    write(folder/'test.json',evaluate(lift,1801000,25,best_model,mode))
                    return
            increment=1600 if step==0 else min(16000,80000-step%80000,50000000-step)
            if step < 1600:
                increment = 1600 - step
            if block_end is not None:
                increment = min(increment, block_end-step)
            model.learn(increment,reset_num_timesteps=False)
            save(model,latest)
            print(mode,'saved',model.num_timesteps,flush=True)
            if block_end is not None and model.num_timesteps >= block_end:
                return
    finally:
        env.close()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('state','camera'))
    p.add_argument('--block-updates',type=int)
    p.add_argument('--reward', choices=tuple(ROOTS))
    args=p.parse_args()
    if args.block_updates is not None and args.block_updates < 1:
        p.error('--block-updates must be positive')
    if args.reward == 'approach' and args.mode != 'state':
        p.error('The approach pilot uses state observations')
    if args.mode == "camera" and args.block_updates is None:
        os.execlp("bash", "bash", str(Path(__file__).with_name("run_camera.sh")), args.reward or "auto")
    progress = args.reward == 'progress'
    if args.mode == 'camera':
        ready = (PROGRESS/'state/camera-ready.json').is_file()
        if progress and not ready:
            p.error('progress camera training requires confirmed state validation')
        if args.reward is None:
            # The existing host scheduler invokes this entry point once per block.
            progress = ready and not (PROGRESS/'camera/test.json').exists()
    reward = 'progress' if progress else (args.reward or 'baseline')
    folder=ROOTS[reward]/args.mode
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/'writer.lock').open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(0)
        print(f"Training {args.mode} in {folder}", flush=True)
        train(args.mode,args.block_updates,reward)

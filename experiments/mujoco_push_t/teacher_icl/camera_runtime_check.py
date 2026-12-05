"""Audit the deployed camera stroke loop against an existing software-rendered development demonstration."""
import hashlib
from pathlib import Path

from camera_runtime import use_collector_runtime
VERSIONS=use_collector_runtime()

import numpy as np
import torch

from benchmark import write
from camera_collect import DEPLOYMENTS, assert_hidden_target, render_capacity, sensor_input
from camera_eval import load_deployment
from camera_stroke_data import hidden_initial, rollout_with_goal
from control import SharedXY
from data import ROOT, group_path, stroke_paths

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    source='camera-ppo'
    q,i,slot=1,2,0
    data=group_path(source,'validation',q,i)
    with np.load(data) as d:
        goal=d['goal_xy'];seed=int(d['seeds'][slot])
        images=d['rgb'][slot];robot=d['proprio'][slot];commands=d['audit_action_f64'][slot]
        overlaps=d['overlap'][slot];finished=bool(d['finished'][slot]);reached=bool(d['reached'][slot])
        expected_hash=str(d['exact_action_sha256'][slot])
        if str(d['renderer'][slot])!='stock software EGL':raise ValueError('Expected software reference')
    with np.load(stroke_paths(source,'validation',q,i)[0]) as d:
        expected_initial=d['state'][slot,0]
    with render_capacity():
        env=SharedXY(True,'camera')
        world_step=env.step
        env.unwrapped.goal_visible=False
        env.unwrapped.quadrants=(q,)
        tick=0
        applied=hashlib.sha256()
        try:
            obs,_=env.reset(seed=seed,options={'goal_xy':goal})
            assert_hidden_target(env)
            assert set(obs)=={'rgb','proprio'}
            assert np.array_equal(hidden_initial(obs),expected_initial)
            def audited_step(action):
                nonlocal tick,obs
                rgb,proprio=sensor_input(obs)
                assert np.array_equal(rgb,images[tick]),f'RGB at {tick}'
                assert np.array_equal(proprio,robot[tick]),f'Proprioception at {tick}'
                command=np.asarray(action,dtype='<f8').tobytes()
                assert command==commands[tick].tobytes(),f'Motor command at {tick}'
                applied.update(command)
                out=world_step(action)
                assert np.float32(out[-1]['overlap'])==overlaps[tick],f'Overlap at {tick}'
                obs=out[0];tick+=1
                return out
            env.step=audited_step
            teacher,_=load_deployment(DEPLOYMENTS[source])
            # The known teacher goal and weights here are a plumbing control.
            # This development replay contributes no student or confirmation score.
            outcome=rollout_with_goal(env,obs,teacher,goal)
            assert tick==150 and applied.hexdigest()==expected_hash
            assert outcome['reached']==reached and outcome['finished']==finished
        finally:env.close()
    report=dict(kind='implementation replay, excluded from all scored results',source=source,split='validation',
                quadrant=q,index=i,slot=slot,seed=seed,recording=str(data),versions=VERSIONS,
                renderer='stock software EGL',exact_raw_images=150,exact_proprioception=150,
                exact_applied_float64_commands=150,exact_stored_overlaps=150,endpoint_flags_equal=True,
                blind_query_initial_equal=True,action_sha256=expected_hash)
    write(ROOT/'confirmation-camera-actions-v1'/'rollout-parity.json',report)
    print(report,flush=True)

if __name__=='__main__':
    main()

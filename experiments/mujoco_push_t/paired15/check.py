"""Verify the CPU rollout and camera replay contract on a fresh seed."""
import json
import mujoco
import numpy as np
from demos import ROOT
from env import EPISODE_SECONDS, PushT

def main():
    live, replay = PushT(), PushT()
    try:
        for env in (live,replay):
            env.quadrants=(1,)
            env.reset(seed=947643)
        rng=np.random.default_rng(503)
        errors=[]
        start_time = live.data.time
        for step in range(live.horizon):
            if step in [0, 32, 149, 399, 749]:
                a,b=live.camera(),replay.camera()
                assert a.shape==b.shape==(96,96,3) and a.std()>10
                errors.append(float(np.mean(np.abs(a.astype(float)-b))))
            action=rng.uniform(-.6,.6,7).astype(np.float32)
            _,_,term,trunc,_=live.step(action)
            replay.step(action)
            assert not term and bool(trunc)==(step+1==live.horizon)
        mujoco.mj_forward(replay.model,replay.data)
        original=replay.camera()
        replay.data.mocap_pos[replay.goal_mocap,:2]+=[.08,-.08]
        mujoco.mj_forward(replay.model,replay.data)
        np.testing.assert_array_equal(original,replay.camera())
        elapsed = live.data.time - start_time
        np.testing.assert_allclose(elapsed, EPISODE_SECONDS, atol=1e-8)
        report=dict(target_marker_hidden=True,control_hz=round(1/live.control_timestep()),
                    horizon=live.horizon,simulated_seconds=round(elapsed,8),state_shape=list(live.state().shape),
                    proprio_shape=list(live.proprio().shape),rgb_shape=list(a.shape),
                    replay_mean_abs_rgb_errors_uint8=errors)
        print(report,flush=True)
        assert max(errors)==0
        (ROOT/"preflight.json").write_text(json.dumps(report,indent=2))
    finally:
        live.close();replay.close()

if __name__=="__main__":
    main()

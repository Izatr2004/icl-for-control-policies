"""Check that pupil pixels hide the goal and that the camera teacher can still see it."""
import json

import numpy as np
import torch
from mani_skill.utils.structs.pose import Pose

from collect import hidden_frame,numerical,read_rows,restore,sim_env
from protocol import IMAGE_SIZE,ROOT,groups,write_json


@torch.inference_mode()
def run():
    g=groups()[0]
    env=sim_env(4,"neil")
    try:
        obs,error=restore(env,read_rows(g,np.arange(4)),g.xy,True)
        base=env.unwrapped
        pose=base.goal_tee.pose.raw_pose.clone()
        frame=hidden_frame(env)
        torch.testing.assert_close(pose,base.goal_tee.pose.raw_pose)
        visible1=obs["rgb"].clone()
        alt=pose.clone()
        alt[:,:2]=torch.tensor([-.23,-.15],device=base.device)
        base.goal_tee.set_pose(Pose.create(alt))
        base.scene._gpu_apply_all()
        base.scene._gpu_fetch_all()
        visible2=env.observation(base.get_obs())["rgb"]
        frame2=hidden_frame(env)
        visible_diff=(visible1!=visible2).any(-1).flatten(1).sum(1)
        hidden_error=(frame.int()-frame2.int()).abs().amax(1)
        if hidden_error.max()>1 or visible_diff.min()<15:
            raise RuntimeError(f"Unexpected marker test: visible pixels {visible_diff}, hidden {hidden_error}")
        base.goal_tee.set_pose(Pose.create(pose))
        base.scene._gpu_apply_all()
        base.scene._gpu_fetch_all()
        data=dict(reset_max_error=error,goal_visible_changed_pixel_count=visible_diff.tolist(),
                  goal_hidden_max_pixel_difference=hidden_error.tolist(),ppo_rgb=list(visible1.shape[1:]),
                  ppo_proprio_goal=obs["state"].shape[-1],icl_rgb=[3,IMAGE_SIZE,IMAGE_SIZE],icl_proprio=21)
        write_json(ROOT/"camera-render-audit.json",data)
        print(json.dumps(data))
    finally:
        env.close()


if __name__=="__main__":
    run()

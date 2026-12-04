"""Predict the occluded T in an independent MuJoCo model and correct it from RGB."""
import mujoco
import numpy as np

from camera_recovery import RecoveryPose
from control import CENTER_XY, HALF_RANGE, LIFT_Z, PUSH_Z
from env import CENTER, PushT
from scripted import wrap
from strokes import StrokeActor


class PoseObserverActor:
    def __init__(self, model, seed=21, mode='greedy'):
        self.selector = model
        self.mode = mode
        self.actor = None
        self.camera = RecoveryPose(bounded=True)
        self.shadow = PushT(modality='state')
        self.ready = False
        self.actions = 0
        self.look_ticks = 0
        self.look_tip = None

    def anchor_arm(self, proprio):
        e = self.shadow
        # The six arm joints and gripper opening are observed directly. Other joints
        # are left to their simulator constraints; no block measurements enter here.
        e.data.qpos[e._arm_joint_ids] = proprio[:6]
        e.data.qvel[e._arm_joint_ids] = proprio[6:12]
        e.data.qpos[e._gripper_opening_joint_id] = proprio[-1]
        mujoco.mj_forward(e.model, e.data)

    def correct(self, xy, yaw, gain, reset_velocity=False):
        e = self.shadow
        joint = e.data.joint('push_t_joint')
        predicted_xy, predicted_yaw = e.block_pose
        xy = predicted_xy + gain * (xy-predicted_xy)
        yaw = predicted_yaw + gain * wrap(yaw-predicted_yaw)
        joint.qpos[:2] = xy
        joint.qpos[3:] = [np.cos(yaw/2),0.,0.,np.sin(yaw/2)]
        if reset_velocity:
            joint.qpos[2] = .020
            joint.qvel[:] = 0.
        mujoco.mj_forward(e.model,e.data)
        return xy, yaw

    def observe(self, obs):
        rgb = obs['rgb']
        proprio = obs['proprio']
        goal = CENTER + obs['goal'].astype(float)/5.
        red = rgb[...,0].astype(float)-np.maximum(rgb[...,1],rgb[...,2])
        count = int(np.count_nonzero(red>55))
        if not self.ready:
            self.shadow.reset(seed=7,options={'goal_xy':goal})
            self.anchor_arm(proprio)
            xy,yaw=self.camera.estimate(rgb)
            self.correct(xy,yaw,1.,reset_velocity=True)
            if count < 165:
                self.look_ticks=12
                self.look_tip=proprio[-4:-1].copy()
            self.ready=True
        else:
            self.anchor_arm(proprio)
            p,theta=self.shadow.block_pose
            center=(self.camera.size-1)/2
            self.camera.last=np.array([center+(p[0]-.46)*self.camera.scale,
                                       center-p[1]*self.camera.scale, theta])
            xy,yaw=self.camera.estimate(rgb)
            dyaw=abs(wrap(yaw-theta))
            offset=np.linalg.norm(xy-p)
            if count>=200:
                gain=.92
            elif count>=115 and offset<.04 and dyaw<.45:
                gain=.6
            elif count>=45 and offset<.012 and dyaw<.15:
                gain=.35
            else:
                gain=0.
            if gain:
                self.correct(xy,yaw,gain,reset_velocity=(gain>.8 and (offset>.055 or dyaw>.8)))
        x,y=self.shadow.block_pose
        return x,y,proprio[-4:-1],goal,count

    def step(self, obs):
        xy,yaw,tip,goal,count=self.observe(obs)
        if self.look_ticks and self.look_ticks<=8 and count>=225:
            self.look_ticks=0
        if self.look_ticks:
            # Raise vertically before translating to clear the camera's view.
            if self.look_ticks>9:
                dest=self.look_tip[:2]
            else:
                dest=np.array([.19, -.25 if xy[1]>0 else .25])
            action=np.r_[np.clip((dest-CENTER_XY)/HALF_RANGE,-1.,1.),1.]
            self.look_ticks-=1
        else:
            if self.actor is None:
                self.actor=StrokeActor(self.selector,xy,yaw,tip,goal,seed=21,mode=self.mode)
            action=self.actor.act(xy,yaw,tip,goal)
        target=np.r_[CENTER_XY+HALF_RANGE*np.clip(action[:2],-1.,1.), LIFT_Z if action[2]>0 else PUSH_Z]
        # The only input to this forecast is the action that will actually be sent.
        for _ in range(5):
            self.shadow.step(self.shadow.joint_position_action(target,0.,.8))
        self.actions+=1
        return action,xy,yaw

    def close(self):
        self.shadow.close()

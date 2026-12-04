"""A pose-input controller. PPO chooses the T face, geometry generates a feasible stroke."""
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from control import CENTER_XY, HALF_RANGE, Script
from env import SHAPE, TARGET_YAW, footprint
from scripted import wrap

# Scale raw metric, travel, transfer, retry, extra stroke and boundary features.
SCALE = np.array([.04, .22, .22, .5, 1., .04], dtype=np.float32)


class Selector(nn.Module):
    def __init__(self, use_metric=False):
        super().__init__()
        self.use_metric = use_metric
        n_features = len(SCALE) + (2 if use_metric else 0)
        self.actor = nn.Linear(n_features, 1, bias=False)
        self.value = nn.Sequential(nn.Linear(2*n_features, 32), nn.Tanh(), nn.Linear(32, 1))
        nn.init.zeros_(self.actor.weight)

    def forward(self, x):
        logits = self.actor(x).squeeze(-1)
        summary = torch.cat([x.mean(-2), x.amin(-2)], -1)
        return Categorical(logits=logits), self.value(summary).squeeze(-1)


class StrokeActor(Script):
    """Executing actor only sees XY, yaw, tip and goal. Model predicts contact face."""
    def __init__(self, model, xy, yaw, tip, goal, *, seed=21, mode='greedy'):
        self.view = SimpleNamespace(_control_timestep=.02, _lite=True, _ee_action_delta=np.ones(7),
                                    goal_xy=np.array(goal), block_pose=(np.array(xy), yaw), tip=np.array(tip))
        self.view.unwrapped = self.view
        self.view.goal_shape = footprint(goal, TARGET_YAW)
        self.view.overlap = 0.
        super().__init__(self.view, seed, True)
        self.selector = model
        self.selection_mode = mode
        self.random = np.random.default_rng(seed)
        self.events = []
        self.tick = 0

    def select(self, features, predicted_cost):
        x = features / SCALE
        if self.selector.use_metric:
            relative = (predicted_cost - predicted_cost.mean()) / max(predicted_cost.std(), .002)
            rank = np.argsort(np.argsort(predicted_cost)) / 3.5 - 1.
            x = np.column_stack([.35*x, relative, rank])
        x = torch.as_tensor(x, dtype=torch.float32)
        with torch.no_grad():
            dist, value = self.selector(x)
            if self.selection_mode == 'uniform':
                face = int(self.random.integers(len(features)))
            elif self.selection_mode == 'sample':
                face = int(dist.sample())
            else:
                face = int(dist.logits.argmax())
        self.events.append((self.tick, x.numpy(), face, float(dist.log_prob(torch.tensor(face))), float(value)))
        return face

    def _choose_plan(self, xy, yaw, frame, tip):
        goal = self.view.goal_xy
        if np.hypot(np.linalg.norm(goal-xy), self.model.yaw_scale*wrap(TARGET_YAW-yaw)) < .024:
            self.subgoal, self.subyaw = goal, TARGET_YAW
            loss, score, dtip = self._contact_scores(xy, yaw, frame, tip)
            ids = np.asarray([np.argmin(np.where(self.model.face == face, score, np.inf)) for face in range(8)])
            residual = score[ids] - loss*(.5*dtip[ids]+self.penalty[ids])
            # Same quantities and units as the stroke library, using its local linearization.
            options = np.column_stack([residual, np.linalg.norm(self.shift[ids], axis=1),
                                       dtip[ids], self.penalty[ids], np.zeros((8,2))])
            self.contact = ids[self.select(options, score[ids])]
        else:
            self.contact, self.subgoal, self.subyaw = self.model.plan(xy,yaw,frame,tip,goal,self.penalty,self.select)
        self.stage, self.phase_steps, self.transit_stage = 'lift', 0, None
        self.plans += 1
        self.lift_start = tip.copy()
        self.tracking_bias = np.zeros(2)
        self.side_bias = 0.

    def act(self, xy, yaw, tip, goal):
        if not np.array_equal(self.view.goal_xy, goal):
            self.view.goal_xy = np.array(goal)
            self.view.goal_shape = footprint(goal, TARGET_YAW)
        self.view.block_pose, self.view.tip = (np.asarray(xy), yaw), np.asarray(tip)
        self.view.overlap = footprint(xy,yaw).intersection(self.view.goal_shape).area / SHAPE.area
        action = self.command({'success': self.view.overlap >= .90})
        self.tick += 1
        return action

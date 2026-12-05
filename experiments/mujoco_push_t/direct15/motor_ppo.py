"""Reward-only PPO on the full native Push-T motor interface."""
import copy
import math

import gymnasium as gym
import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3.common.distributions import DiagGaussianDistribution, SquashedDiagGaussianDistribution
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor, MlpExtractor
from torch import nn
from torch.nn import functional as F

from camera_spatial import VisibleColorMoments
from delta_control import DeltaXY
from direct_task import GOAL_LANDMARKS, LANDMARKS, rotated
from env import TARGET_YAW, maniskill_pose_reward
from state_features import PhysicalState


# Counterclockwise outline of the two physical rectangles. Only the scalar
# training reward uses the normals. No candidate motor actions are generated.
OUTLINE = np.array([[-.10, -.0625], [.10, -.0625], [.10, -.0125],
                    [.025, -.0125], [.025, .1375], [-.025, .1375],
                    [-.025, -.0125], [-.10, -.0125]])
EDGES = np.roll(OUTLINE, -1, axis=0) - OUTLINE
EDGE_LENGTH = np.linalg.norm(EDGES, axis=1)
INWARD = np.column_stack((-EDGES[:, 1], EDGES[:, 0])) / EDGE_LENGTH[:, None]
SURFACE = (OUTLINE[:, None, :] + EDGES[:, None, :] * np.array([.2, .5, .8])[None, :, None]).reshape(-1, 2)
NORMALS = np.repeat(INWARD, 3, axis=0)
AREA_WEIGHT = np.repeat(EDGE_LENGTH / EDGE_LENGTH.sum() / 3, 3)
TARGET_SURFACE = rotated(SURFACE, TARGET_YAW)
GAMMA = .995
MOTOR_HORIZON = 150
QUALITY_PER_TICK = .040
QUALITY_AT_DEADLINE = 3.


def quality_change_weights(horizon):
    """Discounted occupancy and deadline value of a unit gain on each motor tick."""
    weights = np.empty(horizon)
    weights[-1] = QUALITY_PER_TICK + QUALITY_AT_DEADLINE
    for index in range(horizon-2, -1, -1):
        weights[index] = QUALITY_PER_TICK + GAMMA * weights[index+1]
    return weights


QUALITY_WEIGHTS = quality_change_weights(MOTOR_HORIZON)


def placement_potentials(world):
    xy, yaw = world.block_pose
    tip = world.tip
    surface = rotated(SURFACE, yaw) + xy
    normals = rotated(NORMALS, yaw)
    remaining = world.goal_xy + TARGET_SURFACE - surface
    # Weight physically relevant parts of the surface continuously, including
    # when a previous contact has ended. The actor only receives a scalar reward.
    work = np.sum(normals * remaining, axis=1)
    weights = AREA_WEIGHT * (.015 + np.maximum(work, 0.) / .10) ** 2
    gap = np.sqrt(np.sum((surface - .008 * normals - tip[:2])**2, axis=1) + (tip[2] - .018)**2)
    nearest = gap.min()
    clearance = nearest - .035 * np.log(np.average(np.exp(-(gap-nearest)/.035), weights=weights))
    error = np.linalg.norm(xy - world.goal_xy + rotated(LANDMARKS, yaw) - GOAL_LANDMARKS, axis=1).mean()
    placement = -16.*error + 1.5*np.exp(-error/.045) + 2.*world.overlap**2
    local_weight = AREA_WEIGHT*np.exp(-(gap-nearest)/.015)
    cosines = work/np.maximum(np.linalg.norm(remaining,axis=1),1e-8)
    alignment = np.average(np.maximum(0.,cosines),weights=local_weight)
    return float(clearance), float(placement), float(error), float(alignment)


class MotorPPOEnv(gym.Wrapper):
    """Native task, with the last motor command available to the policy."""

    def __init__(self, modality, training, contact_credit=False, *, reset_task=None):
        super().__init__(DeltaXY(modality, reset_task=reset_task))
        self.modality = modality
        self.training = training
        self.contact_credit = contact_credit
        self.settled = False
        self.credit_on_motion = False
        self.reference_reward = False
        original = self.env.observation_space
        fields = {"state": original} if modality == "state" else dict(original.spaces)
        fields["last_action"] = spaces.Box(-1., 1., (3,), np.float32)
        self.observation_space = spaces.Dict(fields)

    def with_action(self, obs, action):
        packet = {"state": obs} if self.modality == "state" else dict(obs)
        return {**packet, "last_action": np.asarray(action, dtype=np.float32).copy()}

    def use_settled_reward(self, enabled, credit_on_motion=False):
        self.settled = bool(enabled)
        self.credit_on_motion = bool(credit_on_motion)
        if self.credit_on_motion and not self.settled:
            raise ValueError("Immediate placement credit requires the settled objective")

    def use_reference_reward(self, enabled):
        self.reference_reward = enabled

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        if self.training:
            self.ticks = 0
            self.initial = self.previous = placement_potentials(self.unwrapped)
            self.best_placement = self.initial[1]
            self.contacted = False
            self.credit = self.best_contact_alignment = 0.
            self.initial_distance = np.linalg.norm(self.unwrapped.block_pose[0]-self.unwrapped.goal_xy)
            self.previous_quality = 0.
            if self.reference_reward:
                self.initial_reference_reward = maniskill_pose_reward(self.unwrapped)
        return self.with_action(obs, np.zeros(3, dtype=np.float32)), info

    def step(self, action):
        obs, reward, term, trunc, info = self.env.step(action)
        if self.training:
            self.ticks += 1
            current = placement_potentials(self.unwrapped)
            clearance, placement, error, alignment = current
            # Signed progress pays for moving closer and charges for undoing it.
            # The posture term fades on target so parking the pusher anywhere
            # after a successful placement is compatible with the objective.
            active = 1. - min(1., info["overlap"] / .90)**4
            approach = 7. * active * (self.previous[0] - clearance)
            progress = placement - self.previous[1]
            achieved = placement-self.initial[1]
            if self.settled:
                self.best_placement = max(placement,self.best_placement)
                if info["contact"]:
                    self.best_contact_alignment = max(alignment,self.best_contact_alignment)
                distance = np.linalg.norm(self.unwrapped.block_pose[0]-self.unwrapped.goal_xy)
                quality = achieved + 8.*(self.initial_distance-distance)
                quality_change = quality - self.previous_quality
                if self.credit_on_motion:
                    if (term or trunc) != (self.ticks == MOTOR_HORIZON):
                        raise ValueError("Placement credit requires the full native 150-tick deadline")
                    quality_reward = QUALITY_WEIGHTS[self.ticks-1] * quality_change
                else:
                    quality_reward = QUALITY_PER_TICK * quality
                    if term or trunc:
                        quality_reward += QUALITY_AT_DEADLINE * quality
                self.previous_quality = quality
                task_reward = quality_reward + .60*float(info["success"])
                credit = (7.*active*(self.initial[0]-clearance) + .65*achieved
                          + 1.5*self.best_contact_alignment + 3.*(self.best_placement-self.initial[1]))
                if term or trunc:
                    task_reward += 12.*float(info["success"])
                    credit = 0.
                # Finite-horizon potential shaping. The discounted shaping sum
                # is exactly zero over each complete episode. A bad final pose
                # cannot retain an early contact or record-setting bonus.
                shaping = GAMMA*credit - self.credit
                reward = task_reward + shaping
                self.credit = credit
                info.update(ppo_task_reward=float(task_reward),ppo_shaping_reward=float(shaping),
                            ppo_quality_change=float(quality_change),ppo_quality_reward=float(quality_reward))
            elif self.contact_credit:
                # Pay a first encounter and each new *joint* placement record
                # just once. An idle or oscillating pusher cannot repeat either.
                first = info["contact"] and not self.contacted
                gain = max(placement-self.best_placement,0.)
                reward = approach + .65*progress + 1.5*float(first) + 3.*gain
                self.best_placement = max(placement,self.best_placement)
                self.contacted |= bool(info["contact"])
                achieved = max(achieved,0.)
            else:
                reward = approach + progress
            if not self.settled:
                reward += .030*achieved + .50*float(info["success"])
                if term or trunc:
                    reward += 2.*achieved + 10.*float(info["success"])
            if self.reference_reward:
                pose_reward = maniskill_pose_reward(self.unwrapped)
                reference_change = pose_reward-self.initial_reference_reward
                reward += reference_change
                info.update(maniskill_pose_reward=pose_reward, added_reference_reward=reference_change)
            self.previous = current
            info.update(approach_reward=approach, placement_progress=progress, landmark_error=error)
            if self.modality=="camera" and self.ticks%15==0:
                # Audit the pixel feature against the physical origin. These
                # fields go only to the training logger, never to the policy.
                red,green,blue = obs["rgb"].astype(np.int16).transpose(2,0,1)
                row,col = np.nonzero((red-green>45)&(red-blue>35)&(red>100))
                info["visible_t_pixels"] = len(row)
                if len(row)>=12:
                    center = np.array([.46+.373*(col.mean()/47.5-1.), -.373*(row.mean()/47.5-1.)])
                    info["rgb_centroid_error_cm"] = 100.*np.linalg.norm(center-self.unwrapped.block_pose[0])
        return self.with_action(obs, action), float(reward), term, trunc, info


class StateFeatures(BaseFeaturesExtractor):
    def __init__(self, observation_space):
        super().__init__(observation_space, features_dim=28+50+3)
        self.physical = PhysicalState(observation_space["state"])
        scale = torch.ones(50)
        scale[:6] = np.pi
        scale[21:41] = 4.
        self.register_buffer("scale", scale)

    def forward(self, obs):
        state = obs["state"]
        return torch.cat((self.physical(state), torch.asinh(state/self.scale), obs["last_action"]), dim=1)


class CameraFeatures(VisibleColorMoments):
    def __init__(self, observation_space):
        super().__init__(observation_space)
        # The moments enter the actor directly from its first update.
        del self.moment_projection
        self._features_dim = 96+16+2+11+5+3

    def forward(self, obs):
        moments = self.moments(obs["rgb"])
        pro, goal = obs["proprio"], obs["goal"]
        # Map the visible red centroid to approximate table coordinates using
        # the fixed overhead camera. Occlusion is observable through pixel mass.
        centroid = torch.stack((.46+.373*moments[:, 0], -.373*moments[:, 1]), dim=1)
        target = goal/5. + goal.new_tensor([.44, 0.])
        relative = torch.cat((5.*(pro[:, 12:14]-centroid), 10.*pro[:, 14:15], 5.*(target-centroid)), dim=1)
        return torch.cat((self.camera(obs["rgb"]), pro, goal, moments, relative, obs["last_action"]), dim=1)


class MotorDistribution(DiagGaussianDistribution):
    """A bounded XY density and the probability of the physical binary lift."""

    def __init__(self):
        super().__init__(3)
        self.xy = SquashedDiagGaussianDistribution(2)

    def proba_distribution_net(self, latent_dim, log_std_init=0.):
        return nn.Linear(latent_dim, 3), nn.Parameter(torch.full((2,), float(log_std_init)))

    def proba_distribution(self, mean_actions, log_std):
        location = 2.5*torch.tanh(mean_actions[:, :2]/2.5)
        self.xy.proba_distribution(location, log_std.clamp(-2.5, .05))
        self.lift = torch.distributions.Bernoulli(logits=5.*torch.tanh(mean_actions[:, 2:3]/5.))
        return self

    def sample(self):
        return torch.cat((self.xy.sample(), 2.*self.lift.sample()-1.), dim=1)

    def mode(self):
        return torch.cat((self.xy.mode(), 2.*(self.lift.logits > 0.).float()-1.), dim=1)

    def log_prob(self, actions):
        return self.xy.log_prob(actions[:, :2]) + self.lift.log_prob((actions[:, 2:3]+1.)/2.).flatten()

    def entropy(self):
        # Reparameterized entropy of tanh(Normal), exact entropy for the binary decision.
        normal = self.xy.distribution
        x = normal.rsample()
        jacobian = 2.*(math.log(2.) - x - F.softplus(-2.*x))
        return (normal.entropy()+jacobian).sum(dim=1) + self.lift.entropy().flatten()


class MotorMLP(MlpExtractor):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.latent_dim_pi += 3

    def forward_actor(self, features):
        return torch.cat((super().forward_actor(features), features[:, -3:]), dim=1)


class MotorPolicy(ActorCriticPolicy):
    def _build_mlp_extractor(self):
        self.mlp_extractor = MotorMLP(self.features_dim, self.net_arch, self.activation_fn, self.device)

    def _build(self, lr_schedule):
        self.action_dist = MotorDistribution()
        super()._build(lr_schedule)
        # A learnable bias toward repeating the last action gives random
        # exploration enough continuity to make contact at 10 Hz.
        with torch.no_grad():
            self.action_net.weight[:, -3:] = torch.diag(self.action_net.weight.new_tensor([1., 1., 1.25]))


class RelativeMLP(MotorMLP):
    """Carry two observed 2D offsets through to a trainable vector head."""

    def __init__(self, features_dim, net_arch, activation_fn, device, camera):
        super().__init__(features_dim, net_arch, activation_fn, device)
        self.camera = camera
        self.read_last_lift = True
        self.latent_dim_pi += 4

    def forward_actor(self, features):
        # StateFeatures begins with PhysicalState. CameraFeatures ends with
        # the five RGB-derived offsets followed by the three previous commands.
        if not self.read_last_lift:
            features = torch.cat((features[:, :-1],torch.zeros_like(features[:, -1:])),dim=1)
        pose = features[:, -8:-3] if self.camera else features[:, :5]
        axes = torch.stack((-pose[:, :2], pose[:, 3:5]), dim=1)
        axes = axes / (axes.square().sum(dim=2, keepdim=True)+.05**2).sqrt()
        return torch.cat((super().forward_actor(features), axes.flatten(1)), dim=1)


class RelativeHead(nn.Module):
    def __init__(self, latent_dim):
        super().__init__()
        self.base = nn.Linear(latent_dim-4, 3)
        self.coefficients = nn.Linear(latent_dim-4, 4)

    def forward(self, latent):
        hidden = latent[:, :-4]
        axis = latent[:, -4:].reshape(-1, 2, 2)
        normal = torch.stack((-axis[:, :, 1], axis[:, :, 0]), dim=2)
        weights = self.coefficients(hidden).reshape(-1, 2, 2)
        offset = (weights[:, :, :1]*axis + weights[:, :, 1:]*normal).sum(dim=1)
        base = self.base(hidden)
        return torch.cat((base[:, :2]+offset, base[:, 2:]), dim=1)


class RelativeDistribution(MotorDistribution):
    def proba_distribution_net(self, latent_dim, log_std_init=0.):
        return RelativeHead(latent_dim), nn.Parameter(torch.full((2,), float(log_std_init)))


class RelativePolicy(MotorPolicy):
    """Learn the direct XY mean in world and observation-relative coordinates."""

    def _build_mlp_extractor(self):
        self.mlp_extractor = RelativeMLP(self.features_dim, self.net_arch, self.activation_fn,
                                         self.device, isinstance(self.features_extractor, CameraFeatures))

    def _build(self, lr_schedule):
        self.action_dist = RelativeDistribution()
        ActorCriticPolicy._build(self, lr_schedule)
        with torch.no_grad():
            self.action_net.coefficients.weight.zero_()
            self.action_net.coefficients.bias.zero_()


def transfer_actor(parent, child):
    """The added coefficients start at zero, preserving the complete parent distribution."""
    parameters = {name.replace("action_net.", "action_net.base."): value
                  for name,value in parent.policy.state_dict().items()}
    result = child.policy.load_state_dict(parameters, strict=False)
    if set(result.missing_keys) != {"action_net.coefficients.weight", "action_net.coefficients.bias"} or result.unexpected_keys:
        raise ValueError(f"Incompatible PPO continuation: {result}")
    child.num_timesteps = parent.num_timesteps
    child._n_updates = parent._n_updates
    return child


class ContactPolicy(RelativePolicy):
    """Select lift from the observed scene and physical height on every tick."""
    def _build_mlp_extractor(self):
        super()._build_mlp_extractor()
        self.mlp_extractor.read_last_lift = False


def restart_lift(parent, child):
    child.policy.load_state_dict(parent.policy.state_dict())
    # Preserve accumulated XY and value learning. Restart the collapsed lift
    # logits with 2:1 odds of lowering during random exploration in any scene.
    with torch.no_grad():
        head = child.policy.action_net.base
        head.weight[2].zero_()
        head.bias[2] = 5.*math.atanh(-math.log(2.)/5.)
    child.num_timesteps = parent.num_timesteps
    child._n_updates = parent._n_updates
    return child


class LiftConditionedHead(RelativeHead):
    def __init__(self, latent_dim):
        super().__init__(latent_dim)
        self.conditional = nn.Linear(latent_dim-4,6)

    def forward(self, latent):
        return torch.cat((super().forward(latent),self.conditional(latent[:, :-4])),dim=1)


class LiftConditionedDistribution(MotorDistribution):
    """P(lift | observation) times P(XY | observation, sampled lift)."""
    def __init__(self):
        super().__init__()
        self.raised_xy = SquashedDiagGaussianDistribution(2)

    def proba_distribution_net(self, latent_dim, log_std_init=0.):
        return LiftConditionedHead(latent_dim),nn.Parameter(torch.full((2,),float(log_std_init)))

    def proba_distribution(self, heads, log_std):
        xy, lift, shift = heads[:, :2],heads[:, 2:3],heads[:, 3:5]
        self.lift = torch.distributions.Bernoulli(logits=5.*torch.tanh(lift/5.))
        base_scale = log_std.clamp(-2.5,.05)
        self.xy.proba_distribution(2.5*torch.tanh((xy-shift)/2.5),(base_scale+heads[:,5:7]).clamp(-4.,.05))
        self.raised_xy.proba_distribution(2.5*torch.tanh((xy+shift)/2.5),(base_scale+heads[:,7:9]).clamp(-4.,.05))
        return self

    def actions_for_lift(self, lift, deterministic):
        lower, upper = self.xy.distribution,self.raised_xy.distribution
        raised = lift.bool()
        mean = torch.where(raised,upper.mean,lower.mean)
        if deterministic:
            latent = mean
        else:
            scale = torch.where(raised,upper.stddev,lower.stddev)
            latent = torch.distributions.Normal(mean,scale).rsample()
        return torch.cat((torch.tanh(latent),2.*lift-1.),dim=1)

    def sample(self):
        return self.actions_for_lift(self.lift.sample(),False)

    def mode(self):
        return self.actions_for_lift((self.lift.logits>0.).float(),True)

    def log_prob(self, actions):
        low = self.xy.log_prob(actions[:, :2])
        high = self.raised_xy.log_prob(actions[:, :2])
        return torch.where(actions[:,2]>0.,high,low) + self.lift.log_prob((actions[:,2:3]+1.)/2.).flatten()

    def entropy(self):
        entropies = []
        for branch in (self.xy,self.raised_xy):
            normal = branch.distribution
            x = normal.rsample()
            jacobian = 2.*(math.log(2.) - x - F.softplus(-2.*x))
            entropies.append((normal.entropy()+jacobian).sum(dim=1))
        probability = self.lift.probs.flatten()
        return self.lift.entropy().flatten()+(1.-probability)*entropies[0]+probability*entropies[1]


class LiftConditionedPolicy(ContactPolicy):
    def _build(self, lr_schedule):
        self.action_dist = LiftConditionedDistribution()
        ActorCriticPolicy._build(self,lr_schedule)
        with torch.no_grad():
            self.action_net.conditional.weight.zero_()
            self.action_net.conditional.bias.zero_()


def condition_xy_on_lift(parent, child):
    """Keep the old action density, critic and Adam moments at the expansion."""
    missing,extra = child.policy.load_state_dict(parent.policy.state_dict(),strict=False)
    if set(missing)!={"action_net.conditional.weight","action_net.conditional.bias"} or extra:
        raise ValueError(f"Unexpected conditional head transfer: {missing}, {extra}")
    source, target = parent.policy.optimizer,child.policy.optimizer
    parameters = dict(child.policy.named_parameters())
    for name,param in parent.policy.named_parameters():
        if param in source.state:
            target.state[parameters[name]] = copy.deepcopy(source.state[param])
    child.num_timesteps = parent.num_timesteps
    child._n_updates = parent._n_updates
    return child

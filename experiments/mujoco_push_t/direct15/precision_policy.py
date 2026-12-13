"""A learned T-frame correction to the direct sim-state PPO motor policy."""
import math

import torch
from torch import nn

from deadline_critic import DeadlineLiftPolicy, DeadlineMLP
from direct_task import LANDMARKS
from env import TARGET_YAW


def body_frame(xy, sin, cos):
    x, y = xy.split(1, dim=-1)
    return torch.cat((cos*x + sin*y, -sin*x + cos*y), dim=-1)


def world_frame(xy, sin, cos):
    return body_frame(xy, -sin, cos)


def reflected_features(features):
    # StateFeatures starts with the measured tip offset, height, goal offset and block yaw.
    # Distances below are in decimetres. The last four entries are last action and critic clock.
    sin, cos = features[:, 5:6], features[:, 6:7]
    tip = body_frame(2.*features[:, :2], sin, cos)
    goal = body_frame(2.*features[:, 3:5], sin, cos)
    previous = body_frame(features[:, -4:-2], sin, cos)
    angle_sin = math.sin(TARGET_YAW)*cos - math.cos(TARGET_YAW)*sin
    angle_cos = math.cos(TARGET_YAW)*cos + math.sin(TARGET_YAW)*sin
    # Reflection about the T's stem flips local X and signed angular error.
    odd = torch.cat((tip[:, :1], goal[:, :1], (5.*goal[:, :1]).tanh(), angle_sin,
                     (5.*angle_sin).tanh(), previous[:, :1]), dim=-1)
    even = torch.cat((tip[:, 1:], goal[:, 1:], (5.*goal[:, 1:]).tanh(), angle_cos,
                      previous[:, 1:], features[:, 2:3], features[:, -2:-1],
                      goal.norm(dim=-1, keepdim=True).clamp(max=3.)), dim=-1)
    both = torch.cat((torch.cat((odd, even), dim=-1), torch.cat((-odd, even), dim=-1)), dim=0)
    return both, sin, cos


class PrecisionMLP(DeadlineMLP):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.read_last_lift = False
        self.pose_actor = nn.Sequential(nn.Linear(14, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 5))
        self.pose_value = nn.Sequential(nn.Linear(14, 64), nn.Tanh(), nn.Linear(64, 1))

    def local_logits(self, both):
        return self.pose_actor(both)

    def forward_actor(self, features):
        both, sin, cos = reflected_features(features)
        direct, reflected = self.local_logits(both).chunk(2)
        parity = direct.new_tensor([-1., 1., 1., -1., 1.])
        local = (direct + reflected*parity) * .5
        change = torch.cat((world_frame(local[:, :2], sin, cos), local[:, 2:3],
                            world_frame(local[:, 3:], sin, cos)), dim=-1)
        return torch.cat((super().forward_actor(features), change), dim=-1)

    def forward_critic(self, features):
        both, _, _ = reflected_features(features)
        direct, reflected = self.pose_value(both).chunk(2)
        return torch.cat((super().forward_critic(features), .5*(direct + reflected)), dim=-1)


class PrecisionValue(nn.Module):
    def __init__(self, original):
        super().__init__()
        self.original = original

    def forward(self, latent):
        return self.original(latent[:, :-1]) + latent[:, -1:]


class PrecisionPolicy(DeadlineLiftPolicy):
    def _build_mlp_extractor(self):
        self.mlp_extractor = PrecisionMLP(self.features_dim-1, self.net_arch, self.activation_fn,
                                          self.device, False)

    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        self.value_net = PrecisionValue(self.value_net)
        for head in (self.mlp_extractor.pose_actor, self.mlp_extractor.pose_value):
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)

    def _get_action_dist_from_latent(self, latent_pi):
        original = self.action_net(latent_pi[:, :-5])
        # Same bounded XY and Bernoulli lift density as the original PPO. The first
        # five logits are the XY mean, lift, and the lift-dependent shift of XY.
        heads = torch.cat((original[:, :5] + latent_pi[:, -5:], original[:, 5:]), dim=-1)
        return self.action_dist.proba_distribution(heads, self.log_std)

    def start_from_ppo(self, parent):
        if type(parent) is not DeadlineLiftPolicy:
            raise ValueError("Expected the direct state PPO with a deadline critic and learned lift")
        params = {k.replace('value_net.', 'value_net.original.', 1) if k.startswith('value_net.') else k: v
                  for k, v in parent.state_dict().items()}
        result = self.load_state_dict(params, strict=False)
        expected = {k for k in self.state_dict() if k.startswith(('mlp_extractor.pose_actor.', 'mlp_extractor.pose_value.'))}
        if set(result.missing_keys) != expected or result.unexpected_keys:
            raise ValueError(f"Incompatible PPO initialization: {result}")


class LandmarkMLP(PrecisionMLP):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.register_buffer('landmarks', torch.tensor(10.*LANDMARKS, dtype=torch.float32), persistent=False)
        self.pose_actor = nn.Sequential(nn.Linear(14 + 5*len(LANDMARKS), 96), nn.Tanh(),
                                        nn.Linear(96, 64), nn.Tanh(), nn.Linear(64, 5))

    def local_logits(self, both):
        # Positions of the same three physical T landmarks in the actual and desired pose.
        # These are observation features. A single neural output chooses each native action.
        tip = both[:, [0, 6]]
        goal = both[:, [1, 7]]
        sin, cos = both[:, 3:4], both[:, 9:10]
        x, y = self.landmarks.T
        remaining = goal[:, None, :] + torch.stack(((cos-1.)*x - sin*y, sin*x + (cos-1.)*y), dim=-1)
        offset = tip[:, None, :] - self.landmarks
        sq_gap = offset.square().sum(dim=-1)
        proximity = torch.exp(-sq_gap/(2*.40**2))
        local = torch.cat((offset, remaining, proximity.unsqueeze(-1)), dim=-1).flatten(1)
        # Local basis for corrections, strongest near the object and the target. Long-range
        # motion is already present in the frozen motor PPO. Distances here are decimetres.
        weight = torch.exp(-.5*(goal.square().sum(dim=-1)/1.25**2 + sq_gap.min(dim=-1).values/1.0**2))
        return self.pose_actor(torch.cat((both, local), dim=-1)) * weight[:, None]


class LocalRotationPolicy(PrecisionPolicy):
    def _build_mlp_extractor(self):
        self.mlp_extractor = LandmarkMLP(self.features_dim-1, self.net_arch, self.activation_fn, self.device, False)

    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        self.action_net.requires_grad_(False)
        self.mlp_extractor.policy_net.requires_grad_(False)
        self.log_std.requires_grad_(False)


class LiftCalibrationPolicy(LocalRotationPolicy):
    """Use PPO to relearn the confidence and threshold of the existing binary motor head."""
    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        self.mlp_extractor.pose_actor.requires_grad_(False)
        self.lift_offset = nn.Parameter(torch.zeros(()))
        self.lift_log_gain = nn.Parameter(torch.zeros(()))
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1.), **self.optimizer_kwargs)

    def calibration(self):
        # These two coefficients control one Bernoulli, shared across all states.
        # One PPO optimizer step can change its log odds by about 0.02.
        return (150.*self.lift_log_gain).clamp(-2., 1.).exp(), 150.*self.lift_offset

    def _get_action_dist_from_latent(self, latent_pi):
        distribution = super()._get_action_dist_from_latent(latent_pi)
        gain, offset = self.calibration()
        distribution.lift = torch.distributions.Bernoulli(logits=gain*distribution.lift.logits + offset)
        return distribution

"""Physical state features for the direct Cartesian PPO actor and critic."""
import torch
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class PhysicalState(BaseFeaturesExtractor):
    """Express the measured tip/object/goal offsets in world and block frames."""

    def __init__(self, observation_space):
        if observation_space.shape != (50,):
            raise ValueError("Expected the full randomized Push-T state and target")
        super().__init__(observation_space, features_dim=28)

    def forward(self, obs):
        tip_xy, goal_xy = obs[:, 43:45], obs[:, 46:48]
        sin, cos = obs[:, 48:49], obs[:, 49:50]
        body_frame = []
        for xy in (tip_xy, goal_xy):
            x, y = xy[:, :1], xy[:, 1:]
            body_frame.extend((cos * x + sin * y, -sin * x + cos * y))
        return torch.cat((obs[:, 43:50], obs[:, 41:43], *body_frame,
                          (obs[:, 35:37] * 3).clamp(-4, 4),
                          (obs[:, 40:41] / 4).clamp(-4, 4), obs[:, :6] / 3.14,
                          (obs[:, 21:27] / 4).clamp(-4, 4)), dim=1)


class FullPhysicalState(PhysicalState):
    """Learn from every simulator measurement in addition to the physical offsets."""

    def __init__(self, observation_space):
        super().__init__(observation_space)
        self.all_measurements = torch.nn.Linear(50, self.features_dim, bias=False)
        torch.nn.init.zeros_(self.all_measurements.weight)
        scale = torch.ones(50)
        scale[:6] = 3.14
        scale[21:41] = 4.
        self.register_buffer("raw_scale", scale)

    def forward(self, obs):
        return super().forward(obs) + self.all_measurements(torch.asinh(obs / self.raw_scale))


def enable_all_measurements(model):
    """Expand the saved policy while preserving its weights and Adam moments."""
    policy = model.policy
    if isinstance(policy.features_extractor, FullPhysicalState):
        return
    if type(policy.features_extractor) is not PhysicalState or not policy.share_features_extractor:
        raise ValueError("Unexpected source state encoder")
    if len(policy.optimizer.param_groups) != 1:
        raise ValueError("Expected a single shared PPO optimizer group")
    full = FullPhysicalState(model.observation_space).to(policy.device)
    policy.features_extractor = full
    policy.pi_features_extractor = full
    policy.vf_features_extractor = full
    policy.features_extractor_class = FullPhysicalState
    model.policy_kwargs["features_extractor_class"] = FullPhysicalState
    # Existing parameters retain identity and optimizer state. Keep a single
    # parameter group in the construction order used by PPO on reloading.
    policy.optimizer.param_groups[0]["params"] = list(policy.parameters())

"""Observable single-frame image features for the direct-action PPO ablation."""
import copy

import torch
from torch import nn

from vision_policy import VisualFeatures


class VisibleColorMoments(VisualFeatures):
    """Append an initially silent pixel-space residual to the existing CNN."""

    def __init__(self, observation_space):
        super().__init__(observation_space)
        self.moment_projection = nn.Linear(11, 96, bias=False)
        self.register_buffer("grid", torch.linspace(-1., 1., 96), persistent=False)

    def moments(self, rgb):
        red, green, blue = torch.round(rgb * 255.).unbind(dim=1)
        visible = ((red - green > 45) & (red - blue > 35) & (red > 100)).float()
        mass = visible.sum((1, 2))
        weights = visible / mass.clamp(min=1.)[:, None, None]
        cx = (weights.sum(1) * self.grid).sum(1)
        cy = (weights.sum(2) * self.grid).sum(1)
        # Coordinates are image pixels in a [-1,1] frame. Occluded areas cannot contribute.
        dx = ((self.grid - cx[:, None]) * 6).clamp(-4, 4)
        dy = ((self.grid - cy[:, None]) * 6).clamp(-4, 4)
        x_powers = torch.stack((torch.ones_like(dx), dx, dx.square(), dx.pow(3)), dim=2)
        y_powers = torch.stack((torch.ones_like(dy), dy, dy.square(), dy.pow(3)), dim=1)
        # Entry [j, i] is the mean of dy**j * dx**i over visible pixels.
        central = (y_powers @ weights @ x_powers).clamp(-4, 4)
        seen = (mass >= 12.).float()
        stats = torch.stack((
            cx, cy, torch.log1p(mass) / 6.,
            central[:, 0, 2], central[:, 1, 1], central[:, 2, 0],
            central[:, 0, 3], central[:, 1, 2], central[:, 2, 1], central[:, 3, 0], seen,
        ), dim=1)
        return stats * seen[:, None]

    def forward(self, obs):
        features = self.camera(obs["rgb"]) + self.moment_projection(self.moments(obs["rgb"]))
        return torch.cat((features, obs["proprio"], obs["goal"]), dim=-1)


def transfer(original, spatial):
    with torch.no_grad():
        spatial.policy.features_extractor.moment_projection.weight.zero_()
        missing, extra = spatial.policy.load_state_dict(original.policy.state_dict(), strict=False)
    if extra or not missing or any(not name.endswith(".moment_projection.weight") for name in missing):
        raise ValueError(f"Unexpected policy transfer mismatch: {missing}, {extra}")
    src, dst = original.policy.optimizer, spatial.policy.optimizer
    if len(src.param_groups) != 1 or len(dst.param_groups) != 1:
        raise ValueError("This transfer expects one PPO optimizer parameter group")
    for key, value in src.param_groups[0].items():
        if key != "params":
            dst.param_groups[0][key] = copy.deepcopy(value)
    target = dict(spatial.policy.named_parameters())
    for name, p in original.policy.named_parameters():
        if p in src.state:
            dst.state[target[name]] = copy.deepcopy(src.state[p])
    spatial.num_timesteps = original.num_timesteps
    spatial._n_updates = original._n_updates
    return spatial

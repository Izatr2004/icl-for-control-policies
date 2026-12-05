"""One pixel-to-motor policy and deployment path for direct camera PPO and BC."""
import torch
from torch import nn
from stable_baselines3 import PPO
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class VisualFeatures(BaseFeaturesExtractor):
    def __init__(self, observation_space):
        super().__init__(observation_space, features_dim=96 + 16 + 2)
        if observation_space["rgb"].shape != (3, 96, 96):
            raise ValueError("Expected SB3's transposed 96×96 RGB camera")
        if observation_space["proprio"].shape != (16,) or observation_space["goal"].shape != (2,):
            raise ValueError("Expected 16 proprioceptive measurements and 2 goal coordinates")
        self.camera = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=5, stride=3, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=5, stride=2, padding=2), nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1), nn.ReLU(),
            nn.Flatten(), nn.Linear(32 * 4 * 4, 96), nn.ReLU(),
        )

    def forward(self, obs):
        # SB3 applies the same uint8-to-float normalization for both training methods.
        return torch.cat((self.camera(obs["rgb"]), obs["proprio"], obs["goal"]), dim=-1)


def make_camera_policy(env, seed):
    """Both objectives initialize an identical network; only PPO consumes rewards."""
    return PPO(
        "MultiInputPolicy", env, seed=seed, device="cpu", n_steps=256, batch_size=64,
        n_epochs=6, learning_rate=3e-4, gamma=.99, gae_lambda=.95,
        clip_range=.2, target_kl=.03,
        policy_kwargs=dict(
            features_extractor_class=VisualFeatures, activation_fn=nn.Tanh,
            net_arch=dict(pi=[128, 128], vf=[128, 128]), log_std_init=-.6,
        ),
    )

"""Give the PPO value function the remaining time in a finite-horizon episode."""
import copy

import gymnasium as gym
import numpy as np
import torch
from gymnasium import spaces
from torch import nn

from motor_ppo import (MOTOR_HORIZON, CameraFeatures, ContactPolicy, LiftConditionedPolicy,
                       RelativeMLP, StateFeatures)


def with_clock_space(observation_space):
    return spaces.Dict({**observation_space.spaces,
                        "time_remaining": spaces.Box(0., 1., (1,), dtype=np.float32)})


class CriticClock(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        self.observation_space = with_clock_space(env.observation_space)

    def packet(self, obs):
        return {**obs, "time_remaining": np.array([1.-self.tick/MOTOR_HORIZON], dtype=np.float32)}

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.tick = 0
        return self.packet(obs), info

    def step(self, action):
        obs, reward, ended, truncated, info = self.env.step(action)
        self.tick += 1
        return self.packet(obs), reward, ended, truncated, info


class ClockFeatures:
    def __init__(self, space):
        super().__init__(space)
        self._features_dim += 1

    def forward(self, obs):
        return torch.cat((super().forward(obs), obs["time_remaining"]), dim=1)


class ClockStateFeatures(ClockFeatures, StateFeatures):
    pass


class ClockCameraFeatures(ClockFeatures, CameraFeatures):
    pass


class DeadlineMLP(RelativeMLP):
    def forward_actor(self, features):
        return super().forward_actor(features[:, :-1])

    def forward_critic(self, features):
        latent = super().forward_critic(features[:, :-1])
        return torch.cat((latent, features[:, -1:]-.5), dim=1)


class DeadlineValue(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.slope = nn.Linear(base.in_features, 1)
        nn.init.zeros_(self.slope.weight)
        nn.init.zeros_(self.slope.bias)

    def forward(self, encoded):
        state, time = encoded[:, :-1], encoded[:, -1:]
        return self.base(state) + time*self.slope(state)


class DeadlinePolicy:
    def _build_mlp_extractor(self):
        self.mlp_extractor = DeadlineMLP(self.features_dim-1, self.net_arch, self.activation_fn,
                                         self.device, isinstance(self.features_extractor, CameraFeatures))
        self.mlp_extractor.read_last_lift = False

    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        self.value_net = DeadlineValue(self.value_net)
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1.), **self.optimizer_kwargs)

    def predict(self, observation, *args, **kwargs):
        # Deployment calls need only the original motor observations. The actor
        # discards the clock before the first layer, including for sampling.
        if "time_remaining" not in observation:
            shape = np.asarray(observation["last_action"]).shape[:-1] + (1,)
            observation = {**observation, "time_remaining": np.zeros(shape, dtype=np.float32)}
        return super().predict(observation, *args, **kwargs)


class DeadlineContactPolicy(DeadlinePolicy, ContactPolicy):
    pass


class DeadlineLiftPolicy(DeadlinePolicy, LiftConditionedPolicy):
    pass


def enable_deadline_critic(model):
    """Expand a continuation in place while preserving the actor, critic and optimizer."""
    parent = model.policy
    policy_type = {ContactPolicy: DeadlineContactPolicy, LiftConditionedPolicy: DeadlineLiftPolicy}[type(parent)]
    encoder = {StateFeatures: ClockStateFeatures, CameraFeatures: ClockCameraFeatures}[type(parent.features_extractor)]
    kwargs = {**model.policy_kwargs, "features_extractor_class": encoder}
    space = with_clock_space(model.observation_space)
    child = policy_type(space, model.action_space, model.lr_schedule, use_sde=model.use_sde, **kwargs).to(model.device)
    def map_name(name):
        return name.replace("value_net.", "value_net.base.", 1) if name.startswith("value_net.") else name
    parameters = {map_name(k): v for k,v in parent.state_dict().items()}
    missing, extra = child.load_state_dict(parameters, strict=False)
    if set(missing) != {"value_net.slope.weight", "value_net.slope.bias"} or extra:
        raise ValueError(f"Unexpected finite-horizon critic parameters: {missing}, {extra}")
    target = dict(child.named_parameters())
    if len(parent.optimizer.param_groups) != 1 or len(child.optimizer.param_groups) != 1:
        raise ValueError("Expected one PPO optimizer group")
    for k,v in parent.optimizer.param_groups[0].items():
        if k != "params":
            child.optimizer.param_groups[0][k] = copy.deepcopy(v)
    for name, param in parent.named_parameters():
        if param in parent.optimizer.state:
            child.optimizer.state[target[map_name(name)]] = copy.deepcopy(parent.optimizer.state[param])
    model.policy_class, model.policy_kwargs, model.policy = policy_type, kwargs, child
    model.observation_space = space
    model.rollout_buffer = model.rollout_buffer_class(model.n_steps, space, model.action_space, device=model.device,
        gamma=model.gamma, gae_lambda=model.gae_lambda, n_envs=model.n_envs, **model.rollout_buffer_kwargs)

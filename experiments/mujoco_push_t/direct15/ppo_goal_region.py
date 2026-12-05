"""Give rare, genuinely visited goal-region transitions more PPO minibatch coverage."""
import numpy as np
import torch
from stable_baselines3.common.buffers import DictRolloutBuffer
from stable_baselines3.common.type_aliases import DictRolloutBufferSamples


class GoalRegionBuffer(DictRolloutBuffer):
    def reset(self):
        super().reset()
        self.reached_overlap = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)

    def extra_indices(self):
        overlap = self.swap_and_flatten(self.reached_overlap[..., None]).ravel()
        # Every ordinary transition still appears once per epoch. Extra rows
        # are drawn only from the same rollout, with a cap on each individual
        # transition as well as on the total number of additional examples.
        repetitions = np.select(
            [overlap >= .90, overlap >= .75, overlap >= .50], [12, 6, 2], default=0
        )
        pool = np.repeat(np.arange(len(overlap)), repetitions)
        return np.random.permutation(pool)[:len(overlap) // 8]

    def get(self, batch_size=None):
        total = self.buffer_size * self.n_envs
        batch_size = batch_size or total
        batch_count = (total + batch_size - 1) // batch_size
        extra = np.array_split(self.extra_indices(), batch_count)
        for ordinary, indices in zip(super().get(batch_size), extra):
            if not len(indices):
                yield ordinary
                continue
            near = self._get_samples(indices)
            observations = {
                key: torch.cat((values, near.observations[key]))
                for key, values in ordinary.observations.items()
            }
            fields = [
                torch.cat((getattr(ordinary, name), getattr(near, name)))
                for name in ordinary._fields[1:]
            ]
            yield DictRolloutBufferSamples(observations, *fields)


def enable_goal_region_updates(model, gae_lambda):
    model.gae_lambda = gae_lambda
    model.rollout_buffer_class = GoalRegionBuffer
    model.rollout_buffer = GoalRegionBuffer(
        model.n_steps, model.observation_space, model.action_space,
        device=model.device, gamma=model.gamma, gae_lambda=gae_lambda,
        n_envs=model.n_envs, **model.rollout_buffer_kwargs
    )

"""Collect synchronized dynamics and camera replay rows from parkour observation groups."""

import torch

from world_model.envs.task_reader import ParkourTaskReader
from world_model.storage import ReplayBuffer, Transition


class ReplayCollector:
    """Call step once per action in a continuous Gymnasium vector rollout."""

    def __init__(self, env, dynamics_capacity, device="cpu"):
        self.env = env
        self.reader = ParkourTaskReader(env)
        self.dynamics_capacity = dynamics_capacity
        self.device = device
        self.replay_buffer = None
        self._previous_dones: tuple[torch.Tensor, torch.Tensor] | None = None

    @torch.no_grad()
    def step(self, observations, action):
        """Store one transition and return the ordinary env.step result."""
        fields = self.reader.replay_observations(observations)
        sim_ctx = self.reader.sim_context()
        saved_action = action.clone()

        result = self.env.step(action)
        _, _, terminated, truncated, _ = result
        previous_dones = self._previous_dones
        # The next replay row uses these flags. Isaac Lab reuses the buffers.
        self._previous_dones = terminated.clone(), truncated.clone()
        if previous_dones is None:
            previous_dones = torch.zeros_like(terminated), torch.zeros_like(truncated)
        previous_terminated, previous_truncated = previous_dones

        transition = Transition(
            **fields,
            action=saved_action,
            sim_ctx=sim_ctx,
            terminated=previous_terminated,
            truncated=previous_truncated,
        )
        if self.replay_buffer is None:
            self.replay_buffer = ReplayBuffer(
                transition.schema(),
                self.dynamics_capacity,
                action.shape[0],
                self.device,
            )
        self.replay_buffer.insert(transition)
        return result

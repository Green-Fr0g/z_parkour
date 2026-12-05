"""Velocity-conditioned Parkour actor using a depth latent."""

import torch
from torch import nn

from world_model.models import EmpiricalNormalization, MoE


class VisionVelocityActor(nn.Module):
    """Mix experts to turn proprioceptive history, command, and visual latent into raw actions."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        history_length: int,
        *,
        command_dim: int = 3,
        latent_dim: int = 128,
        hidden_dims: tuple[int, ...] = (512, 256, 128),
        num_experts: int = 3,
    ) -> None:
        super().__init__()
        if min(obs_dim, action_dim, history_length, command_dim, latent_dim) < 1:
            raise ValueError("Actor input, history, and action dimensions must be positive.")
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.history_length = history_length
        self.command_dim = command_dim
        self.latent_dim = latent_dim
        frame_dim = obs_dim + action_dim
        self.obs_normalizer = EmpiricalNormalization(frame_dim)
        self.command_normalizer = EmpiricalNormalization(command_dim)
        input_dim = history_length * frame_dim + command_dim + latent_dim
        self.network = MoE(input_dim, action_dim, hidden_dims, num_experts=num_experts)

    def _proprioception(self, actor_obs: torch.Tensor, pre_action: torch.Tensor, command: torch.Tensor) -> torch.Tensor:
        batch_shape = actor_obs.shape[:-2]
        if (
            actor_obs.shape[-2:] != (self.history_length, self.obs_dim)
            or pre_action.shape != (*batch_shape, self.history_length, self.action_dim)
            or command.shape != (*batch_shape, self.command_dim)
        ):
            raise ValueError("Expected aligned actor observation and previous-action histories and a current command.")
        return torch.cat((actor_obs, pre_action), dim=-1)

    @torch.no_grad()
    def update_normalization(self, actor_obs: torch.Tensor, pre_action: torch.Tensor, command: torch.Tensor) -> None:
        """Fit statistics using the newest frame of each history and its command."""
        proprioception = self._proprioception(actor_obs, pre_action, command)
        self.obs_normalizer.update(proprioception[..., -1, :])
        self.command_normalizer.update(command)

    def forward(
        self, actor_obs: torch.Tensor, pre_action: torch.Tensor, command: torch.Tensor, latent: torch.Tensor
    ) -> torch.Tensor:
        if latent.shape != (*actor_obs.shape[:-2], self.latent_dim):
            raise ValueError("Expected one visual latent with the configured width per observation history.")
        proprioception = self._proprioception(actor_obs, pre_action, command)
        sensor = self.obs_normalizer(proprioception).flatten(-2)
        return self.network(torch.cat((sensor, self.command_normalizer(command), latent), dim=-1))

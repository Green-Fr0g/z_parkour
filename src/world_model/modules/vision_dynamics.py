"""Joint prediction of robot dynamics, foot contacts, and visual latents."""

from typing import NamedTuple

import torch
from torch import nn

from world_model.models import EmpiricalNormalization

from .dynamics import _GenCoordDynamics
from .terrain_contact import TerrainContact


class VisionDynamicsOutput(NamedTuple):
    """Successor predictions for one control step."""

    next_state: torch.Tensor
    foot_contact_logits: torch.Tensor
    foot_contact_force: torch.Tensor
    next_latent: torch.Tensor


class VisionDynamics(_GenCoordDynamics):
    """Condition GenCoord dynamics on a depth latent and predict its residual."""

    def __init__(
        self,
        action_scale: torch.Tensor,
        action_offset: torch.Tensor,
        dt: float,
        decimation: int,
        *,
        latent_dim: int = 128,
        num_feet: int = 2,
        terrain_feature_dim: int = 0,
        hidden_dims: tuple[int, ...] = (2048, 2048, 2048),
        sim_context_scale: torch.Tensor | None = None,
        sim_context_midpoint: torch.Tensor | None = None,
        terrain_contact: TerrainContact | None = None,
    ) -> None:
        if latent_dim < 1:
            raise ValueError("Visual latent width must be positive.")
        super().__init__(
            action_scale,
            action_offset,
            dt,
            decimation,
            num_feet=num_feet,
            terrain_feature_dim=terrain_feature_dim,
            hidden_dims=hidden_dims,
            latent_dim=latent_dim,
            sim_context_scale=sim_context_scale,
            sim_context_midpoint=sim_context_midpoint,
            terrain_contact=terrain_contact,
        )
        self.latent_dim = latent_dim
        self.latent_normalizer = EmpiricalNormalization(latent_dim)
        self.latent_delta_normalizer = EmpiricalNormalization(latent_dim)
        output = self.network[-1]
        assert isinstance(output, nn.Linear)
        # Start with a copy of the current latent and learn the change from replay.
        nn.init.zeros_(output.weight[-latent_dim:])
        nn.init.zeros_(output.bias[-latent_dim:])

    @torch.no_grad()
    def update_latent_stats(self, start: torch.Tensor, targets: torch.Tensor) -> None:
        """Update statistics from an initial latent and its consecutive real successors.

        The final two axes of targets are time and latent width.
        """
        if (
            start.shape[-1:] != (self.latent_dim,)
            or targets.ndim != start.ndim + 1
            or targets.shape[:-2] != start.shape[:-1]
            or targets.shape[-1] != self.latent_dim
            or targets.shape[-2] < 1
        ):
            raise ValueError("Expected an initial latent and a nonempty sequence with matching batch shape and width.")
        previous = torch.cat((start.unsqueeze(-2), targets[..., :-1, :]), dim=-2)
        self.latent_normalizer.update(targets)
        self.latent_delta_normalizer.update(targets - previous)

    def forward(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        sim_ctx: torch.Tensor,
        latent: torch.Tensor,
        terrain_features: torch.Tensor | None = None,
    ) -> VisionDynamicsOutput:
        if latent.shape != (*state.shape[:-1], self.latent_dim):
            raise ValueError("Expected one visual latent with the configured width per state.")
        features, geometry = self._normalized_inputs(state, action, sim_ctx, terrain_features)
        features.append(self.latent_normalizer(latent))
        prediction = self.network(torch.cat(features, dim=-1))
        physical, delta = prediction.split((self._physical_prediction_dim, self.latent_dim), dim=-1)
        # Use the RMS of real increments to scale the residual around zero.
        scale = torch.hypot(self.latent_delta_normalizer.mean, self.latent_delta_normalizer.std).clamp_min(1e-3)
        next_latent = latent + delta.to(latent) * scale
        return VisionDynamicsOutput(*self._physical_output(state, physical, sim_ctx, geometry), next_latent)

# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""AMP discriminator and reward calculation over strided windows."""

from __future__ import annotations

import torch
from torch import autograd, nn

from rsl_rl.modules import EmpiricalNormalization


class Discriminator(nn.Module):
    """Least-squares discriminator over fixed-length AMP feature windows."""

    def __init__(
        self,
        observation_dim: int,
        num_frames: int = 2,
        hidden_dims: list[int] | tuple[int, ...] = (1024, 512, 256),
        obs_normalization: bool = False,
    ) -> None:
        """Create the discriminator MLP for the configured AMP feature window.

        Args:
            observation_dim: Feature dimension of one AMP frame.
            num_frames: Number of frames in each window.
            hidden_dims: Hidden dimensions of the discriminator MLP.
            obs_normalization: Whether to normalize each frame using shared running statistics.
        """
        super().__init__()
        if num_frames < 2:
            raise ValueError("AMP requires at least two frames per window")
        if observation_dim < 1 or not hidden_dims:
            raise ValueError("The AMP discriminator requires a positive feature width and at least one hidden layer")
        self.num_frames = num_frames
        self.observation_dim = observation_dim
        self.input_dim = observation_dim * num_frames
        self.obs_normalization = obs_normalization
        if obs_normalization:
            self.obs_normalizer = EmpiricalNormalization(observation_dim)
        else:
            self.obs_normalizer = nn.Identity()

        layers: list[nn.Module] = []
        input_dim = self.input_dim
        for output_dim in hidden_dims:
            layers.extend((nn.Linear(input_dim, output_dim), nn.ReLU()))
            input_dim = output_dim
        self.trunk = nn.Sequential(*layers)
        self.head = nn.Linear(input_dim, 1)

    def forward(self, windows: torch.Tensor) -> torch.Tensor:
        """Score windows of shape ``(batch_size, num_frames, observation_dim)``."""
        self._check_window_shape(windows)
        inputs = self.obs_normalizer(windows).flatten(1)
        return self.head(self.trunk(inputs))

    def reward(self, windows: torch.Tensor, coefficient: float) -> torch.Tensor:
        """Compute the positive-label least-squares AMP reward for each window."""
        with torch.no_grad():
            logits = self(windows)
            return coefficient * torch.clamp(1.0 - 0.25 * (logits - 1.0).square(), min=0.0).squeeze(-1)

    def gradient_penalty(self, expert_windows: torch.Tensor, coefficient: float = 10.0) -> torch.Tensor:
        """Penalize discriminator gradient magnitude with respect to normalized expert windows."""
        self._check_window_shape(expert_windows)
        inputs = self.obs_normalizer(expert_windows.detach()).flatten(1).requires_grad_(True)
        logits = self.head(self.trunk(inputs))
        gradients = autograd.grad(
            outputs=logits,
            inputs=inputs,
            grad_outputs=torch.ones_like(logits),
            create_graph=True,
            retain_graph=True,
        )[0]
        return coefficient * gradients.square().sum(dim=-1).mean()

    def update_normalization(self, windows: torch.Tensor) -> None:
        """Update shared per-frame statistics from a batch of policy and expert windows."""
        if not self.obs_normalization:
            return
        self._check_window_shape(windows)
        if windows.shape[0] > 0:
            frames = windows.flatten(0, 1)
            self.obs_normalizer.update(frames.detach())  # type: ignore

    def _check_window_shape(self, windows: torch.Tensor) -> None:
        """Check the batch, frame, and feature axes of the input windows."""
        if windows.ndim != 3 or windows.shape[1:] != (self.num_frames, self.observation_dim):
            raise ValueError(
                f"Expected AMP windows with shape (batch_size, {self.num_frames}, {self.observation_dim}), "
                f"got {tuple(windows.shape)}"
            )


class MultiDiscriminator(nn.Module):
    """Route each AMP window to the discriminator selected by its one-hot label.

    Windows have shape ``(batch_size, num_frames, observation_dim)`` and labels have shape
    ``(batch_size, num_discriminators)``. Column ``i`` selects discriminator ``i``.
    """

    def __init__(
        self,
        observation_dim: int,
        num_discriminators: int,
        num_frames: int = 2,
        hidden_dims: list[int] | tuple[int, ...] = (1024, 512, 256),
        obs_normalization: bool = False,
    ) -> None:
        """Create one independent discriminator per one-hot column."""
        super().__init__()
        if num_discriminators < 1:
            raise ValueError("MultiDiscriminator requires at least one discriminator")
        self.obs_normalization = obs_normalization
        self.discriminators = nn.ModuleList(
            Discriminator(observation_dim, num_frames, hidden_dims, obs_normalization)
            for _ in range(num_discriminators)
        )

    def forward(self, windows: torch.Tensor, one_hot: torch.Tensor) -> torch.Tensor:
        """Return one logit per window in the original batch order."""
        indices = self._get_window_indices(windows, one_hot)
        logits = [
            discriminator(windows.index_select(0, index))
            for discriminator, index in zip(self.discriminators, indices)
        ]
        return torch.cat(logits, dim=0).index_select(0, torch.cat(indices).argsort())

    def reward(self, windows: torch.Tensor, one_hot: torch.Tensor, coefficient: float = 1.0) -> torch.Tensor:
        """Compute one AMP reward per window using its selected discriminator."""
        with torch.no_grad():
            logits = self(windows, one_hot)
            return coefficient * torch.clamp(1.0 - 0.25 * (logits - 1.0).square(), min=0.0).squeeze(-1)

    def gradient_penalty(
        self, expert_windows: torch.Tensor, one_hot: torch.Tensor, coefficient: float = 10.0
    ) -> torch.Tensor:
        """Average the gradient penalty over the routed expert windows."""
        indices = self._get_window_indices(expert_windows, one_hot)
        penalty = expert_windows.new_zeros(())
        for discriminator, index in zip(self.discriminators, indices):
            if index.numel() > 0:
                group_penalty = discriminator.gradient_penalty(expert_windows.index_select(0, index), coefficient)
                penalty = penalty + group_penalty * (index.numel() / expert_windows.shape[0])
        return penalty

    def update_normalization(self, windows: torch.Tensor, one_hot: torch.Tensor) -> None:
        """Update each discriminator's frame statistics from its assigned windows."""
        if not self.obs_normalization or not self.training:
            return
        indices = self._get_window_indices(windows, one_hot)
        if torch.distributed.is_initialized():
            # EmpiricalNormalization requires every rank to participate for each updated group.
            active_ranks = torch.tensor([index.numel() > 0 for index in indices], device=windows.device, dtype=torch.long)
            torch.distributed.all_reduce(active_ranks)
            if ((active_ranks > 0) & (active_ranks < torch.distributed.get_world_size())).any():
                raise ValueError("Each active AMP discriminator needs samples on every rank to update normalization")

        for discriminator, index in zip(self.discriminators, indices):
            if index.numel() > 0:
                discriminator.update_normalization(windows.index_select(0, index))

    def _get_window_indices(self, windows: torch.Tensor, one_hot: torch.Tensor) -> list[torch.Tensor]:
        """Validate the inputs and return the batch indices for each discriminator."""
        self.discriminators[0]._check_window_shape(windows)
        expected_shape = (windows.shape[0], len(self.discriminators))
        if one_hot.shape != expected_shape:
            raise ValueError(f"Expected one-hot labels with shape {expected_shape}, got {tuple(one_hot.shape)}")
        if one_hot.device != windows.device:
            raise ValueError("AMP windows and one-hot labels must be on the same device")

        selected = one_hot == 1
        if not ((selected | (one_hot == 0)).all() & (selected.sum(dim=1) == 1).all()):
            raise ValueError("Each AMP label must contain exactly one 1 and otherwise only 0s")
        return [column.nonzero().squeeze(-1) for column in selected.unbind(dim=1)]

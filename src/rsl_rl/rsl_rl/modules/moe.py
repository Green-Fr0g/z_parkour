# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


from __future__ import annotations

import math

import torch
import torch.nn as nn

from rsl_rl.utils import resolve_nn_activation


class MixtureOfExperts(nn.Module):
    """Top-k mixture-of-experts network with a shared output projection.

    Each expert independently maps the input to the final hidden dimension. A learned gate selects the top-k experts
    for every input, combines their features, and applies one shared output layer. Keeping the output projection
    shared supports the distribution-specific initialization used by :class:`~rsl_rl.models.MLPModel`.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int | tuple[int, ...] | list[int],
        hidden_dims: tuple[int, ...] | list[int] = (256, 256, 256),
        num_experts: int = 4,
        top_k: int | None = 2,
        activation: str = "elu",
    ) -> None:
        """Initialize the mixture-of-experts network.

        Args:
            input_dim: Dimension of the input.
            output_dim: Dimension or shape of the output.
            hidden_dims: Expert hidden dimensions. The last dimension is the shared feature dimension.
            num_experts: Number of independently parameterized experts.
            top_k: Number of experts selected for each input. ``None`` selects all experts.
            activation: Activation function between expert hidden layers.

        Raises:
            ValueError: If the expert count, top-k value, or hidden dimensions are invalid.
        """
        super().__init__()

        if num_experts < 1:
            raise ValueError(f"num_experts must be positive, got {num_experts}")
        if top_k is not None and (top_k < 1 or top_k > num_experts):
            raise ValueError(f"top_k must be between 1 and num_experts ({num_experts}), got {top_k}")
        if any(dim < 1 for dim in hidden_dims):
            raise ValueError(f"hidden_dims must contain positive dimensions, got {hidden_dims}")

        self.num_experts = num_experts
        self.top_k = num_experts if top_k is None else top_k
        self.feature_dim = hidden_dims[-1] if hidden_dims else input_dim
        self.output_shape = (output_dim,) if isinstance(output_dim, int) else tuple(output_dim)
        output_size = math.prod(self.output_shape)

        expert_hidden_dims = list(hidden_dims[:-1])
        activation_mod = resolve_nn_activation(activation)
        self.experts = nn.ModuleList()
        for _ in range(num_experts):
            layers: list[nn.Module] = []
            in_features = input_dim
            for out_features in expert_hidden_dims:
                layers.extend([nn.Linear(in_features, out_features), activation_mod])
                in_features = out_features
            layers.append(nn.Linear(in_features, self.feature_dim))
            self.experts.append(nn.Sequential(*layers))

        self.gate = nn.Linear(input_dim, num_experts)
        self._output_layer = nn.Linear(self.feature_dim, output_size)

    @property
    @torch.jit.unused
    def output_layer(self) -> nn.Linear:
        """Return the shared output layer for distribution-specific initialization."""
        return self._output_layer

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Route each input to its top-k experts and combine their outputs."""
        batch_shape = x.shape[:-1]
        flat_x = x.reshape(-1, x.shape[-1])
        gate_logits = self.gate(flat_x)
        selected_logits, selected_experts = torch.topk(gate_logits, self.top_k, dim=-1)
        selected_weights = torch.softmax(selected_logits, dim=-1)

        features = flat_x.new_zeros((flat_x.shape[0], self.feature_dim))
        for expert_id, expert in enumerate(self.experts):
            assignments = torch.nonzero(selected_experts == expert_id, as_tuple=False)
            if assignments.numel() > 0:
                batch_indices = assignments[:, 0]
                top_k_indices = assignments[:, 1]
                expert_inputs = flat_x.index_select(0, batch_indices)
                expert_outputs = expert(expert_inputs)
                expert_weights = selected_weights[batch_indices, top_k_indices].unsqueeze(-1)
                features = features.index_add(0, batch_indices, expert_outputs * expert_weights)

        output = self._output_layer(features)
        return output.reshape(*batch_shape, *self.output_shape)

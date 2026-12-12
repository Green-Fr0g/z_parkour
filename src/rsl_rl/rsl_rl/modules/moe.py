# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


from __future__ import annotations

import torch
import torch.nn as nn

from rsl_rl.modules.mlp import MLP


class MoE(nn.Module):
    """Mixture of MLP experts with top-k routing."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int | tuple[int, ...] | list[int],
        hidden_dims: tuple[int, ...] | list[int] = (256, 128, 128),
        num_experts: int = 3,
        top_k: int | None = None,
        activation: str = "elu",
        last_activation: str | None = None,
    ) -> None:
        """Initialize the mixture of experts.

        Args:
            input_dim: Dimension of the input.
            output_dim: Dimension of each expert output. Tuple and list values are used as output shapes.
            hidden_dims: Dimensions of the hidden layers in each expert.
            num_experts: Number of MLP experts.
            top_k: Number of experts selected for each input. Defaults to ``num_experts``.
            activation: Activation function used in each expert.
            last_activation: Optional activation function applied to each expert output.
        """
        super().__init__()

        if num_experts < 1:
            raise ValueError(f"num_experts must be positive, got {num_experts}.")
        top_k = num_experts if top_k is None else top_k
        if top_k < 1 or top_k > num_experts:
            raise ValueError(f"top_k must be between 1 and num_experts ({num_experts}), got {top_k}.")

        self.num_experts = num_experts
        self.top_k = top_k
        self.router = nn.Linear(input_dim, num_experts)
        self.experts = nn.ModuleList([
            MLP(input_dim, output_dim, hidden_dims, activation, last_activation) for _ in range(num_experts)
        ])

    def init_weights(self, scales: float | tuple[float]) -> None:
        """Initialize expert and router weights.

        Args:
            scales: Scale factor for the expert MLP weights. The router uses a gain of 1.0.
        """
        for expert in self.experts:
            expert.init_weights(scales)
        nn.init.orthogonal_(self.router.weight, gain=1.0)
        nn.init.zeros_(self.router.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Combine the top-k expert outputs for each input."""
        router_logits = self.router(x)
        top_k_logits, top_k_indices = torch.topk(router_logits, self.top_k, dim=-1)
        top_k_weights = torch.softmax(top_k_logits, dim=-1)
        routing_weights = torch.zeros_like(router_logits).scatter_(-1, top_k_indices, top_k_weights)

        expert_outputs = torch.stack([expert(x) for expert in self.experts], dim=-2)
        return torch.sum(expert_outputs * routing_weights.unsqueeze(-1), dim=-2)

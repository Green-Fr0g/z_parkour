"""Dense mixture of MLP experts with a learned softmax gate."""

import torch
from torch import nn

from .mlp import MLP


class MoE(nn.Module):
    """Mix expert predictions per sample, retaining the MLP output shape."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int | tuple[int, ...] | list[int],
        hidden_dims: tuple[int, ...] | list[int],
        num_experts: int,
        activation: str = "elu",
    ) -> None:
        super().__init__()
        if num_experts < 1:
            raise ValueError("num_experts must be positive")
        self.gate = nn.Linear(input_dim, num_experts)
        self.experts = nn.ModuleList(MLP(input_dim, output_dim, hidden_dims, activation) for _ in range(num_experts))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights = self.gate(x).softmax(dim=-1)
        expert_axis = x.ndim - 1
        outputs = torch.stack([expert(x) for expert in self.experts], dim=expert_axis)
        weights = weights.reshape(*weights.shape, *([1] * (outputs.ndim - weights.ndim)))
        return (weights * outputs).sum(dim=expert_axis)

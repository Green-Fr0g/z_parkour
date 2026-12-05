"""Empirical normalization with running population statistics."""

from __future__ import annotations

import math

import torch
import torch.distributed as dist
from torch import nn


class EmpiricalNormalization(nn.Module):
    """Normalize trailing features using statistics updated explicitly in training mode."""

    def __init__(self, shape: int | tuple[int, ...] | list[int], eps: float = 1e-2, until: int | None = None):
        super().__init__()
        self.shape = (shape,) if isinstance(shape, int) else tuple(shape)
        if not self.shape or min(self.shape) < 1 or not math.isfinite(eps) or eps <= 0:
            raise ValueError("Expected a positive feature shape and a finite positive eps.")
        self.eps = eps
        self.until = until
        self.register_buffer("_mean", torch.zeros(self.shape))
        self.register_buffer("_var", torch.ones(self.shape))
        self.register_buffer("_std", torch.ones(self.shape))
        self.register_buffer("count", torch.zeros((), dtype=torch.long))

    @property
    def mean(self) -> torch.Tensor:
        return self._mean.clone()

    @property
    def std(self) -> torch.Tensor:
        return self._std.clone()

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return (values - self._mean) / (self._std + self.eps)

    def inverse(self, values: torch.Tensor) -> torch.Tensor:
        return values * (self._std + self.eps) + self._mean

    @torch.no_grad()
    def update(self, values: torch.Tensor) -> None:
        """Merge all leading batch dimensions into the running statistics."""
        if not self.training or (self.until is not None and self.count >= self.until):
            return
        if values.shape[-len(self.shape) :] != self.shape:
            raise ValueError(f"Expected values with trailing shape {self.shape}.")
        samples = values.reshape(-1, *self.shape).to(self._mean)
        num_samples = samples.shape[0]
        distributed = dist.is_initialized()
        if not num_samples and not distributed:
            return
        batch_count = self.count.new_tensor(num_samples)
        if num_samples:
            batch_var, batch_mean = torch.var_mean(samples, dim=0, correction=0)
        else:
            batch_var = torch.zeros_like(self._var)
            batch_mean = torch.zeros_like(self._mean)
        if distributed:
            mean_sum = batch_mean * num_samples
            dist.all_reduce(batch_count)
            dist.all_reduce(mean_sum)
            global_mean = mean_sum / batch_count.clamp_min(1)
            var_sum = (batch_var + (batch_mean - global_mean).square()) * num_samples
            dist.all_reduce(var_sum)
            batch_mean = global_mean
            batch_var = var_sum / batch_count.clamp_min(1)

        self.count.add_(batch_count)
        fraction = (batch_count / self.count.clamp_min(1)).to(self._mean)
        delta = batch_mean - self._mean
        self._mean.lerp_(batch_mean, fraction)
        self._var.lerp_(batch_var, fraction)
        self._var.add_(delta.square() * fraction * (1 - fraction))
        self._std.copy_(self._var.sqrt())

"""Uniform observation noise in the Parkour actor's proprioception order."""

import math
from collections.abc import Mapping

import torch


def proprio_noise_bounds(config: Mapping[str, float], reference: torch.Tensor) -> torch.Tensor | None:
    """Build per-channel noise half-widths using the action width to count joints."""
    num_joints = reference.shape[-1]
    widths = {"projected_gravity": 3, "base_ang_vel": 3, "joint_pos": num_joints, "joint_vel": num_joints}
    if unknown := config.keys() - widths.keys():
        raise ValueError(f"Unknown proprioception noise terms: {sorted(unknown)}")
    bounds = [config.get(name, 0.0) for name in widths]
    if any(not math.isfinite(bound) or bound < 0 for bound in bounds):
        raise ValueError("Proprioception noise half-widths must be finite and nonnegative.")
    if not any(bounds):
        return None
    return torch.cat(
        [reference.new_full((width,), bound) for width, bound in zip(widths.values(), bounds, strict=True)]
    )


def add_proprio_noise(observation: torch.Tensor, bounds: torch.Tensor | None) -> torch.Tensor:
    """Sample independent additive noise while retaining observation gradients."""
    if bounds is None:
        return observation
    return observation + (2.0 * torch.rand_like(observation) - 1.0) * bounds

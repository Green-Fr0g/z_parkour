"""TGI foothold scoring shared by the simulator and world model."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.utils.math import quat_apply, yaw_quat

if TYPE_CHECKING:
    from collections.abc import Callable

    from ..terrains.heightmap import TerrainHeightMap


def sole_sample_grid(
    reference: torch.Tensor,
    sole_local_x_start: float,
    sole_local_x_spacing: float,
    sole_local_y_start: float,
    sole_local_y_spacing: float,
    sole_local_z: float,
) -> torch.Tensor:
    """Build the 5 × 3 grid in foot-link coordinates."""
    indices = torch.arange(5, device=reference.device, dtype=reference.dtype)
    x = sole_local_x_start + sole_local_x_spacing * indices
    y = sole_local_y_start + sole_local_y_spacing * indices[:3]
    xy = torch.cartesian_prod(x, y)
    return torch.cat((xy, torch.full_like(xy[:, :1], sole_local_z)), dim=-1)


def sole_center_and_offsets(sole_points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the link-local sole center and the grid offsets around it."""
    center = (sole_points.amin(dim=0) + sole_points.amax(dim=0)) / 2
    return center, sole_points - center


def sole_samples(sole_pos_w: torch.Tensor, foot_quat_w: torch.Tensor, sole_offsets: torch.Tensor) -> torch.Tensor:
    """Rotate the grid only in yaw around the world-space sole center."""
    return sole_pos_w.unsqueeze(-2) + quat_apply(yaw_quat(foot_quat_w).unsqueeze(-2), sole_offsets)


def unsupported_sole_fraction(
    samples_xy: torch.Tensor,
    center_xy: torch.Tensor,
    height_query: Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
    nearest_height_query: Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
) -> torch.Tensor:
    """Measure the unsupported share using nearest heights and bilinear gradients."""
    xy = torch.cat((samples_xy, center_xy.unsqueeze(-2)), dim=-2)
    heights, valid = height_query(xy)
    nearest_heights, nearest_valid = nearest_height_query(xy)
    rel = (heights[..., :-1] - heights[..., -1:]).clamp(-1.0, 1.0)
    rel = torch.where(valid[..., :-1] & valid[..., -1:], rel, 0.0)
    nearest_rel = (nearest_heights[..., :-1] - nearest_heights[..., -1:]).clamp(-1.0, 1.0)
    rel = rel + (nearest_rel - rel).detach()
    unsupported = torch.sigmoid((rel.abs() - 0.03) / 0.01)
    return torch.where(nearest_valid[..., :-1] & nearest_valid[..., -1:], unsupported, 1.0).mean(dim=-1)


def foothold_penalty(
    foot_pos_w: torch.Tensor,
    foot_quat_w: torch.Tensor,
    contact: torch.Tensor,
    sole_points: torch.Tensor,
    height_map: TerrainHeightMap,
) -> torch.Tensor:
    """Sum the geometric and smooth support penalties, weighted by contact."""
    center, offsets = sole_center_and_offsets(sole_points)
    center_w = foot_pos_w + quat_apply(foot_quat_w, center)
    samples_xy = sole_samples(center_w, foot_quat_w, offsets)[..., :2]
    unsupported = unsupported_sole_fraction(samples_xy, center_w[..., :2], height_map.query, height_map.query_nearest)
    unsupported_field = 1.0 - height_map.query_support(samples_xy).mean(dim=-1)
    return (contact * (unsupported + unsupported_field)).sum(dim=-1)

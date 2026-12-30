"""Foot, terrain, and goal observations for Task 1."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch

from isaaclab.utils.math import quat_apply, quat_apply_inverse, quat_apply_yaw, yaw_quat

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv, ManagerBasedRLEnv
    from isaaclab.managers import SceneEntityCfg

    from .commands import ParkourGoalCommand


def goal_offset_xy(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Return the active goal's forward and lateral offsets in meters in the root yaw frame."""
    command = cast("ParkourGoalCommand", env.command_manager.get_term(command_name))
    data = command.robot.data
    offset_xy = command.goal_pos_w[:, :2] - data.root_link_pos_w.torch[:, :2]
    offset_w = torch.cat((offset_xy, torch.zeros_like(offset_xy[:, :1])), dim=-1)
    return quat_apply_inverse(yaw_quat(data.root_link_quat_w.torch), offset_w)[:, :2]


def feet_contact(env: ManagerBasedEnv, sensor_cfg: SceneEntityCfg, threshold: float) -> torch.Tensor:
    """Return one contact flag per foot from terrain-only normal forces."""
    sensor = env.scene.sensors[sensor_cfg.name]
    forces = sensor.data.normal_force_matrix_w.torch[:, sensor_cfg.body_ids]
    return (forces.norm(dim=-1) > threshold).any(dim=-1).to(forces.dtype)


def feet_scan(
    env: ManagerBasedEnv,
    asset_cfg: SceneEntityCfg,
    sole_center_local: tuple[float, float, float],
    grid_size: tuple[int, int],
    grid_spacing: float,
) -> torch.Tensor:
    """Return sole-centered height maps with one horizontal, yaw-aligned grid per foot.

    Values are sole center Z minus terrain Z in meters. X varies fastest within each
    foot's flattened grid, and invalid terrain samples return 1.
    """
    data = env.scene[asset_cfg.name].data
    foot_pos = data.body_link_pos_w.torch[:, asset_cfg.body_ids]
    foot_quat = data.body_link_quat_w.torch[:, asset_cfg.body_ids]
    sole_offset = foot_pos.new_tensor(sole_center_local).expand_as(foot_pos)
    sole_pos = foot_pos + quat_apply(foot_quat, sole_offset)

    nx, ny = grid_size
    x = (torch.arange(nx, device=foot_pos.device, dtype=foot_pos.dtype) - (nx - 1) / 2) * grid_spacing
    y = (torch.arange(ny, device=foot_pos.device, dtype=foot_pos.dtype) - (ny - 1) / 2) * grid_spacing
    grid_y, grid_x = torch.meshgrid(y, x, indexing="ij")
    offsets_local = torch.stack((grid_x, grid_y, torch.zeros_like(grid_x)), dim=-1).reshape(-1, 3)
    offsets_w = quat_apply_yaw(foot_quat.unsqueeze(-2), offsets_local)
    points_xy = sole_pos[..., None, :2] + offsets_w[..., :2]

    heights, valid = env.scene.terrain.get_height_map().query_nearest(points_xy)
    clearance = sole_pos[..., 2:3] - heights
    return clearance.clamp(-1.0, 1.0).masked_fill(~valid, 1.0).flatten(start_dim=1)


def terrain_height_grid(
    env: ManagerBasedEnv,
    asset_cfg: SceneEntityCfg,
    grid_size: tuple[int, int],
    grid_spacing: float,
    nominal_height: float,
) -> torch.Tensor:
    """Return clipped root clearance relative to the nominal height on a yaw-aligned grid.

    X varies fastest in the flattened grid. Invalid terrain samples return 1.
    """
    data = env.scene[asset_cfg.name].data
    root_pos = data.root_link_pos_w.torch

    nx, ny = grid_size
    x = (torch.arange(nx, device=root_pos.device, dtype=root_pos.dtype) - (nx - 1) / 2) * grid_spacing
    y = (torch.arange(ny, device=root_pos.device, dtype=root_pos.dtype) - (ny - 1) / 2) * grid_spacing
    grid_y, grid_x = torch.meshgrid(y, x, indexing="ij")
    offsets_local = torch.stack((grid_x, grid_y, torch.zeros_like(grid_x)), dim=-1).reshape(-1, 3)
    offsets_w = quat_apply_yaw(data.root_link_quat_w.torch[:, None, :], offsets_local)
    points_w = root_pos[:, None, :] + offsets_w

    heights, valid = env.scene.terrain.get_height_map().query(points_w[..., :2])
    clearance = root_pos[:, 2:3] - heights - nominal_height
    return clearance.clamp(-1.0, 1.0).masked_fill(~valid, 1.0)

"""Terrain-dependent episode terminations for Task 1."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from .commands import ParkourGoalCommand

if TYPE_CHECKING:
    import torch

    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import SceneEntityCfg


def terrain_out_of_bounds(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Return whether the robot's root has left its assigned terrain tile."""
    terrain = env.scene.terrain
    root_xy = env.scene[asset_cfg.name].data.root_link_pos_w.torch[:, :2]
    offset_xy = root_xy - terrain.env_origins[:, :2]
    size_x, size_y = terrain.cfg.terrain_generator.size
    return (offset_xy[:, 0].abs() > 0.5 * size_x) | (offset_xy[:, 1].abs() > 0.5 * size_y)


def root_clearance_below_minimum(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, minimum_height: float
) -> torch.Tensor:
    """Return whether the root is below the minimum clearance over valid terrain."""
    root_pos = env.scene[asset_cfg.name].data.root_link_pos_w.torch
    terrain_height, valid = env.scene.terrain.get_height_map().query_nearest(root_pos[:, :2])
    return valid & (root_pos[:, 2] - terrain_height < minimum_height)


def first_goal_success_at_timeout(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Report goal success among timeouts without introducing an earlier ending."""
    termination = env.termination_manager
    command = cast("ParkourGoalCommand", env.command_manager.get_term(command_name))
    reached = command.finish_episode(slice(None))
    # This diagnostic runs after the time-out and failure terms.
    return termination.get_term("time_out") & ~termination.terminated & reached

"""Terrain-dependent episode terminations for Parkour."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import SceneEntityCfg


def fallen_into_gap(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, min_hole_clearance: float) -> torch.Tensor:
    """Terminate when the root is too close to the highest nearby terrain."""
    data = env.scene[asset_cfg.name].data
    root_pos = data.root_link_pos_w.torch
    if min_hole_clearance <= 0:
        return torch.zeros_like(root_pos[..., 2], dtype=torch.bool)
    height_map = env.scene.terrain.get_height_map()
    clearance = height_map.hole_clearance(root_pos, data.root_link_quat_w.torch)
    return clearance < min_hole_clearance

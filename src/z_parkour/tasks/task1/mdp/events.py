"""Domain-randomization events for Task 1."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import warp as wp

from isaaclab.utils import math as math_utils

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import SceneEntityCfg


def randomize_camera_mount(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor | slice | None,
    asset_cfg: SceneEntityCfg,
    pose_range: dict[str, tuple[float, float]],
) -> None:
    """Sample each ray-cast camera's link-relative installation from its nominal pose.

    从 z_parkour_0/src/z_parkour/tasks/parkour/mdp/events.py 迁移，保留原实现。
    """
    camera = env.scene[asset_cfg.name]
    rows = slice(None) if env_ids is None else env_ids
    # These per-environment extrinsics are consumed directly by the multi-mesh ray caster.
    positions = wp.to_torch(camera._offset_pos_wp)
    orientations = wp.to_torch(camera._offset_quat_wp)
    delta = math_utils.sample_uniform_from_ranges(
        pose_range, ("x", "y", "z", "roll", "pitch", "yaw"), positions[rows].shape[0], camera.device
    )
    offset = camera.cfg.offset
    quat = math_utils.convert_camera_frame_orientation_convention(
        orientations.new_tensor([offset.rot]), origin=offset.convention, target="world"
    )
    angles = torch.stack(math_utils.euler_xyz_from_quat(quat), dim=-1)
    positions[rows] = positions.new_tensor(offset.pos) + delta[:, :3]
    orientations[rows] = math_utils.quat_from_euler_xyz(*(angles + delta[:, 3:]).unbind(-1))

"""Foot, terrain, goal, and depth observations for Task 1."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, cast

import torch

from isaaclab.managers import ManagerTermBase
from isaaclab.utils.math import quat_apply, quat_apply_inverse, quat_apply_yaw, yaw_quat

from ..utils import depth_augmentation as aug

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv, ManagerBasedRLEnv
    from isaaclab.managers import ObservationTermCfg, SceneEntityCfg

    from .commands import ParkourGoalCommand


def amp_feature(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Pass the complete raw NPZ-like robot data to the AMP algorithm."""
    data = env.scene[asset_cfg.name].data
    return torch.cat(
        (
            data.joint_pos.torch.flatten(start_dim=1),
            data.joint_vel.torch.flatten(start_dim=1),
            data.body_link_pos_w.torch.flatten(start_dim=1),
            data.body_link_quat_w.torch.flatten(start_dim=1),
            data.body_link_lin_vel_w.torch.flatten(start_dim=1),
            data.body_link_ang_vel_w.torch.flatten(start_dim=1),
        ),
        dim=-1,
    )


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


# ==============================================================================
# Visual observations
# ==============================================================================


class DepthImage(ManagerTermBase):
    """单目深度观测，按相机帧缓存处理后的图像。

    从 z_parkour_0/src/z_parkour/tasks/parkour/mdp/observations.py 迁移，保留原实现。
    """

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)
        self._has_reset = torch.ones(env.num_envs, device=env.device, dtype=torch.bool)
        self._last_camera_frame = torch.full((env.num_envs,), -1, device=env.device, dtype=torch.long)
        self._cached_depth: torch.Tensor | None = None

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        rows = slice(None) if env_ids is None else env_ids
        self._has_reset[rows] = True
        self._last_camera_frame[rows] = -1

    def _new_camera_frame_ids(
        self, env: ManagerBasedEnv, sensor_cfg: SceneEntityCfg
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the current camera frame and environments that need processing."""
        camera_frame = env.scene.sensors[sensor_cfg.name].frame.to(device=env.device, dtype=torch.long)
        update = self._has_reset | (camera_frame > self._last_camera_frame)
        if self._cached_depth is None:
            update = torch.ones_like(update)
        env_ids = update.nonzero(as_tuple=False).squeeze(-1)
        return camera_frame, env_ids

    def _store_camera_frames(
        self,
        camera_frame: torch.Tensor,
        env_ids: torch.Tensor,
        depth: torch.Tensor,
    ) -> None:
        """Cache processed images and advance the per-environment camera frame counters."""
        if self._cached_depth is None:
            self._cached_depth = depth.new_empty((camera_frame.shape[0], *depth.shape[1:]))
        self._cached_depth[env_ids] = depth
        self._last_camera_frame[env_ids] = camera_frame[env_ids]
        self._has_reset[env_ids] = False

    @staticmethod
    def _camera_depth(env: ManagerBasedEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
        """读取单目相机的米制深度，排列为 (N, 1, H, W)。"""
        depth = env.scene.sensors[sensor_cfg.name].data.output["distance_to_image_plane"].torch
        return depth.permute(0, 3, 1, 2)

    @staticmethod
    def _crop_depth(depth: torch.Tensor, crop: tuple[int, int, int, int]) -> torch.Tensor:
        """按上、下、左、右边距裁剪相机图像。"""
        height, width = depth.shape[-2:]
        top, bottom, left, right = crop
        if min(crop) < 0 or top + bottom >= height or left + right >= width:
            raise ValueError(f"Invalid depth crop {crop} for image size {(height, width)}")
        return depth[:, :, top : height - bottom, left : width - right]

    def __call__(
        self,
        env: ManagerBasedEnv,
        sensor_cfg: SceneEntityCfg,
        crop: tuple[int, int, int, int],
        depth_range: tuple[float, float],
    ) -> torch.Tensor:
        """返回按相机帧缓存的裁剪、归一化单帧深度图。"""
        camera_frame, env_ids = self._new_camera_frame_ids(env, sensor_cfg)
        if env_ids.numel() > 0:
            depth = self._crop_depth(self._camera_depth(env, sensor_cfg)[env_ids], crop)
            depth = aug.normalize_depth(depth, *depth_range)
            self._store_camera_frames(camera_frame, env_ids, depth)
        return self._cached_depth.clone()


class HiwDepthImage(DepthImage):
    """《Hiking in the Wild》仿真深度观测，按相机帧维护历史。

    从 z_parkour_0/src/z_parkour/tasks/parkour/mdp/observations.py 迁移，保留原实现。
    """

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedRLEnv) -> None:
        super().__init__(cfg, env)
        self._env = env
        self._has_reset = torch.ones(env.num_envs, device=env.device, dtype=torch.bool)
        self._first_camera_frame = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)
        self._last_camera_frame = torch.full((env.num_envs,), -1, device=env.device, dtype=torch.long)
        self._history: torch.Tensor | None = None

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        rows = slice(None) if env_ids is None else env_ids
        self._has_reset[rows] = True
        self._last_camera_frame[rows] = -1

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        sensor_cfg: SceneEntityCfg,
        crop: tuple[int, int, int, int],
        depth_range: tuple[float, float],
        noise_std: float,
        patch_hw: tuple[int, int],
        patch_probability: float,
        blur_kernel_size: int,
        blur_sigma: float,
        dropout_probability: float,
        dropout_mean: float,
        dropout_std: float,
        frames: int = 1,
        stride: int = 1,
        apply_augmentation: bool = True,
    ) -> torch.Tensor:
        """Return camera frames as CNN channels, with optional augmentation before caching."""
        if frames < 1 or stride < 1:
            raise ValueError("Depth history frames and stride must be positive.")
        capacity = 1 + (frames - 1) * stride
        raw_depth = self._camera_depth(env, sensor_cfg)
        camera = env.scene.sensors[sensor_cfg.name]
        camera_frame = camera.frame.to(device=env.device, dtype=torch.long)
        history = self._history
        initialize = self._has_reset | (self._last_camera_frame < 0)
        new_frame = camera_frame > self._last_camera_frame
        if history is None or initialize.any() or new_frame.any():
            depth = self._crop_depth(raw_depth, crop)
            if apply_augmentation:
                depth = aug.range_gaussian_noise(depth, *depth_range, std=noise_std)
                depth = aug.disparity_artifacts(depth, patch_hw, patch_probability, white_depth=depth_range[1])
                depth = aug.gaussian_depth_blur(depth, kernel_size=blur_kernel_size, sigma=blur_sigma)
            depth = aug.normalize_depth(depth, *depth_range)
            if apply_augmentation:
                depth = aug.depth_frame_dropout(depth, dropout_probability, mean=dropout_mean, std=dropout_std).clamp(
                    0, 1
                )
            if history is None:
                history = depth.new_empty((env.num_envs, capacity, *depth.shape[-2:]))
                self._history = history

        if initialize.any():
            init_ids = initialize.nonzero(as_tuple=False).squeeze(-1)
            history[init_ids] = depth[init_ids, 0].unsqueeze(1)
            self._first_camera_frame[init_ids] = camera_frame[init_ids]
            self._has_reset[init_ids] = False
        update_ids = new_frame & ~initialize
        if update_ids.any():
            env_ids = update_ids.nonzero(as_tuple=False).squeeze(-1)
            slots = camera_frame[env_ids].remainder(capacity)
            history[env_ids, slots] = depth[env_ids, 0]
        self._last_camera_frame = torch.where(initialize | new_frame, camera_frame, self._last_camera_frame)

        frame_ids = self._last_camera_frame[:, None] - stride * torch.arange(frames, device=env.device)
        frame_ids = torch.maximum(frame_ids, self._first_camera_frame[:, None])
        slots = frame_ids.remainder(capacity)
        env_ids = torch.arange(env.num_envs, device=env.device)[:, None]
        return history[env_ids, slots]

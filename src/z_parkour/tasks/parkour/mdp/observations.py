"""Depth and encoder observations for velocity-conditioned locomotion."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase
from isaaclab.utils.math import matrix_from_quat, quat_apply_inverse, quat_apply_yaw, subtract_frame_transforms

from z_parkour.tasks.parkour.utils import depth_augmentation as aug

if TYPE_CHECKING:
    from collections.abc import Sequence

    from isaaclab.envs import ManagerBasedEnv, ManagerBasedRLEnv
    from isaaclab.managers import ObservationTermCfg, SceneEntityCfg


# ==============================================================================
# AMP observations
# ==============================================================================


def _body_pose_relative_to_anchor(
    env: ManagerBasedEnv, anchor_cfg: SceneEntityCfg, body_cfg: SceneEntityCfg
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the selected body poses in the anchor frame."""
    data = env.scene[body_cfg.name].data
    positions = data.body_link_pos_w.torch
    rotations = data.body_link_quat_w.torch
    body_pos = positions[:, body_cfg.body_ids]
    body_quat = rotations[:, body_cfg.body_ids]
    return subtract_frame_transforms(
        positions[:, anchor_cfg.body_ids].expand_as(body_pos),
        rotations[:, anchor_cfg.body_ids].expand_as(body_quat),
        body_pos,
        body_quat,
    )


def robot_body_pos_b(env: ManagerBasedEnv, anchor_cfg: SceneEntityCfg, body_cfg: SceneEntityCfg) -> torch.Tensor:
    """Return AMP body positions relative to the anchor frame."""
    relative_pos, _ = _body_pose_relative_to_anchor(env, anchor_cfg, body_cfg)
    return relative_pos.flatten(1)


def robot_body_ori_b(env: ManagerBasedEnv, anchor_cfg: SceneEntityCfg, body_cfg: SceneEntityCfg) -> torch.Tensor:
    """Return the first two rotation-matrix columns of AMP body orientations."""
    _, relative_quat = _body_pose_relative_to_anchor(env, anchor_cfg, body_cfg)
    return matrix_from_quat(relative_quat)[..., :2].flatten(1)


def robot_body_lin_vel_b(env: ManagerBasedEnv, anchor_cfg: SceneEntityCfg, body_cfg: SceneEntityCfg) -> torch.Tensor:
    """Return each selected body's linear velocity in its local frame."""
    del anchor_cfg
    data = env.scene[body_cfg.name].data
    velocity = data.body_link_lin_vel_w.torch[:, body_cfg.body_ids]
    rotation = data.body_link_quat_w.torch[:, body_cfg.body_ids]
    return quat_apply_inverse(rotation, velocity).flatten(1)


def robot_body_ang_vel_b(env: ManagerBasedEnv, anchor_cfg: SceneEntityCfg, body_cfg: SceneEntityCfg) -> torch.Tensor:
    """Return each selected body's angular velocity in its local frame."""
    del anchor_cfg
    data = env.scene[body_cfg.name].data
    velocity = data.body_link_ang_vel_w.torch[:, body_cfg.body_ids]
    rotation = data.body_link_quat_w.torch[:, body_cfg.body_ids]
    return quat_apply_inverse(rotation, velocity).flatten(1)


# ==============================================================================
# Visual observations
# ==============================================================================


class DepthImage(ManagerTermBase):
    """单目深度观测，按相机帧缓存处理后的图像。"""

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


class NysDepthImage(DepthImage):
    """《Now You See That》单目增强观测。每个环境独立采样并保留传感器噪声系数。"""

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)
        self.gaussian_coeffs = torch.empty(env.num_envs, 3, device=env.device).uniform_(-1, 1)
        self.perlin_coeffs = torch.empty_like(self.gaussian_coeffs).uniform_(-1, 1)

    def __call__(
        self,
        env: ManagerBasedEnv,
        sensor_cfg: SceneEntityCfg,
        crop: tuple[int, int, int, int],
        depth_range: tuple[float, float],
        convolution_magnitude: float,
        gaussian_coeff_limit: float,
        perlin_coeff_limit: float,
        perlin_octaves: int,
        perlin_persistence: float,
        scale_range: tuple[float, float],
        p_zero: float,
        p_max: float,
    ) -> torch.Tensor:
        """只在相机产生新帧时施加增强，并缓存处理后的深度图。"""
        camera_frame, env_ids = self._new_camera_frame_ids(env, sensor_cfg)
        if env_ids.numel() == 0:
            return self._cached_depth.clone()
        depth = self._camera_depth(env, sensor_cfg)[env_ids]
        depth = aug.random_depth_convolution(depth, convolution_magnitude)
        depth = aug.gaussian_depth_noise(depth, self.gaussian_coeffs[env_ids] * gaussian_coeff_limit)
        depth = aug.perlin_depth_noise(
            depth,
            self.perlin_coeffs[env_ids] * perlin_coeff_limit,
            perlin_octaves,
            perlin_persistence,
        )
        depth = aug.random_depth_scale(depth, *scale_range)
        depth = aug.depth_pixel_failures(depth, depth_range[1], p_zero, p_max)
        depth = aug.normalize_depth(self._crop_depth(depth, crop), *depth_range)
        self._store_camera_frames(camera_frame, env_ids, depth)
        return self._cached_depth.clone()


class HiwDepthImage(DepthImage):
    """《Hiking in the Wild》仿真深度观测，按相机帧维护历史。"""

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
    ) -> torch.Tensor:
        """Return augmented camera frames as CNN channels, newest first."""
        if frames < 1 or stride < 1:
            raise ValueError("Depth history frames and stride must be positive.")
        capacity = 1 + (frames - 1) * stride
        camera = env.scene.sensors[sensor_cfg.name]
        camera_frame = camera.frame.to(device=env.device, dtype=torch.long)
        history = self._history
        initialize = self._has_reset | (self._last_camera_frame < 0)
        new_frame = camera_frame > self._last_camera_frame
        if history is None:
            depth = self._crop_depth(self._camera_depth(env, sensor_cfg), crop)
            depth = aug.range_gaussian_noise(depth, *depth_range, std=noise_std)
            depth = aug.disparity_artifacts(depth, patch_hw, patch_probability, white_depth=depth_range[1])
            depth = aug.gaussian_depth_blur(depth, kernel_size=blur_kernel_size, sigma=blur_sigma)
            depth = aug.normalize_depth(depth, *depth_range)
            depth = aug.depth_frame_dropout(depth, dropout_probability, mean=dropout_mean, std=dropout_std).clamp(0, 1)
            history = depth.new_empty((env.num_envs, capacity, *depth.shape[-2:]))
            self._history = history
            initialize = torch.ones_like(initialize)
            new_frame = torch.zeros_like(new_frame)
        elif initialize.any() or new_frame.any():
            depth = self._crop_depth(self._camera_depth(env, sensor_cfg), crop)
            depth = aug.range_gaussian_noise(depth, *depth_range, std=noise_std)
            depth = aug.disparity_artifacts(depth, patch_hw, patch_probability, white_depth=depth_range[1])
            depth = aug.gaussian_depth_blur(depth, kernel_size=blur_kernel_size, sigma=blur_sigma)
            depth = aug.normalize_depth(depth, *depth_range)
            depth = aug.depth_frame_dropout(depth, dropout_probability, mean=dropout_mean, std=dropout_std).clamp(0, 1)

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
        self._last_camera_frame.copy_(torch.where(initialize | new_frame, camera_frame, self._last_camera_frame))

        frame_ids = self._last_camera_frame[:, None] - stride * torch.arange(frames, device=env.device)
        frame_ids = torch.maximum(frame_ids, self._first_camera_frame[:, None])
        slots = frame_ids.remainder(capacity)
        env_ids = torch.arange(env.num_envs, device=env.device)[:, None]
        return history[env_ids, slots]


# ==============================================================================
# Regularization and privileged observations
# ==============================================================================


def terrain_height_grid(
    env: ManagerBasedEnv,
    asset_cfg: SceneEntityCfg,
    grid_size: tuple[int, int],
    grid_spacing: float,
    nominal_height: float,
) -> torch.Tensor:
    """Return root-to-terrain heights on a yaw-aligned grid, with X varying fastest."""
    data = env.scene[asset_cfg.name].data
    root_pos = data.root_link_pos_w.torch
    nx, ny = grid_size
    x = (torch.arange(nx, device=root_pos.device, dtype=root_pos.dtype) - (nx - 1) / 2) * grid_spacing
    y = (torch.arange(ny, device=root_pos.device, dtype=root_pos.dtype) - (ny - 1) / 2) * grid_spacing
    grid_y, grid_x = torch.meshgrid(y, x, indexing="ij")
    offsets = torch.stack((grid_x, grid_y, torch.zeros_like(grid_x)), dim=-1).reshape(-1, 3)
    points_w = root_pos[:, None, :] + quat_apply_yaw(data.root_link_quat_w.torch[:, None, :], offsets)

    heights, valid = env.scene.terrain.get_height_map().query(points_w[..., :2])
    clearance = root_pos[:, 2:3] - heights - nominal_height
    return clearance.clamp(-1.0, 1.0).masked_fill(~valid, 1.0)


def biased_joint_pos_rel(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """返回按编码器偏移修正后的相对默认关节位置。"""
    from isaaclab.envs.mdp import joint_pos_rel

    positions = joint_pos_rel(env, asset_cfg)
    bias = getattr(env, "encoder_bias", None)
    return positions if bias is None else positions + bias[:, asset_cfg.joint_ids]

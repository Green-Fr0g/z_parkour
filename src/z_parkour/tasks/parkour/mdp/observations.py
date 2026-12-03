"""Depth and world-model state observations for velocity-conditioned locomotion."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase

from z_parkour.tasks.parkour.utils import depth_augmentation as aug

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv, ManagerBasedRLEnv
    from isaaclab.managers import ObservationTermCfg, SceneEntityCfg


def timed_goal(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Body-relative goal XY and remaining seconds."""
    return env.command_manager.get_term(command_name).goal_observation()


def parkour_waypoint(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Return environment-local target x/y (m) and limits on forward speed (m/s) and yaw rate (rad/s)."""
    command = env.command_manager.get_term(command_name)
    target_xy = command.goal_w[:, :2] - env.scene.env_origins[:, :2]
    return torch.cat((target_xy, command.speed_limits), dim=-1)


def gencoord_state(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Return the root link pose, joint positions, world-frame root twist, and joint velocities."""
    data = env.scene[asset_cfg.name].data
    joint_ids = asset_cfg.joint_ids
    return torch.cat(
        (
            data.root_link_pos_w.torch - env.scene.env_origins,
            data.root_link_quat_w.torch,
            data.joint_pos.torch[:, joint_ids],
            data.root_link_lin_vel_w.torch,
            data.root_link_ang_vel_w.torch,
            data.joint_vel.torch[:, joint_ids],
        ),
        dim=-1,
    )


def maxcoord_state(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Return blocks of link positions, quaternions, and world-frame twists in configured body order."""
    data = env.scene[asset_cfg.name].data
    body_ids = asset_cfg.body_ids
    positions = data.body_link_pos_w.torch[:, body_ids] - env.scene.env_origins[:, None]
    orientations = data.body_link_quat_w.torch[:, body_ids]
    linear_velocities = data.body_link_lin_vel_w.torch[:, body_ids]
    angular_velocities = data.body_link_ang_vel_w.torch[:, body_ids]
    return torch.cat(
        (positions.flatten(1), orientations.flatten(1), linear_velocities.flatten(1), angular_velocities.flatten(1)),
        dim=-1,
    )


def biased_joint_pos_rel(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """返回按编码器偏移修正后的相对默认关节位置。"""
    from isaaclab.envs.mdp import joint_pos_rel

    positions = joint_pos_rel(env, asset_cfg)
    bias = getattr(env, "encoder_bias", None)
    return positions if bias is None else positions + bias[:, asset_cfg.joint_ids]


class DepthImage(ManagerTermBase):
    """单目深度观测，负责读取、裁剪和归一化相机图像。"""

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
        """返回裁剪、归一化后的干净单帧深度图。"""
        depth = self._crop_depth(self._camera_depth(env, sensor_cfg), crop)
        return aug.normalize_depth(depth, *depth_range)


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
        """在原始米制深度上施加光学扰动、噪声和坏点，再裁剪归一化。"""
        depth = aug.random_depth_convolution(self._camera_depth(env, sensor_cfg), convolution_magnitude)
        depth = aug.gaussian_depth_noise(depth, self.gaussian_coeffs * gaussian_coeff_limit)
        depth = aug.perlin_depth_noise(
            depth, self.perlin_coeffs * perlin_coeff_limit, perlin_octaves, perlin_persistence
        )
        depth = aug.random_depth_scale(depth, *scale_range)
        depth = aug.depth_pixel_failures(depth, depth_range[1], p_zero, p_max)
        return aug.normalize_depth(self._crop_depth(depth, crop), *depth_range)


class HiwDepthImage(DepthImage):
    """《Hiking in the Wild》仿真深度观测。"""

    def __call__(
        self,
        env: ManagerBasedEnv,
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
    ) -> torch.Tensor:
        """《Hiking in the Wild》仿真单帧观测。裁剪后加量程噪声、白块和模糊，再模拟整帧失效。"""
        depth = self._crop_depth(self._camera_depth(env, sensor_cfg), crop)
        depth = aug.range_gaussian_noise(depth, *depth_range, std=noise_std)
        depth = aug.disparity_artifacts(depth, patch_hw, patch_probability, white_depth=depth_range[1])
        depth = aug.gaussian_depth_blur(depth, kernel_size=blur_kernel_size, sigma=blur_sigma)
        depth = aug.normalize_depth(depth, *depth_range)
        return aug.depth_frame_dropout(depth, dropout_probability, mean=dropout_mean, std=dropout_std).clamp(0, 1)

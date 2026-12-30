
from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.envs.mdp import height_scan as _ray_caster_height_scan
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import matrix_from_quat, quat_apply, quat_apply_inverse, subtract_frame_transforms

from .commands import MotionCommand

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv, ManagerBasedRLEnv


def height_scan(env: ManagerBasedEnv, sensor_cfg: SceneEntityCfg, offset: float = 0.5) -> torch.Tensor:
    """Return relative terrain heights, treating missed rays as out of range."""
    heights = _ray_caster_height_scan(env, sensor_cfg, offset=offset)
    max_distance = env.scene.sensors[sensor_cfg.name].cfg.max_distance
    return torch.where(torch.isfinite(heights), heights, max_distance)


def robot_body_pos_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)

    num_bodies = len(command.cfg.body_names)
    pos_b, _ = subtract_frame_transforms(
        command.robot_anchor_pos_w[:, None, :].repeat(1, num_bodies, 1),
        command.robot_anchor_quat_w[:, None, :].repeat(1, num_bodies, 1),
        command.robot_body_pos_w,
        command.robot_body_quat_w,
    )

    return pos_b.view(env.num_envs, -1)


def robot_body_ori_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)

    num_bodies = len(command.cfg.body_names)
    _, ori_b = subtract_frame_transforms(
        command.robot_anchor_pos_w[:, None, :].repeat(1, num_bodies, 1),
        command.robot_anchor_quat_w[:, None, :].repeat(1, num_bodies, 1),
        command.robot_body_pos_w,
        command.robot_body_quat_w,
    )
    mat = matrix_from_quat(ori_b)
    return mat[..., :2].reshape(mat.shape[0], -1)


def motion_anchor_pos_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)

    pos, _ = subtract_frame_transforms(
        command.robot_anchor_pos_w,
        command.robot_anchor_quat_w,
        command.anchor_pos_w,
        command.anchor_quat_w,
    )

    return pos.view(env.num_envs, -1)


def motion_anchor_ori_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)

    _, ori = subtract_frame_transforms(
        command.robot_anchor_pos_w,
        command.robot_anchor_quat_w,
        command.anchor_pos_w,
        command.anchor_quat_w,
    )
    mat = matrix_from_quat(ori)
    return mat[..., :2].reshape(mat.shape[0], -1)


def motion_goal_joint_window(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    """未来目标窗口内的参考关节位置与速度。"""
    command: MotionCommand = env.command_manager.get_term(command_name)
    return command.motion_goal_joint_window


def motion_goal_anchor_pos_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    """未来目标窗口内的 anchor 位置，相对机器人 anchor 表达。"""
    command: MotionCommand = env.command_manager.get_term(command_name)
    return command.motion_goal_anchor_pos_b


def motion_goal_anchor_ori_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    """未来目标窗口内的 anchor 朝向（6D），相对机器人 anchor 表达。"""
    command: MotionCommand = env.command_manager.get_term(command_name)
    return command.motion_goal_anchor_ori_b


def imu_lin_vel_b(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> torch.Tensor:
    """Root-link linear velocity at an IMU site offset, expressed in the root-link frame.

    Mirrors a MuJoCo velocimeter mounted at a fixed site (e.g. ``imu_in_pelvis``):
    ``v_site = v_link + omega x (R_link @ offset)``.
    """
    asset = env.scene[asset_cfg.name]
    data = asset.data
    quat_w = data.root_link_quat_w.torch
    lin_vel_w = data.root_link_lin_vel_w.torch
    ang_vel_w = data.root_link_ang_vel_w.torch
    offset_b = torch.tensor(offset, dtype=lin_vel_w.dtype, device=lin_vel_w.device)
    offset_w = quat_apply(quat_w, offset_b.expand_as(lin_vel_w))
    site_lin_vel_w = lin_vel_w + torch.cross(ang_vel_w, offset_w, dim=-1)
    return quat_apply_inverse(quat_w, site_lin_vel_w)


def imu_ang_vel_b(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Root-link angular velocity in the root-link frame, matching an IMU gyroscope."""
    return env.scene[asset_cfg.name].data.root_link_ang_vel_b.torch

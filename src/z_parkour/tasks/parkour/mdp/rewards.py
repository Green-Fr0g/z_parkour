from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import warp as wp

from isaaclab.utils.math import quat_apply, quat_apply_inverse, yaw_quat

from ..utils.foot_support import _sole_support

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import SceneEntityCfg


def foothold(
    env: ManagerBasedRLEnv,
    foot_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg,
    sole_local_x_start: float,
    sole_local_x_spacing: float,
    sole_local_y_start: float,
    sole_local_y_spacing: float,
    sole_local_z: float,
) -> torch.Tensor:
    """Sum the unsupported share of each contacting sole. Sample coordinates are in foot-link meters."""
    data = env.scene[foot_cfg.name].data
    pos = data.body_link_pos_w.torch[:, foot_cfg.body_ids].contiguous()
    rot = data.body_link_quat_w.torch[:, foot_cfg.body_ids].contiguous()
    forces = env.scene.sensors[sensor_cfg.name].data.net_forces_w.torch[:, sensor_cfg.body_ids]
    in_contact = forces.norm(dim=-1) > 1.0
    support = pos.new_empty((*pos.shape[:2], 15))
    wp.launch(
        _sole_support,
        dim=support.shape,
        inputs=[
            env.scene.terrain.support_mesh.id,
            wp.from_torch(pos, wp.vec3),
            wp.from_torch(rot, wp.quat),
            sole_local_x_start,
            sole_local_x_spacing,
            sole_local_y_start,
            sole_local_y_spacing,
            sole_local_z,
        ],
        outputs=[wp.from_torch(support)],
        device=env.device,
        stream=wp.stream_from_torch(pos.device) if pos.is_cuda else None,
    )
    return ((1.0 - support.mean(dim=-1)) * in_contact).sum(dim=-1)


def foot_slip(
    env: ManagerBasedRLEnv,
    command_name: str,
    foot_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg,
    sole_center_local: tuple[float, float, float],
) -> torch.Tensor:
    """Sum squared horizontal sole-center speeds for contacting feet during goal travel."""
    data = env.scene[foot_cfg.name].data
    foot_velocity = data.body_link_lin_vel_w.torch[:, foot_cfg.body_ids]
    foot_angular_velocity = data.body_link_ang_vel_w.torch[:, foot_cfg.body_ids]
    foot_rotation = data.body_link_quat_w.torch[:, foot_cfg.body_ids]
    sole_offset_w = quat_apply(foot_rotation, foot_velocity.new_tensor(sole_center_local))
    sole_velocity = foot_velocity + foot_angular_velocity.cross(sole_offset_w, dim=-1)
    speed_squared = sole_velocity[..., :2].square().sum(dim=-1)
    forces = env.scene.sensors[sensor_cfg.name].data.net_forces_w.torch[:, sensor_cfg.body_ids]
    in_contact = forces.norm(dim=-1) > 1.0
    walking = ~env.command_manager.get_term(command_name).standing_requested
    return (speed_squared * in_contact).sum(dim=-1) * walking


def standing_foot_contact(env: ManagerBasedRLEnv, command_name: str, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Count lifted feet while at the goal or under an explicit standing command."""
    stand = env.command_manager.get_term(command_name).standing_requested
    forces = env.scene.sensors[sensor_cfg.name].data.net_forces_w.torch[:, sensor_cfg.body_ids]
    in_contact = forces.norm(dim=-1) > 1.0
    return stand * (~in_contact).sum(dim=-1)


def track_anchor_lin_vel_xy(
    env: ManagerBasedRLEnv, command_name: str, anchor_cfg: SceneEntityCfg, std: float
) -> torch.Tensor:
    """Reward planar torso velocity tracking in the root link's yaw frame."""
    data = env.scene[anchor_cfg.name].data
    velocity = data.body_link_lin_vel_w.torch[:, anchor_cfg.body_ids[0]]
    velocity_b = quat_apply_inverse(yaw_quat(data.root_link_quat_w.torch), velocity)
    target = env.command_manager.get_command(command_name)[:, :2]
    return torch.exp(-(velocity_b[:, :2] - target).square().sum(dim=-1) / std**2)


def track_anchor_angular_velocity(
    env: ManagerBasedRLEnv, command_name: str, anchor_cfg: SceneEntityCfg, std: float
) -> torch.Tensor:
    """Reward yaw-rate tracking and suppress anchor roll/pitch angular velocity."""
    data = env.scene[anchor_cfg.name].data
    command = env.command_manager.get_command(command_name)
    quat = data.body_link_quat_w.torch[:, anchor_cfg.body_ids[0]]
    vel_w = data.body_link_ang_vel_w.torch[:, anchor_cfg.body_ids[0]]
    yaw_error = torch.square(command[:, 2] - vel_w[:, 2])
    vel_b = quat_apply_inverse(quat, vel_w)
    return torch.exp(-(yaw_error + vel_b[:, :2].square().sum(dim=-1)) / std**2)


def body_ang_vel_xy_l2(env: ManagerBasedRLEnv, std: float, body_cfg: SceneEntityCfg) -> torch.Tensor:
    """Reward low body roll/pitch angular velocity."""
    data = env.scene[body_cfg.name].data
    quat = data.body_link_quat_w.torch[:, body_cfg.body_ids[0]]
    vel_b = quat_apply_inverse(quat, data.body_link_ang_vel_w.torch[:, body_cfg.body_ids[0]])
    return torch.exp(-vel_b[:, :2].square().sum(dim=-1) / std**2)

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase
from isaaclab.utils.math import quat_apply, quat_apply_inverse, yaw_quat

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import SceneEntityCfg

    from ..terrains.heightmap import TerrainHeightMap


def goal_progress(
    env: ManagerBasedRLEnv, command_name: str, anchor_cfg: SceneEntityCfg, min_normalization_speed: float
) -> torch.Tensor:
    """Reward anchor velocity toward the active goal up to the commanded forward speed."""
    command = env.command_manager.get_term(command_name)
    robot_data = env.scene[command.cfg.asset_name].data
    root_pos = robot_data.root_link_pos_w.torch
    goal_delta = command.goal_w[:, :2] - root_pos[:, :2]
    goal_distance = goal_delta.norm(dim=-1)
    goal_direction = goal_delta / goal_distance.unsqueeze(-1).clamp_min(1.0e-6)
    anchor_data = env.scene[anchor_cfg.name].data
    velocity = anchor_data.body_link_lin_vel_w.torch[:, anchor_cfg.body_ids[0], :2]
    speed_toward_goal = (velocity * goal_direction).sum(dim=-1)
    forward_command = command.command[:, 0]
    normalization_speed = forward_command.clamp_min(min_normalization_speed)
    progress = torch.minimum(speed_toward_goal, forward_command) / normalization_speed
    moving_toward_goal_requested = (forward_command > 0.0) & ~command.standing_requested
    return progress.clamp_min(-1.0).masked_fill(~moving_toward_goal_requested, 0.0)


def foot_impact(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, threshold: float) -> torch.Tensor:
    """Penalize peak foot contact force above the threshold within one control step."""
    force_history = env.scene.sensors[sensor_cfg.name].data.net_forces_w_history.torch
    force_magnitudes = force_history[:, :, sensor_cfg.body_ids].norm(dim=-1)
    peak_force = force_magnitudes.amax(dim=1)
    return (peak_force - threshold).clamp_min(0.0).sum(dim=-1) / 100.0


def foot_stumble(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, horizontal_to_vertical_ratio: float
) -> torch.Tensor:
    """Penalize foot contacts dominated by horizontal force, as when striking a vertical obstacle."""
    force_history = env.scene.sensors[sensor_cfg.name].data.net_forces_w_history.torch[:, :, sensor_cfg.body_ids]
    horizontal_force = torch.linalg.vector_norm(force_history[..., :2], dim=-1)
    vertical_force = force_history[..., 2].abs()
    stumble = horizontal_force > horizontal_to_vertical_ratio * vertical_force
    return stumble.any(dim=(1, 2)).float()


def foot_flat_ori(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg,
    threshold: float,
) -> torch.Tensor:
    """Penalize roll and pitch of feet while their contact forces exceed the threshold."""
    data = env.scene[asset_cfg.name].data
    foot_quat_w = data.body_link_quat_w.torch[:, asset_cfg.body_ids]
    gravity_w = torch.zeros_like(foot_quat_w[..., :3])
    gravity_w[..., 2] = -1.0
    projected_gravity = quat_apply_inverse(foot_quat_w, gravity_w)
    tilt = projected_gravity[..., :2].square().sum(dim=-1).sqrt()

    force_history = env.scene.sensors[sensor_cfg.name].data.net_forces_w_history.torch
    peak_force = force_history[:, :, sensor_cfg.body_ids].norm(dim=-1).amax(dim=1)
    in_contact = peak_force > threshold
    return (tilt * in_contact).sum(dim=-1)


def undesired_contacts(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, threshold: float) -> torch.Tensor:
    """Count selected non-foot links whose contact force exceeds the threshold."""
    force_history = env.scene.sensors[sensor_cfg.name].data.net_forces_w_history.torch
    peak_force = force_history[:, :, sensor_cfg.body_ids].norm(dim=-1).amax(dim=1)
    return (peak_force > threshold).sum(dim=-1)


def _sole_samples(
    env: ManagerBasedRLEnv,
    foot_cfg: SceneEntityCfg,
    sole_local_x_start: float,
    sole_local_x_spacing: float,
    sole_local_y_start: float,
    sole_local_y_spacing: float,
    sole_local_z: float,
    *,
    include_height: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return terrain query points, world sole centers, and the local sole center."""
    data = env.scene[foot_cfg.name].data
    foot_pos_w = data.body_link_pos_w.torch[:, foot_cfg.body_ids]
    foot_quat_w = data.body_link_quat_w.torch[:, foot_cfg.body_ids]

    return _sole_samples_at_pose(
        foot_pos_w,
        foot_quat_w,
        sole_local_x_start,
        sole_local_x_spacing,
        sole_local_y_start,
        sole_local_y_spacing,
        sole_local_z,
        include_height=include_height,
    )


def _sole_samples_at_pose(
    foot_pos_w: torch.Tensor,
    foot_quat_w: torch.Tensor,
    sole_local_x_start: float,
    sole_local_x_spacing: float,
    sole_local_y_start: float,
    sole_local_y_spacing: float,
    sole_local_z: float,
    *,
    include_height: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # Build the 5 × 3 sole grid and rotate it in yaw around the world-space sole center.
    indices = torch.arange(5, device=foot_pos_w.device, dtype=foot_pos_w.dtype)
    x = sole_local_x_start + sole_local_x_spacing * indices
    y = sole_local_y_start + sole_local_y_spacing * indices[:3]
    grid_x, grid_y = torch.meshgrid(x, y, indexing="ij")
    sole_points = torch.stack((grid_x, grid_y, torch.full_like(grid_x, sole_local_z)), dim=-1).reshape(-1, 3)
    center = (sole_points.amin(dim=0) + sole_points.amax(dim=0)) / 2
    offsets = sole_points - center
    center_w = foot_pos_w + quat_apply(foot_quat_w, center)
    samples_xy = (center_w.unsqueeze(-2) + quat_apply(yaw_quat(foot_quat_w).unsqueeze(-2), offsets))[..., :2]
    if include_height:
        # Match TGI: use yaw for terrain lookup, and the full foot rotation for each point's Z.
        samples_z = center_w[..., None, 2:3] + quat_apply(foot_quat_w.unsqueeze(-2), offsets)[..., 2:3]
        return torch.cat((samples_xy, samples_z), dim=-1), center_w, center
    return samples_xy, center_w, center


def _sole_gaps(
    env: ManagerBasedRLEnv,
    foot_cfg: SceneEntityCfg,
    sole_local_x_start: float,
    sole_local_x_spacing: float,
    sole_local_y_start: float,
    sole_local_y_spacing: float,
    sole_local_z: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return vertical sole-to-terrain gaps, the height validity mask, and the local sole center."""
    samples, _, center = _sole_samples(
        env,
        foot_cfg,
        sole_local_x_start,
        sole_local_x_spacing,
        sole_local_y_start,
        sole_local_y_spacing,
        sole_local_z,
        include_height=True,
    )
    heights, valid = env.scene.terrain.get_height_map().query(samples[..., :2])
    return samples[..., 2] - heights, valid, center


def foot_hold(
    env: ManagerBasedRLEnv,
    foot_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg,
    sole_local_x_start: float,
    sole_local_x_spacing: float,
    sole_local_y_start: float,
    sole_local_y_spacing: float,
    sole_local_z: float,
) -> torch.Tensor:
    """Sum geometric and smooth support penalties for contacting feet."""
    contact_forces = env.scene.sensors[sensor_cfg.name].data.net_forces_w.torch[:, sensor_cfg.body_ids]
    contact = contact_forces.norm(dim=-1) > 1.0
    height_map = env.scene.terrain.get_height_map()
    samples_xy, center_w, _ = _sole_samples(
        env, foot_cfg, sole_local_x_start, sole_local_x_spacing, sole_local_y_start, sole_local_y_spacing, sole_local_z
    )

    return (contact * _sole_hold_cost(height_map, samples_xy, center_w[..., :2])).sum(dim=-1)


def _sole_hold_cost(height_map: TerrainHeightMap, samples_xy: torch.Tensor, center_xy: torch.Tensor) -> torch.Tensor:
    # Use nearest heights for the forward pass and bilinear heights for gradients.
    query_xy = torch.cat((samples_xy, center_xy.unsqueeze(-2)), dim=-2)
    heights, valid = height_map.query(query_xy)
    nearest_heights, nearest_valid = height_map.query_nearest(query_xy)
    relative_heights = (heights[..., :-1] - heights[..., -1:]).clamp(-1.0, 1.0)
    relative_heights = torch.where(valid[..., :-1] & valid[..., -1:], relative_heights, 0.0)
    nearest_relative_heights = (nearest_heights[..., :-1] - nearest_heights[..., -1:]).clamp(-1.0, 1.0)
    relative_heights += (nearest_relative_heights - relative_heights).detach()
    unsupported = torch.sigmoid((relative_heights.abs() - 0.03) / 0.01)
    unsupported = torch.where(nearest_valid[..., :-1] & nearest_valid[..., -1:], unsupported, 1.0).mean(dim=-1)
    unsupported_field = 1.0 - height_map.query_support(samples_xy).mean(dim=-1)
    return unsupported + unsupported_field


def foot_edge(
    env: ManagerBasedRLEnv,
    foot_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg,
    sole_local_x_start: float,
    sole_local_x_spacing: float,
    sole_local_y_start: float,
    sole_local_y_spacing: float,
    sole_local_z: float,
) -> torch.Tensor:
    """Sum the mean terrain edge score under each contacting sole."""
    contact_forces = env.scene.sensors[sensor_cfg.name].data.net_forces_w.torch[:, sensor_cfg.body_ids]
    contact = contact_forces.norm(dim=-1) > 1.0
    samples_xy, _, _ = _sole_samples(
        env, foot_cfg, sole_local_x_start, sole_local_x_spacing, sole_local_y_start, sole_local_y_spacing, sole_local_z
    )
    return (contact * _sole_edge_cost(env.scene.terrain.get_height_map(), samples_xy)).sum(dim=-1)


def _sole_edge_cost(height_map: TerrainHeightMap, samples_xy: torch.Tensor) -> torch.Tensor:
    return height_map.query_edge(samples_xy).mean(dim=-1)


def foot_clearance(
    env: ManagerBasedRLEnv,
    command_name: str,
    foot_cfg: SceneEntityCfg,
    sole_local_x_start: float,
    sole_local_x_spacing: float,
    sole_local_y_start: float,
    sole_local_y_spacing: float,
    sole_local_z: float,
    clearance_target: float,
    command_threshold: float,
) -> torch.Tensor:
    """Penalize low sole-to-terrain clearance in proportion to horizontal sole speed."""
    gaps, valid, center = _sole_gaps(
        env, foot_cfg, sole_local_x_start, sole_local_x_spacing, sole_local_y_start, sole_local_y_spacing, sole_local_z
    )
    min_gap = gaps.masked_fill(~valid, torch.inf).amin(dim=-1)
    deficit = (clearance_target - min_gap).clamp_min(0.0)
    sole_speed = _sole_center_velocity(env, foot_cfg, center)[..., :2].norm(dim=-1)
    command = env.command_manager.get_command(command_name)
    command_speed = command[..., :2].norm(dim=-1) + command[..., 2].abs()
    return (deficit * sole_speed).sum(dim=-1) * (command_speed > command_threshold)


def foot_flat(
    env: ManagerBasedRLEnv,
    foot_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg,
    sole_local_x_start: float,
    sole_local_x_spacing: float,
    sole_local_y_start: float,
    sole_local_y_spacing: float,
    sole_local_z: float,
) -> torch.Tensor:
    """Penalize variation in valid sole-to-terrain gaps under contacting feet."""
    gaps, valid, _ = _sole_gaps(
        env, foot_cfg, sole_local_x_start, sole_local_x_spacing, sole_local_y_start, sole_local_y_spacing, sole_local_z
    )
    contact_forces = env.scene.sensors[sensor_cfg.name].data.net_forces_w.torch[:, sensor_cfg.body_ids]
    in_contact = contact_forces.norm(dim=-1) > 1.0
    return (_sole_flat_cost(gaps, valid) * in_contact).sum(dim=-1)


def _sole_flat_cost(gaps: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    count = valid.sum(dim=-1, keepdim=True).clamp_min(1)
    mean_gap = gaps.masked_fill(~valid, 0.0).sum(dim=-1, keepdim=True) / count
    deviation = (gaps - mean_gap).masked_fill(~valid, 0.0).clamp(-0.05, 0.05)
    return deviation.square().sum(dim=-1) / count.squeeze(-1)


def _sole_center_velocity(
    env: ManagerBasedRLEnv, foot_cfg: SceneEntityCfg, center_local: tuple[float, float, float] | torch.Tensor
) -> torch.Tensor:
    data = env.scene[foot_cfg.name].data
    foot_velocity = data.body_link_lin_vel_w.torch[:, foot_cfg.body_ids]
    foot_angular_velocity = data.body_link_ang_vel_w.torch[:, foot_cfg.body_ids]
    foot_rotation = data.body_link_quat_w.torch[:, foot_cfg.body_ids]
    center = torch.as_tensor(center_local, dtype=foot_velocity.dtype, device=foot_velocity.device)
    sole_offset_w = quat_apply(foot_rotation, center)
    return foot_velocity + foot_angular_velocity.cross(sole_offset_w, dim=-1)


class FootSwingHeight(ManagerTermBase):
    """Penalize deviation from target terrain-relative swing height at landing."""

    def __init__(self, cfg, env: ManagerBasedRLEnv) -> None:
        super().__init__(cfg, env)
        self.peak_height = torch.zeros((env.num_envs, 2), device=env.device)
        self.previous_contact = torch.zeros((env.num_envs, 2), dtype=torch.bool, device=env.device)
        self.has_been_air = torch.zeros((env.num_envs, 2), dtype=torch.bool, device=env.device)

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        env_ids = slice(None) if env_ids is None else env_ids
        self.peak_height[env_ids] = 0.0
        self.previous_contact[env_ids] = False
        self.has_been_air[env_ids] = False

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        command_name: str,
        foot_cfg: SceneEntityCfg,
        sensor_cfg: SceneEntityCfg,
        target_height: float,
        command_threshold: float,
    ) -> torch.Tensor:
        foot_data = env.scene[foot_cfg.name].data
        foot_pos = foot_data.body_link_pos_w.torch[:, foot_cfg.body_ids]
        ground_height, valid = env.scene.terrain.get_height_map().query(foot_pos[..., :2])
        height = (foot_pos[..., 2] - ground_height).clamp_min(0.0)
        height = torch.where(valid, height, torch.zeros_like(height))

        contact_force = env.scene.sensors[sensor_cfg.name].data.net_forces_w.torch[:, sensor_cfg.body_ids]
        in_contact = contact_force.norm(dim=-1) > 1.0
        first_contact = in_contact & ~self.previous_contact & self.has_been_air
        in_air = ~in_contact
        self.peak_height = torch.where(in_air, torch.maximum(self.peak_height, height), self.peak_height)
        self.has_been_air |= in_air

        height_error = (self.peak_height / max(target_height, 1.0e-6) - 1.0).square()
        landing_cost = (height_error * first_contact).sum(dim=-1)
        command = env.command_manager.get_command(command_name)
        command_speed = command[..., :2].norm(dim=-1) + command[..., 2].abs()
        active = command_speed > command_threshold
        self.peak_height = torch.where(first_contact, torch.zeros_like(self.peak_height), self.peak_height)
        self.has_been_air = torch.where(first_contact, torch.zeros_like(self.has_been_air), self.has_been_air)
        self.has_been_air = torch.where(active.unsqueeze(-1), self.has_been_air, torch.zeros_like(self.has_been_air))
        self.peak_height = torch.where(active.unsqueeze(-1), self.peak_height, torch.zeros_like(self.peak_height))
        self.previous_contact = in_contact
        return landing_cost * active


def foot_slip(
    env: ManagerBasedRLEnv,
    command_name: str,
    foot_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg,
    sole_center_local: tuple[float, float, float],
) -> torch.Tensor:
    """Sum squared horizontal sole-center speeds for contacting feet during goal travel."""
    sole_velocity = _sole_center_velocity(env, foot_cfg, sole_center_local)
    speed_squared = sole_velocity[..., :2].square().sum(dim=-1)
    contact_forces = env.scene.sensors[sensor_cfg.name].data.net_forces_w.torch[:, sensor_cfg.body_ids]
    in_contact = (contact_forces.norm(dim=-1) > 1.0).bool()
    walking = ~env.command_manager.get_term(command_name).standing_requested
    return (speed_squared * in_contact).sum(dim=-1) * walking


def standing_foot_contact(env: ManagerBasedRLEnv, command_name: str, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Count lifted feet while at the goal or under an explicit standing command."""
    stand = env.command_manager.get_term(command_name).standing_requested
    contact_forces = env.scene.sensors[sensor_cfg.name].data.net_forces_w.torch[:, sensor_cfg.body_ids]
    in_contact = (contact_forces.norm(dim=-1) > 1.0).bool()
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


def overspeed(
    env: ManagerBasedRLEnv,
    command_name: str,
    anchor_cfg: SceneEntityCfg,
    speed_margin: float,
    saturation_range: float,
) -> torch.Tensor:
    """Penalize planar torso speed above the current command with a capped linear ramp."""
    data = env.scene[anchor_cfg.name].data
    planar_speed = data.body_link_lin_vel_w.torch[:, anchor_cfg.body_ids[0], :2].norm(dim=-1)
    commanded_speed = env.command_manager.get_command(command_name)[:, :2].norm(dim=-1)
    excess_speed = planar_speed - commanded_speed - speed_margin
    return (excess_speed / saturation_range).clamp(0.0, 1.0)


def anchor_lin_vel_z_l2(env: ManagerBasedRLEnv, anchor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Return squared linear speed along the anchor's local Z axis."""
    data = env.scene[anchor_cfg.name].data
    body_id = anchor_cfg.body_ids[0]
    velocity_w = data.body_link_lin_vel_w.torch[:, body_id]
    rotation_w = data.body_link_quat_w.torch[:, body_id]
    velocity_b = quat_apply_inverse(rotation_w, velocity_w)
    return velocity_b[:, 2].square()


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

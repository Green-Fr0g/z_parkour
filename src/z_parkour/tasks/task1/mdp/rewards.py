"""Reward shaping for terrain goal tracking and foot placement."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, cast

import torch

from isaaclab.managers import ManagerTermBase, SceneEntityCfg
from isaaclab.utils import index_fill_
from isaaclab.utils.math import quat_apply, quat_apply_inverse, yaw_quat

from .observations import feet_contact

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import RewardTermCfg

    from .commands import ParkourGoalCommand


def track_linear_velocity(env: ManagerBasedRLEnv, command_name: str, std: float) -> torch.Tensor:
    """Track planar velocity in the yaw frame on level or sloping terrain."""
    command = cast("ParkourGoalCommand", env.command_manager.get_term(command_name))
    data = command.robot.data
    velocity = quat_apply_inverse(yaw_quat(data.root_link_quat_w.torch), data.root_link_lin_vel_w.torch)
    error = (command.command[:, :2] - velocity[:, :2]).square().sum(dim=-1)
    return torch.exp(-error / std**2)


def feet_y_separation(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, min_distance: float) -> torch.Tensor:
    """Return squared shortfall in signed left-to-right foot spacing in the root yaw frame."""
    data = env.scene[asset_cfg.name].data
    foot_pos_w = data.body_link_pos_w.torch[:, asset_cfg.body_ids]
    delta_w = foot_pos_w[:, 0] - foot_pos_w[:, 1]
    separation_y = quat_apply_inverse(yaw_quat(data.root_link_quat_w.torch), delta_w)[:, 1]
    return (min_distance - separation_y).clamp_min(0.0).square()


def feet_slip(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg,
    sole_center_local: tuple[float, float, float],
    contact_threshold: float,
) -> torch.Tensor:
    """Penalize squared horizontal sole-center velocity when a foot contacts terrain."""
    data = env.scene[asset_cfg.name].data
    ids = asset_cfg.body_ids
    velocity = data.body_link_lin_vel_w.torch[:, ids]
    offset_w = quat_apply(data.body_link_quat_w.torch[:, ids], velocity.new_tensor(sole_center_local))
    sole_velocity = velocity + data.body_link_ang_vel_w.torch[:, ids].cross(offset_w, dim=-1)
    contact = feet_contact(env, sensor_cfg, contact_threshold)
    return (sole_velocity[..., :2].square().sum(dim=-1) * contact).sum(dim=-1)


def feet_gait(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    command_name: str,
    period: float,
    offset: tuple[float, float],
    stance_ratio: float,
    contact_threshold: float,
    command_threshold: float,
) -> torch.Tensor:
    """Reward agreement between terrain contact and alternating stance phases."""
    contact = feet_contact(env, sensor_cfg, contact_threshold).bool()
    phase = (env.episode_length_buf * env.step_dt / period).unsqueeze(-1)
    phases = (phase + phase.new_tensor(offset)).remainder(1.0)
    match = ((phases < stance_ratio) == contact).float().mean(dim=-1)
    moving = env.command_manager.get_command(command_name).norm(dim=-1) > command_threshold
    return match * moving


class FeetSwingHeight(ManagerTermBase):
    """Penalize insufficient peak sole clearance when a completed swing lands."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv) -> None:
        super().__init__(cfg, env)
        self.peak = torch.full((env.num_envs, 2), -1.0, device=env.device)
        self.seen_stance = torch.zeros_like(self.peak, dtype=torch.bool)

    def reset(self, env_ids: Sequence[int] | torch.Tensor | slice | None = None) -> None:
        rows = slice(None) if env_ids is None else env_ids
        index_fill_(self.peak, rows, -1.0)
        index_fill_(self.seen_stance, rows, False)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        asset_cfg: SceneEntityCfg,
        sensor_cfg: SceneEntityCfg,
        command_name: str,
        sole_center_local: tuple[float, float, float],
        target_height: float,
        contact_threshold: float,
        command_threshold: float,
    ) -> torch.Tensor:
        data = env.scene[asset_cfg.name].data
        foot_pos = data.body_link_pos_w.torch[:, asset_cfg.body_ids]
        foot_quat = data.body_link_quat_w.torch[:, asset_cfg.body_ids]
        sole_pos = foot_pos + quat_apply(foot_quat, foot_pos.new_tensor(sole_center_local))
        terrain_height, valid = env.scene.terrain.get_height_map().query_nearest(sole_pos[..., :2])
        clearance = (sole_pos[..., 2] - terrain_height).clamp_min(0.0)

        sensor = env.scene.sensors[sensor_cfg.name]
        history = sensor.data.normal_force_matrix_w_history.torch[:, : env.cfg.decimation + 1, sensor_cfg.body_ids]
        contact = history.norm(dim=-1).amax(dim=-1) > contact_threshold
        # Newest first, with one sample from the previous control step.
        touchdown = contact[:, :-1] & ~contact[:, 1:]
        grounded = contact[:, 0]
        landed = touchdown.any(dim=1)
        moving = env.command_manager.get_command(command_name).norm(dim=-1) > command_threshold
        shortfall = (1.0 - self.peak.clamp_min(0.0) / target_height).clamp_min(0.0)
        cost = (shortfall.square() * (landed & (self.peak >= 0.0))).sum(dim=-1) * moving

        self.seen_stance |= grounded | landed
        self.peak.masked_fill_(grounded | landed | ~moving[:, None], -1.0)
        track = self.seen_stance & ~grounded & valid & moving[:, None]
        self.peak.copy_(torch.where(track, self.peak.maximum(clearance), self.peak))
        return cost


def soft_landing(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    command_name: str,
    contact_threshold: float,
    command_threshold: float,
) -> torch.Tensor:
    """Penalize the normal force on each foot's first contact sample."""
    sensor = env.scene.sensors[sensor_cfg.name]
    history = sensor.data.normal_force_matrix_w_history.torch[:, : env.cfg.decimation + 1, sensor_cfg.body_ids]
    forces = history.norm(dim=-1).amax(dim=-1)
    contact = forces > contact_threshold
    # Newest first, with one sample from the previous control step.
    touchdown = contact[:, :-1] & ~contact[:, 1:]
    moving = env.command_manager.get_command(command_name).norm(dim=-1) > command_threshold
    return (forces[:, :-1] * touchdown).sum(dim=(1, 2)) * moving


def _sole_samples_w(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    sole_center_local: tuple[float, float, float],
    sole_size: tuple[float, float],
) -> torch.Tensor:
    """Return a 5 by 3 sample grid on each foot's sole in world coordinates."""
    data = env.scene[asset_cfg.name].data
    foot_pos = data.body_link_pos_w.torch[:, asset_cfg.body_ids]
    foot_quat = data.body_link_quat_w.torch[:, asset_cfg.body_ids]
    length, width = sole_size
    x = torch.linspace(-length / 2, length / 2, 5, device=foot_pos.device, dtype=foot_pos.dtype)
    y = torch.linspace(-width / 2, width / 2, 3, device=foot_pos.device, dtype=foot_pos.dtype)
    grid_y, grid_x = torch.meshgrid(y, x, indexing="ij")
    offsets = torch.stack((grid_x, grid_y, torch.zeros_like(grid_x)), dim=-1).reshape(-1, 3)
    points = offsets + foot_pos.new_tensor(sole_center_local)
    return foot_pos.unsqueeze(-2) + quat_apply(foot_quat.unsqueeze(-2), points)


def foot_edge(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg,
    sole_center_local: tuple[float, float, float],
    sole_size: tuple[float, float],
    contact_threshold: float,
    speed_for_max_penalty: float,
) -> torch.Tensor:
    """Penalize edge exposure, with up to twice the cost for fast-moving sole points."""
    points_w = _sole_samples_w(env, asset_cfg, sole_center_local, sole_size)
    edge_score = env.scene.terrain.get_height_map().query_edge(points_w[..., :2])
    data = env.scene[asset_cfg.name].data
    ids = asset_cfg.body_ids
    offset_w = points_w - data.body_link_pos_w.torch[:, ids, None, :]
    linear_vel = data.body_link_lin_vel_w.torch[:, ids, None, :]
    angular_vel = data.body_link_ang_vel_w.torch[:, ids, None, :].expand_as(offset_w)
    point_speed = (linear_vel + angular_vel.cross(offset_w, dim=-1)).norm(dim=-1)
    edge_score = edge_score * (1.0 + (point_speed / speed_for_max_penalty).clamp(max=1.0))
    sole_cost = 0.5 * (edge_score.mean(dim=-1) + edge_score.amax(dim=-1))
    contact = feet_contact(env, sensor_cfg, contact_threshold)
    return (sole_cost * contact).sum(dim=-1)


def foot_foothold(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg,
    sole_center_local: tuple[float, float, float],
    sole_size: tuple[float, float],
    support_tolerance: float,
    contact_threshold: float,
) -> torch.Tensor:
    """Penalize unsupported samples beneath feet that are in contact with terrain."""
    points_w = _sole_samples_w(env, asset_cfg, sole_center_local, sole_size)
    heights, valid = env.scene.terrain.get_height_map().query_nearest(points_w[..., :2])
    unsupported = ~valid | (points_w[..., 2] - heights > support_tolerance)
    contact = feet_contact(env, sensor_cfg, contact_threshold)
    return (unsupported.float().mean(dim=-1) * contact).sum(dim=-1)


def foot_stumble(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, min_horizontal_force: float, horizontal_to_vertical_ratio: float
) -> torch.Tensor:
    """Count feet with a predominantly lateral terrain impact in this control step."""
    sensor = env.scene.sensors[sensor_cfg.name]
    history = sensor.data.normal_force_matrix_w_history.torch[:, : env.cfg.decimation, sensor_cfg.body_ids]
    horizontal_force = history[..., :2].norm(dim=-1)
    vertical_force = history[..., 2].abs()
    stumble = (horizontal_force > min_horizontal_force) & (
        horizontal_force > horizontal_to_vertical_ratio * vertical_force
    )
    return stumble.any(dim=(1, 3)).float().sum(dim=-1)


def heading_error(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Return the commanded yaw-rate magnitude as a proxy for the goal heading error."""
    return torch.abs(env.command_manager.get_command(command_name)[:, 2])


def dont_wait(
    env: ManagerBasedRLEnv, command_name: str, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Penalize standing still when there is a forward velocity command."""
    data = env.scene[asset_cfg.name].data
    lin_vel_cmd_x = env.command_manager.get_command(command_name)[:, 0]
    lin_vel_x = data.root_link_lin_vel_b.torch[:, 0]
    return (lin_vel_cmd_x > 0.3) * ((lin_vel_x < 0.15).float() + (lin_vel_x < 0).float() + (lin_vel_x < -0.15).float())


def feet_orientation_contact(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Penalize tilted feet while they are in contact with the ground."""
    data = env.scene[asset_cfg.name].data
    foot_quat = data.body_link_quat_w.torch[:, asset_cfg.body_ids]
    # Newton's GRAVITY_VEC_W holds per-env gravity in m/s^2; normalize before projecting.
    gravity_w = torch.nn.functional.normalize(data.GRAVITY_VEC_W.torch, dim=-1).unsqueeze(1)
    projected_gravity = quat_apply_inverse(foot_quat, gravity_w)
    tilt = projected_gravity[..., :2].norm(dim=-1)
    sensor = env.scene.sensors[sensor_cfg.name]
    history = sensor.data.normal_force_matrix_w_history.torch[:, : env.cfg.decimation + 1, sensor_cfg.body_ids]
    contact = history.norm(dim=-1).amax(dim=(1, 3)) > 1.0
    return (tilt * contact).sum(dim=-1)


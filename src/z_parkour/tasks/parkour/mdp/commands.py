"""Velocity commands for single-target Parkour tiles."""

from __future__ import annotations

from collections.abc import Sequence
from math import ceil, isfinite
from typing import TYPE_CHECKING, Any

import torch

from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.sim import PreviewSurfaceCfg, SphereCfg
from isaaclab.utils import configclass, index_fill_
from isaaclab.utils.math import quat_apply_inverse, yaw_quat

from ..terrains.terrain_cfg import TILE_TARGET

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class ParkourGoalCommand(CommandTerm):
    """Convert the active world-frame goal into a base velocity command."""

    cfg: ParkourGoalCommandCfg

    def __init__(self, cfg: ParkourGoalCommandCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.robot = env.scene[cfg.asset_name]
        self.terrain = env.scene.terrain
        if self.terrain is None or self.terrain.terrain_origins is None or self.terrain.cfg.terrain_generator is None:
            raise ValueError("ParkourGoalCommand requires generated terrain with tile origins.")
        if cfg.slowdown_distance <= 0:
            raise ValueError("ParkourGoalCommand requires a positive slowdown distance.")
        speed_min, speed_max = cfg.forward_speed_range
        if not (isfinite(speed_min) and isfinite(speed_max) and 0.0 < speed_min <= speed_max):
            raise ValueError("forward_speed_range must contain finite, positive, ordered bounds.")

        if not isfinite(cfg.max_yaw_rate) or cfg.max_yaw_rate <= 0 or cfg.goal_hold_s <= 0:
            raise ValueError("Goal commands require a positive yaw rate limit and dwell time.")

        candidates_w = self.terrain.flat_patches.get(TILE_TARGET)
        if candidates_w is None or candidates_w.shape[-2] == 0:
            raise ValueError(f"ParkourGoalCommand requires nonempty '{TILE_TARGET}' terrain patches.")
        self._candidate_goals_w = candidates_w

        self._goal_w = torch.zeros((self.num_envs, 3), device=self.device)
        self._command = torch.zeros_like(self._goal_w)
        self._forward_speed_limit = torch.full((self.num_envs,), speed_max, device=self.device)
        self._is_standing_env = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.goal_deadline = torch.zeros_like(self._forward_speed_limit)
        self._goal_start_step = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self._hold_steps = torch.zeros_like(self._goal_start_step)
        self.first_goal_reached = torch.zeros_like(self._is_standing_env)
        self.first_goal_valid = torch.zeros_like(self._is_standing_env)
        self.metrics["error_vel_xy"] = torch.zeros_like(self._forward_speed_limit)
        self.metrics["error_vel_yaw"] = torch.zeros_like(self._forward_speed_limit)
        # 每回合的累计误差，在 reset 时取平均后清零。
        self._error_xy_sum = torch.zeros_like(self._forward_speed_limit)
        self._error_yaw_sum = torch.zeros_like(self._forward_speed_limit)
        self._step_count = torch.zeros_like(self._forward_speed_limit)

    @property
    def command(self) -> torch.Tensor:
        """Forward and lateral velocity [m/s] and yaw rate [rad/s]."""
        return self._command

    @property
    def goal_w(self) -> torch.Tensor:
        """Episode target on the support surface in world coordinates [m]."""
        return self._goal_w

    @property
    def speed_limits(self) -> torch.Tensor:
        """Return each environment's forward speed (m/s) and yaw rate (rad/s) limits."""
        yaw_limit = torch.full_like(self._forward_speed_limit, self.cfg.max_yaw_rate)
        return torch.stack((self._forward_speed_limit, yaw_limit), dim=-1)

    def _resample_command(self, env_ids: Sequence[int] | slice) -> None:
        levels = self.terrain.terrain_levels[env_ids]
        columns = self.terrain.terrain_types[env_ids]
        goals_w = self._candidate_goals_w[levels, columns]
        robot_xy = self.robot.data.root_link_pos_w.torch[env_ids, :2]
        distances = (goals_w[..., :2] - robot_xy.unsqueeze(1)).norm(dim=-1)
        first = self.command_counter[env_ids] == 0
        min_distance = torch.where(first, 2.0, 2.5).unsqueeze(1)
        reachable = distances <= 7.0
        preferred = reachable & (distances >= min_distance)
        weights = torch.where(preferred.any(dim=1, keepdim=True), preferred, reachable)
        weights = weights | ~weights.any(dim=1, keepdim=True)
        indices = torch.multinomial(weights.float(), num_samples=1)
        self._goal_w[env_ids] = goals_w.gather(1, indices.unsqueeze(-1).expand(-1, -1, 3)).squeeze(1)
        sampled_limits = torch.empty_like(self._forward_speed_limit[env_ids])
        self._forward_speed_limit[env_ids] = sampled_limits.uniform_(*self.cfg.forward_speed_range)
        sampled_standing = torch.rand(sampled_limits.shape, device=self.device)
        self._is_standing_env[env_ids] = sampled_standing < self.cfg.rel_standing_envs
        self.first_goal_valid[env_ids] = torch.where(
            first, ~self._is_standing_env[env_ids], self.first_goal_valid[env_ids]
        )
        offset_b = self._goal_offset_b(env_ids)
        distance = offset_b[:, :2].norm(dim=-1)
        angle = torch.atan2(offset_b[:, 1], offset_b[:, 0]).abs()
        travel_s = distance / self._forward_speed_limit[env_ids]
        turn_s = angle / self.cfg.max_yaw_rate
        self.goal_deadline[env_ids] = 2.0 + 1.5 * (travel_s + turn_s)
        self._goal_start_step[env_ids] = self._env.common_step_counter
        self._hold_steps[env_ids] = 0
        self.time_left[env_ids] = self.goal_deadline[env_ids]
        self._write_command(env_ids)

    @property
    def standing_requested(self) -> torch.Tensor:
        """Include explicit standing commands and arrival on the current physics frame."""
        at_goal, _ = self._goal_status(slice(None))
        return self._is_standing_env | at_goal

    def _goal_status(self, env_ids):
        elapsed = (self._env.common_step_counter - self._goal_start_step[env_ids]) * self._env.step_dt
        delta = self.goal_w[env_ids, :2] - self.robot.data.root_link_pos_w.torch[env_ids, :2]
        return delta.norm(dim=-1) <= self.cfg.waypoint_radius, self.goal_deadline[env_ids] - elapsed

    def _record_arrival(self, env_ids, at_goal, remaining):
        self.first_goal_reached[env_ids] |= (self.command_counter[env_ids] == 1) & at_goal & (remaining >= 0)

    def finish_episode(self, env_ids):
        """Include the terminal physics frame, before Isaac Lab resets the robot."""
        self._record_arrival(env_ids, *self._goal_status(env_ids))
        return self.first_goal_reached[env_ids]

    def compute(self, dt: float):
        """Replace the current goal after cumulative dwell or deadline plus dwell grace."""
        self._update_metrics()
        ids = slice(None)
        at_goal, remaining = self._goal_status(ids)
        self._record_arrival(ids, at_goal, remaining)
        advanced = self._env.common_step_counter > self._goal_start_step
        self._hold_steps += (at_goal & advanced).long()
        self.time_left[:] = remaining.clamp_min(0)
        done = self._hold_steps >= ceil(self.cfg.goal_hold_s / dt)
        replace_ids = (done | (remaining < -self.cfg.goal_hold_s)).nonzero().flatten()
        self._resample(replace_ids)
        self._update_command()

    def _update_command(self) -> None:
        self._write_command(slice(None))

    def _goal_offset_b(self, env_ids):
        robot_data = self.robot.data
        offset_w = self.goal_w[env_ids] - robot_data.root_link_pos_w.torch[env_ids]
        offset_w[:, 2] = 0.0
        return quat_apply_inverse(yaw_quat(robot_data.root_link_quat_w.torch[env_ids]), offset_w)

    def goal_observation(self):
        """TGI goal in the robot's yaw frame and time left, including the terminal frame."""
        xy = self._goal_offset_b(slice(None))[:, :2]
        xy = xy.masked_fill(self._is_standing_env[:, None], 0.0)
        elapsed = (self._env.common_step_counter - self._goal_start_step) * self._env.step_dt
        remaining = (self.goal_deadline - elapsed).clamp_min(0)
        return torch.cat((xy, remaining[:, None]), dim=1)

    def _write_command(self, env_ids: Sequence[int] | slice) -> None:
        offset_b = self._goal_offset_b(env_ids)
        distance = offset_b[:, :2].norm(dim=-1)
        active = distance > self.cfg.waypoint_radius
        approach_scale = (distance / self.cfg.slowdown_distance).clamp(max=1.0)
        forward_limit = self._forward_speed_limit[env_ids] * approach_scale
        forward = (self.cfg.velocity_gain * offset_b[:, 0]).clamp_min(0.0).minimum(forward_limit)
        lateral = (self.cfg.velocity_gain * offset_b[:, 1]).clamp(
            min=-self.cfg.max_lateral_speed, max=self.cfg.max_lateral_speed
        )
        heading_error = torch.atan2(offset_b[:, 1], offset_b[:, 0])
        yaw_rate = (self.cfg.heading_gain * heading_error).clamp(-self.cfg.max_yaw_rate, self.cfg.max_yaw_rate)
        command = torch.stack((forward, lateral, yaw_rate), dim=-1) * active.unsqueeze(-1)
        # 站立环境：指令清零，与 UniformVelocityCommand 的 rel_standing_envs 行为一致。
        command = command.masked_fill(self._is_standing_env[env_ids].unsqueeze(-1), 0.0)
        self._command[env_ids] = command

    def _update_metrics(self) -> None:
        """累计每步速度跟踪误差；回合结束时在 ``reset`` 中取平均并写入 ``metrics``。"""
        error_xy = torch.linalg.norm(self.command[:, :2] - self.robot.data.root_link_lin_vel_b.torch[:, :2], dim=-1)
        error_yaw = torch.abs(self.command[:, 2] - self.robot.data.root_link_ang_vel_b.torch[:, 2])
        self._error_xy_sum += error_xy
        self._error_yaw_sum += error_yaw
        self._step_count += 1.0

    def reset(self, env_ids: Sequence[int] | slice | None = None) -> dict[str, torch.Tensor]:
        """把刚结束回合的平均误差写入 ``metrics``，再交给基类记录并清零。"""
        if env_ids is None:
            env_ids = slice(None)
        denom = self._step_count[env_ids].clamp_min(1.0)
        mean_error_xy = self._error_xy_sum[env_ids] / denom
        mean_error_yaw = self._error_yaw_sum[env_ids] / denom
        self.metrics["error_vel_xy"][env_ids] = mean_error_xy
        self.metrics["error_vel_yaw"][env_ids] = mean_error_yaw
        self.first_goal_reached[env_ids] = False
        extras = super().reset(env_ids)
        index_fill_(self._error_xy_sum, env_ids, 0.0)
        index_fill_(self._error_yaw_sum, env_ids, 0.0)
        index_fill_(self._step_count, env_ids, 0.0)
        return extras

    def _set_debug_vis_impl(self, debug_vis: bool) -> None:
        if debug_vis and not hasattr(self, "_goal_markers"):
            self._goal_markers = VisualizationMarkers(
                VisualizationMarkersCfg(
                    prim_path="/Visuals/Parkour/StartAndGoal",
                    markers={
                        "start": SphereCfg(
                            radius=0.20, visual_material=PreviewSurfaceCfg(diffuse_color=(0.0, 1.0, 0.0))
                        ),
                        "goal": SphereCfg(
                            radius=0.20, visual_material=PreviewSurfaceCfg(diffuse_color=(1.0, 0.0, 0.0))
                        ),
                    },
                )
            )
        if hasattr(self, "_goal_markers"):
            self._goal_markers.set_visibility(debug_vis)

    def _debug_vis_callback(self, event: Any) -> None:
        if not self.robot.is_initialized:
            return
        env_ids = self.command_counter.nonzero(as_tuple=True)[0]
        if env_ids.numel() == 0:
            return
        positions = torch.stack((self.terrain.env_origins[env_ids], self.goal_w[env_ids]), dim=1)
        positions[..., 2] += 0.10
        marker_indices = env_ids.new_tensor([0, 1]).repeat(env_ids.numel())
        self._goal_markers.visualize(
            translations=positions.flatten(0, 1),
            marker_indices=marker_indices,
            environment_ids=env_ids.repeat_interleave(2),
        )


@configclass
class ParkourGoalCommandCfg(CommandTermCfg):
    """Settings for the Parkour goal command."""

    class_type: type[CommandTerm] = ParkourGoalCommand
    resampling_time_range: tuple[float, float] = (0.0, 0.0)  # Deadline is assigned when the goal is drawn.
    goal_hold_s: float = 1.0

    asset_name: str = "robot"
    rel_standing_envs: float = 0.0
    """Probability of sampling a standing (zero-velocity) command each resample."""

    waypoint_radius: float = 0.30
    """Maximum planar distance [m] to accept the target."""

    forward_speed_range: tuple[float, float] = (0.45, 0.80)
    """Shared range [m/s] for sampling each command's forward velocity limit."""

    slowdown_distance: float = 1.0
    """Distance [m] at which the forward velocity limit starts decreasing toward the final target."""

    velocity_gain: float = 2.0
    """Gain [1/s] mapping planar position error to linear velocity."""

    heading_gain: float = 2.0
    """Gain [1/s] mapping heading error to yaw rate."""

    max_lateral_speed: float = 0.0
    """Magnitude limit [m/s] for lateral velocity during automatic goal tracking."""

    max_yaw_rate: float = 1.0
    """Fixed magnitude limit [rad/s] for the commanded yaw rate."""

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

from ..terrains.terrain_cfg import TARGET_PATCHES

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class ParkourGoalCommand(CommandTerm):
    """Convert the active world-frame goal into a base velocity command."""

    cfg: ParkourGoalCommandCfg

    def __init__(self, cfg: ParkourGoalCommandCfg, env: ManagerBasedRLEnv) -> None:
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

        candidates_w = []
        for name in TARGET_PATCHES:
            patches = self.terrain.flat_patches.get(name)
            if patches is None or patches.shape[-2] == 0:
                raise ValueError(f"ParkourGoalCommand requires nonempty '{name}' terrain patches.")
            candidates_w.append(patches)
        self.candidate_goals_w = torch.cat(candidates_w, dim=-2)

        # Target position on the support surface in world coordinates [m].
        self.goal_pos_w = torch.zeros((self.num_envs, 3), device=self.device)
        self._command = torch.zeros_like(self.goal_pos_w)
        self._forward_speed_limit = torch.full((self.num_envs,), speed_max, device=self.device)
        self._is_standing_env = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.goal_deadline = torch.zeros_like(self._forward_speed_limit)
        self._goal_start_step = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self._hold_steps = torch.zeros_like(self._goal_start_step)
        self.first_goal_reached = torch.zeros_like(self._is_standing_env)
        self.first_goal_valid = torch.zeros_like(self._is_standing_env)
        self.metrics["error_vel_xy"] = torch.zeros_like(self._forward_speed_limit)
        self.metrics["error_vel_yaw"] = torch.zeros_like(self._forward_speed_limit)
        # Accumulate tracking errors until reset logs the episode means.
        self._error_xy_sum = torch.zeros_like(self._forward_speed_limit)
        self._error_yaw_sum = torch.zeros_like(self._forward_speed_limit)
        self._step_count = torch.zeros_like(self._forward_speed_limit)

    @property
    def command(self) -> torch.Tensor:
        """Forward and lateral velocity [m/s] and yaw rate [rad/s]."""
        return self._command

    def reset(self, env_ids: Sequence[int] | slice | None = None) -> dict[str, torch.Tensor]:
        """Log the previous episode's mean tracking errors and select a new goal."""
        if env_ids is None:
            env_ids = slice(None)
        step_count = self._step_count[env_ids].clamp_min(1.0)
        self.metrics["error_vel_xy"][env_ids] = self._error_xy_sum[env_ids] / step_count
        self.metrics["error_vel_yaw"][env_ids] = self._error_yaw_sum[env_ids] / step_count
        self.first_goal_reached[env_ids] = False
        extras = super().reset(env_ids)
        self._update_command(env_ids)
        index_fill_(self._error_xy_sum, env_ids, 0.0)
        index_fill_(self._error_yaw_sum, env_ids, 0.0)
        index_fill_(self._step_count, env_ids, 0.0)
        return extras

    def compute(self, dt: float) -> None:
        """Update targets after continuous dwell, a standing pause, or the deadline grace period."""
        self._update_metrics()
        at_goal, remaining = self._goal_status(slice(None))
        reached = self.first_goal_valid & (self.command_counter == 1) & at_goal & (remaining >= 0)
        self.first_goal_reached |= reached
        goal_was_active = self._env.common_step_counter > self._goal_start_step
        holding = at_goal & goal_was_active & ~self._is_standing_env
        self._hold_steps.copy_(torch.where(holding, self._hold_steps + 1, 0))
        self.time_left[:] = remaining.clamp_min(0)
        dwell_complete = self._hold_steps >= ceil(self.cfg.goal_hold_s / dt)
        expired = torch.where(self._is_standing_env, remaining <= 0, remaining < -self.cfg.goal_hold_s)
        resample = dwell_complete | expired
        self._resample(resample.nonzero().flatten())
        self._update_command()

    def finish_episode(self, env_ids: Sequence[int] | torch.Tensor | slice) -> torch.Tensor:
        """Include the terminal physics frame, before Isaac Lab resets the robot."""
        at_goal, remaining = self._goal_status(env_ids)
        first = (self.command_counter[env_ids] == 1) & self.first_goal_valid[env_ids]
        self.first_goal_reached[env_ids] |= first & at_goal & (remaining >= 0)
        return self.first_goal_reached[env_ids]

    def _resample_command(self, env_ids: Sequence[int] | slice) -> None:
        """Sample a goal in the assigned tile and initialize the time available to reach it."""
        levels = self.terrain.terrain_levels[env_ids]
        columns = self.terrain.terrain_types[env_ids]
        robot = self.robot.data
        first_goal = self.command_counter[env_ids] == 0
        root_pos = robot.root_link_pos_w.torch[env_ids]
        root_quat = robot.root_link_quat_w.torch[env_ids]
        candidates_w = self.candidate_goals_w[levels, columns]

        # A completed crossing should be followed by a goal on the opposite side of the tile.
        distances = (candidates_w[..., :2] - root_pos[:, None, :2]).norm(dim=-1)
        tile_x = self.terrain.env_origins[env_ids, 0]
        old_on_positive_x = self.goal_pos_w[env_ids, 0] > tile_x
        opposite = (candidates_w[..., 0] > tile_x[:, None]) != old_on_positive_x[:, None]
        arrived = ~first_goal & ~self._is_standing_env[env_ids] & self._goal_status(env_ids)[0]
        separated = distances >= torch.where(first_goal, 2.0, 2.5).unsqueeze(1)
        separated |= ~separated.any(dim=1, keepdim=True)
        weights = torch.where(arrived[:, None], opposite, separated)
        indices = torch.multinomial(weights.float(), num_samples=1)
        goal_w = candidates_w.gather(1, indices.unsqueeze(-1).expand(-1, -1, 3)).squeeze(1)

        speed = root_pos.new_empty(len(root_pos)).uniform_(*self.cfg.forward_speed_range)
        standing = torch.rand_like(speed) < self.cfg.rel_standing_envs
        offset_xy = goal_w[:, :2] - root_pos[:, :2]
        offset_w = torch.cat((offset_xy, torch.zeros_like(offset_xy[:, :1])), dim=-1)
        offset_b = quat_apply_inverse(yaw_quat(root_quat), offset_w)
        distance = offset_b[:, :2].norm(dim=-1)
        turn_s = torch.atan2(offset_b[:, 1], offset_b[:, 0]).abs() / self.cfg.max_yaw_rate
        # The episode counter still holds the previous episode length during the first resample.
        elapsed = torch.where(first_goal, 0, self._env.episode_length_buf[env_ids]) * self._env.step_dt
        episode_remaining = (self._env.max_episode_length_s - elapsed).clamp_min(self._env.step_dt)
        travel_s = distance / speed
        deadline = torch.where(standing, self.cfg.goal_hold_s, 2.0 + 1.5 * (travel_s + turn_s))
        deadline = deadline.minimum(episode_remaining)

        self.goal_pos_w[env_ids] = goal_w
        self._forward_speed_limit[env_ids] = speed
        self._is_standing_env[env_ids] = standing
        self.first_goal_valid[env_ids] = torch.where(first_goal, ~standing, self.first_goal_valid[env_ids])
        self.goal_deadline[env_ids] = deadline
        self._goal_start_step[env_ids] = self._env.common_step_counter
        self._hold_steps[env_ids] = 0
        self.time_left[env_ids] = deadline

    def _goal_status(self, env_ids: Sequence[int] | torch.Tensor | slice) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the arrival mask and signed time remaining in seconds."""
        elapsed = (self._env.common_step_counter - self._goal_start_step[env_ids]) * self._env.step_dt
        delta = self.goal_pos_w[env_ids, :2] - self.robot.data.root_link_pos_w.torch[env_ids, :2]
        at_goal = delta.norm(dim=-1) <= self.cfg.waypoint_radius
        return at_goal, self.goal_deadline[env_ids] - elapsed

    def _update_command(self, env_ids: Sequence[int] | slice = slice(None)) -> None:
        """Convert the active goal to a body-frame velocity and slow down near it."""
        robot_data = self.robot.data
        root_xy = robot_data.root_link_pos_w.torch[env_ids, :2]
        root_yaw = yaw_quat(robot_data.root_link_quat_w.torch[env_ids])
        offset_xy = self.goal_pos_w[env_ids, :2] - root_xy
        offset_w = torch.cat((offset_xy, torch.zeros_like(offset_xy[:, :1])), dim=-1)
        offset_b = quat_apply_inverse(root_yaw, offset_w)
        forward_limit = self._forward_speed_limit[env_ids].masked_fill(self._is_standing_env[env_ids], 0.0)
        forward_offset, lateral_offset = offset_b[..., :2].unbind(dim=-1)
        distance = offset_b[..., :2].norm(dim=-1)
        standing = (forward_limit == 0) | (distance <= self.cfg.waypoint_radius)
        approach_scale = (distance / self.cfg.slowdown_distance).clamp(max=1.0)
        forward = (self.cfg.velocity_gain * forward_offset).clamp_min(0).minimum(forward_limit * approach_scale)
        lateral = (self.cfg.velocity_gain * lateral_offset).clamp(
            -self.cfg.max_lateral_speed, self.cfg.max_lateral_speed
        )
        heading_error = torch.atan2(lateral_offset, forward_offset)
        yaw_rate = (self.cfg.heading_gain * heading_error).clamp(-self.cfg.max_yaw_rate, self.cfg.max_yaw_rate)
        self._command[env_ids] = torch.stack((forward, lateral, yaw_rate), dim=-1).masked_fill(
            standing.unsqueeze(-1), 0.0
        )

    def _update_metrics(self) -> None:
        """Accumulate tracking errors until the command term is reset."""
        error_xy = torch.linalg.norm(self.command[:, :2] - self.robot.data.root_link_lin_vel_b.torch[:, :2], dim=-1)
        error_yaw = torch.abs(self.command[:, 2] - self.robot.data.root_link_ang_vel_b.torch[:, 2])
        self._error_xy_sum += error_xy
        self._error_yaw_sum += error_yaw
        self._step_count += 1.0

    def _set_debug_vis_impl(self, debug_vis: bool) -> None:
        if debug_vis and not hasattr(self, "_goal_markers"):
            self._goal_markers = VisualizationMarkers(
                VisualizationMarkersCfg(
                    prim_path="/Visuals/Task1/StartAndGoal",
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
        positions = torch.stack((self.terrain.env_origins[env_ids], self.goal_pos_w[env_ids]), dim=1)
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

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


def velocity_command_from_goal(
    offset_b: torch.Tensor, forward_limit: torch.Tensor, yaw_limit: float | torch.Tensor, cfg: ParkourGoalCommandCfg
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert a yaw-frame goal offset to a velocity command and standing flag."""
    x, y = offset_b[..., :2].unbind(dim=-1)
    distance = offset_b[..., :2].norm(dim=-1)
    standing = (forward_limit == 0) | (distance <= cfg.waypoint_radius)
    approach_scale = (distance / cfg.slowdown_distance).clamp(max=1.0)
    forward = (cfg.velocity_gain * x).clamp_min(0).minimum(forward_limit * approach_scale)
    lateral = (cfg.velocity_gain * y).clamp(-cfg.max_lateral_speed, cfg.max_lateral_speed)
    yaw_rate = (cfg.heading_gain * torch.atan2(y, x)).clamp(-yaw_limit, yaw_limit)
    command = torch.stack((forward, lateral, yaw_rate), dim=-1)
    return command.masked_fill(standing.unsqueeze(-1), 0.0), standing


def sample_parkour_goal(
    root_pos: torch.Tensor,
    root_quat: torch.Tensor,
    candidates_w: torch.Tensor,
    first: torch.Tensor,
    cfg: ParkourGoalCommandCfg,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Draw a tile target, forward speed, standing flag and deadline."""
    distances = (candidates_w[..., :2] - root_pos[:, None, :2]).norm(dim=-1)
    min_distance = torch.where(first, 2.0, 2.5).unsqueeze(1)
    reachable = distances <= 7.0
    preferred = reachable & (distances >= min_distance)
    weights = torch.where(preferred.any(dim=1, keepdim=True), preferred, reachable)
    weights = weights | ~weights.any(dim=1, keepdim=True)
    indices = torch.multinomial(weights.float(), num_samples=1)
    goal_w = candidates_w.gather(1, indices.unsqueeze(-1).expand(-1, -1, 3)).squeeze(1)
    forward_limit = root_pos.new_empty(len(root_pos)).uniform_(*cfg.forward_speed_range)
    standing = torch.rand_like(forward_limit) < cfg.rel_standing_envs
    offset_b = goal_offset_b(root_pos, root_quat, goal_w[:, :2])
    travel_s = offset_b[:, :2].norm(dim=-1) / forward_limit
    turn_s = torch.atan2(offset_b[:, 1], offset_b[:, 0]).abs() / cfg.max_yaw_rate
    return goal_w, forward_limit, standing, 2.0 + 1.5 * (travel_s + turn_s)


def goal_offset_b(root_pos: torch.Tensor, root_quat: torch.Tensor, goal_xy: torch.Tensor) -> torch.Tensor:
    """Return the planar offset to the target in the root yaw frame."""
    delta_xy = goal_xy - root_pos[..., :2]
    offset_w = torch.cat((delta_xy, torch.zeros_like(delta_xy[..., :1])), dim=-1)
    return quat_apply_inverse(yaw_quat(root_quat), offset_w)


def goal_resample_mask(
    hold_steps: torch.Tensor, remaining: torch.Tensor, dt: float, cfg: ParkourGoalCommandCfg
) -> torch.Tensor:
    """Replace goals after cumulative dwell or the deadline and its grace period."""
    return (hold_steps >= ceil(cfg.goal_hold_s / dt)) | (remaining < -cfg.goal_hold_s)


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
        self.candidate_goals_w = candidates_w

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

    def _resample_command(self, env_ids: Sequence[int] | slice) -> None:
        levels = self.terrain.terrain_levels[env_ids]
        columns = self.terrain.terrain_types[env_ids]
        robot = self.robot.data
        first = self.command_counter[env_ids] == 0
        goal, speed, standing, deadline = sample_parkour_goal(
            robot.root_link_pos_w.torch[env_ids],
            robot.root_link_quat_w.torch[env_ids],
            self.candidate_goals_w[levels, columns],
            first,
            self.cfg,
        )
        self._goal_w[env_ids] = goal
        self._forward_speed_limit[env_ids] = speed
        self._is_standing_env[env_ids] = standing
        self.first_goal_valid[env_ids] = torch.where(first, ~standing, self.first_goal_valid[env_ids])
        self.goal_deadline[env_ids] = deadline
        self._goal_start_step[env_ids] = self._env.common_step_counter
        self._hold_steps[env_ids] = 0
        self.time_left[env_ids] = self.goal_deadline[env_ids]

    @property
    def standing_requested(self) -> torch.Tensor:
        """Include explicit standing commands and arrival on the current physics frame."""
        at_goal, _ = self._goal_status(slice(None))
        return self._is_standing_env | at_goal

    def _goal_status(self, env_ids):
        elapsed = (self._env.common_step_counter - self._goal_start_step[env_ids]) * self._env.step_dt
        delta = self.goal_w[env_ids, :2] - self.robot.data.root_link_pos_w.torch[env_ids, :2]
        return delta.norm(dim=-1) <= self.cfg.waypoint_radius, self.goal_deadline[env_ids] - elapsed

    def finish_episode(self, env_ids):
        """Include the terminal physics frame, before Isaac Lab resets the robot."""
        at_goal, remaining = self._goal_status(env_ids)
        self.first_goal_reached[env_ids] |= (self.command_counter[env_ids] == 1) & at_goal & (remaining >= 0)
        return self.first_goal_reached[env_ids]

    def compute(self, dt: float) -> None:
        """Replace the current goal after cumulative dwell or deadline plus dwell grace."""
        self._update_metrics()
        at_goal, remaining = self._goal_status(slice(None))
        reached = (self.command_counter == 1) & at_goal & (remaining >= 0)
        self.first_goal_reached |= reached
        self._hold_steps += (at_goal & (self._env.common_step_counter > self._goal_start_step)).long()
        self.time_left[:] = remaining.clamp_min(0)
        self._resample(goal_resample_mask(self._hold_steps, remaining, dt, self.cfg).nonzero().flatten())
        self._update_command()

    def _goal_offset_b(self, env_ids):
        robot_data = self.robot.data
        return goal_offset_b(
            robot_data.root_link_pos_w.torch[env_ids],
            robot_data.root_link_quat_w.torch[env_ids],
            self.goal_w[env_ids, :2],
        )

    def goal_record(self) -> torch.Tensor:
        """World-frame goal, speed limits, and the goal clock, which the imagination advances itself.

        Layout: target world XY, forward and yaw limits, elapsed and allotted
        seconds, and accumulated dwell steps. A zero forward limit denotes standing.
        """
        elapsed = (self._env.common_step_counter - self._goal_start_step) * self._env.step_dt
        yaw_limit = self._forward_speed_limit.new_full(self._forward_speed_limit.shape, self.cfg.max_yaw_rate)
        limits = torch.stack((self._forward_speed_limit, yaw_limit), dim=-1)
        limits[self._is_standing_env, 0] = 0.0
        clock = torch.stack((elapsed, self.goal_deadline, self._hold_steps), dim=-1)
        return torch.cat((self._goal_w[:, :2], limits, clock), dim=-1)

    def _update_command(self, env_ids: Sequence[int] | slice = slice(None)) -> None:
        offset_b = self._goal_offset_b(env_ids)
        forward_limit = self._forward_speed_limit[env_ids].masked_fill(self._is_standing_env[env_ids], 0.0)
        command, _ = velocity_command_from_goal(offset_b, forward_limit, self.cfg.max_yaw_rate, self.cfg)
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
        self._update_command(env_ids)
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

"""Differentiable Parkour task rewards for imagined control steps.

Each reward function returns one raw value per batch element. ParkourRewards
applies the configured weights and control-step duration.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.utils.math import quat_apply, quat_apply_inverse, yaw_quat

if TYPE_CHECKING:
    from world_model.modules import DynamicsOutput, VisionDynamicsOutput


def track_lin_vel_xy(
    root_quat_w: torch.Tensor, anchor_lin_vel_w: torch.Tensor, command_xy: torch.Tensor, std: float
) -> torch.Tensor:
    """Reward planar anchor velocity tracking in the root yaw frame."""
    anchor_linear = quat_apply_inverse(yaw_quat(root_quat_w), anchor_lin_vel_w)
    linear_error = (anchor_linear[..., :2] - command_xy).square().sum(dim=-1)
    return torch.exp(-linear_error / std**2)


def track_ang_vel_z(
    anchor_quat_w: torch.Tensor, anchor_ang_vel_w: torch.Tensor, command_yaw_rate: torch.Tensor, std: float
) -> torch.Tensor:
    """Reward world yaw-rate tracking and low anchor-local roll and pitch rates."""
    anchor_angular = quat_apply_inverse(anchor_quat_w, anchor_ang_vel_w)
    yaw_error = (anchor_ang_vel_w[..., 2] - command_yaw_rate).square()
    angular_error = yaw_error + anchor_angular[..., :2].square().sum(dim=-1)
    return torch.exp(-angular_error / std**2)


def body_ang_vel_xy_l2(body_quat_w: torch.Tensor, body_ang_vel_w: torch.Tensor, std: float) -> torch.Tensor:
    """Reward low roll and pitch angular velocity in the body's local frame."""
    body_angular = quat_apply_inverse(body_quat_w, body_ang_vel_w)
    roll_pitch = body_angular[..., :2].square().sum(dim=-1)
    return torch.exp(-roll_pitch / std**2)


def joint_acc_l2(next_joint_vel: torch.Tensor, joint_vel: torch.Tensor, dt: float) -> torch.Tensor:
    """Sum squared joint accelerations from the velocity change over one control step."""
    joint_acc = (next_joint_vel - joint_vel) / dt
    return joint_acc.square().sum(dim=-1)


def action_rate_l2(action: torch.Tensor, pre_action: torch.Tensor) -> torch.Tensor:
    """Sum squared changes between consecutive raw policy actions."""
    return (action - pre_action).square().sum(dim=-1)


def joint_pos_limits(joint_pos: torch.Tensor, soft_joint_pos_limits: torch.Tensor) -> torch.Tensor:
    """Sum angular distances outside the per-joint soft limits shaped (num_joints, 2)."""
    lower, upper = soft_joint_pos_limits.to(joint_pos).unbind(dim=-1)
    return ((lower - joint_pos).clamp_min(0) + (joint_pos - upper).clamp_min(0)).sum(dim=-1)


def standing_foot_contact(foot_contact_prob: torch.Tensor, standing_requested: torch.Tensor) -> torch.Tensor:
    """Return the expected number of feet off the ground on standing steps."""
    return standing_requested.to(foot_contact_prob) * (1.0 - foot_contact_prob).sum(dim=-1)


def foot_slip(
    foot_quat_w: torch.Tensor,
    foot_lin_vel_w: torch.Tensor,
    foot_ang_vel_w: torch.Tensor,
    foot_contact_prob: torch.Tensor,
    standing_requested: torch.Tensor,
    sole_center_local: torch.Tensor,
) -> torch.Tensor:
    """Sum squared horizontal sole-center speeds weighted by contact during travel."""
    sole_offset = quat_apply(foot_quat_w, sole_center_local.to(foot_quat_w))
    sole_velocity = foot_lin_vel_w + foot_ang_vel_w.cross(sole_offset, dim=-1)
    slip = (sole_velocity[..., :2].square().sum(dim=-1) * foot_contact_prob).sum(dim=-1)
    return (1.0 - standing_requested.to(foot_contact_prob)) * slip


def foothold(
    foot_pos_w: torch.Tensor,
    foot_quat_w: torch.Tensor,
    foot_contact_prob: torch.Tensor,
    sole_points_local: torch.Tensor,
    height_query: Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
) -> torch.Tensor:
    """Sum unsupported fractions of the soles weighted by contact probability.

    Sole sample points have shape (num_points, 3) in foot-link coordinates.
    The height query maps world XY points to heights and a validity mask.
    Vertical distance to that surface approximates support.
    """
    samples = foot_pos_w.unsqueeze(-2) + quat_apply(foot_quat_w.unsqueeze(-2), sole_points_local.to(foot_pos_w))
    height, valid = height_query(samples[..., :2])
    distance = (samples[..., 2] - height).abs()
    support = torch.sigmoid((0.03 - distance) / 0.01)
    supported_fraction = torch.where(valid, support, 0.0).mean(dim=-1)
    return ((1.0 - supported_fraction) * foot_contact_prob).sum(dim=-1)


class ParkourRewards:
    """Score predicted GenCoord transitions with the simulator task's reward weights."""

    def __init__(
        self,
        weights: Mapping[str, float],
        params: Mapping[str, Mapping[str, float | tuple[float, float, float]]],
        soft_joint_pos_limits: torch.Tensor,
        *,
        dt: float,
        body_names: Sequence[str],
        root_name: str,
        anchor_name: str,
        foot_names: Sequence[str],
        height_query: Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> None:
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("Control step duration must be finite and positive.")
        if soft_joint_pos_limits.ndim != 2 or soft_joint_pos_limits.shape[-1] != 2:
            raise ValueError("Expected joint position limits shaped (num_joints, 2).")
        self.dt = dt
        self._weights = {name: weight for name, weight in weights.items() if weight != 0}
        self._joint_limits = soft_joint_pos_limits
        self._root = body_names.index(root_name)
        self._anchor = body_names.index(anchor_name)
        self._feet = [body_names.index(name) for name in foot_names]
        self._height_query = height_query

        self._tracking_std = {}
        for name in ("track_lin_vel_xy", "track_ang_vel_z", "body_ang_vel_xy_l2"):
            std = float(params[name]["std"]) if name in self._weights else 1.0
            if not math.isfinite(std) or std <= 0:
                raise ValueError(f"{name} requires a finite, positive std.")
            self._tracking_std[name] = std

        self._sole_center = None
        if "slip" in self._weights:
            self._sole_center = self._joint_limits.new_tensor(params["slip"]["sole_center_local"])

        self._sole_points = None
        if "foothold" in self._weights:
            if height_query is None:
                raise ValueError("The foothold reward requires a world-space terrain height query.")
            sole = params["foothold"]
            indices = self._joint_limits.new_tensor(range(5))
            x = sole["sole_local_x_start"] + sole["sole_local_x_spacing"] * indices
            y = sole["sole_local_y_start"] + sole["sole_local_y_spacing"] * indices[:3]
            xy = torch.cartesian_prod(x, y)
            z = torch.full_like(xy[:, :1], sole["sole_local_z"])
            self._sole_points = torch.cat((xy, z), dim=-1)

    def __call__(
        self,
        state: torch.Tensor,
        prediction: DynamicsOutput | VisionDynamicsOutput,
        *,
        bodies: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        command: torch.Tensor,
        action: torch.Tensor,
        pre_action: torch.Tensor,
        standing_requested: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Return total reward and weighted, dt-scaled terms with the rollout batch shape.

        Use the command and actions at t, with body kinematics and contact logits
        from the successor predicted by action[t]. Standing also includes arrival
        at the goal on that successor. Bodies are the four ForwardKinematics outputs.
        """
        next_state = prediction.next_state
        pos_w, quat_w, linear_w, angular_w = bodies
        num_joints = self._joint_limits.shape[0]

        contact_logits = prediction.foot_contact_logits
        if contact_logits.shape != (*next_state.shape[:-1], len(self._feet)):
            raise ValueError("Expected one contact logit per configured foot and predicted state.")
        contact = contact_logits.sigmoid()

        std = self._tracking_std
        terms = {
            "track_lin_vel_xy": track_lin_vel_xy(
                next_state[..., 3:7], linear_w[..., self._anchor, :], command[..., :2], std["track_lin_vel_xy"]
            ),
            "track_ang_vel_z": track_ang_vel_z(
                quat_w[..., self._anchor, :], angular_w[..., self._anchor, :], command[..., 2], std["track_ang_vel_z"]
            ),
            "body_ang_vel_xy_l2": body_ang_vel_xy_l2(
                quat_w[..., self._root, :], angular_w[..., self._root, :], std["body_ang_vel_xy_l2"]
            ),
            "joint_acc_l2": joint_acc_l2(next_state[..., -num_joints:], state[..., -num_joints:], self.dt),
            "action_rate_l2": action_rate_l2(action, pre_action),
            "joint_pos_limits": joint_pos_limits(next_state[..., 7 : 7 + num_joints], self._joint_limits),
            "still": standing_foot_contact(contact, standing_requested),
        }

        feet_quat = quat_w[..., self._feet, :]
        if self._sole_center is not None:
            terms["slip"] = foot_slip(
                feet_quat,
                linear_w[..., self._feet, :],
                angular_w[..., self._feet, :],
                contact,
                standing_requested,
                self._sole_center,
            )
        if self._sole_points is not None:
            assert self._height_query is not None
            terms["foothold"] = foothold(
                pos_w[..., self._feet, :], feet_quat, contact, self._sole_points, self._height_query
            )

        weighted = {name: self.dt * weight * terms[name] for name, weight in self._weights.items()}
        total = sum(weighted.values(), action[..., 0] * 0.0)
        return total, weighted

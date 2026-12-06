"""Terrain scans and contact wrenches for GenCoord dynamics."""

from collections.abc import Callable, Sequence
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from isaaclab.utils.math import quat_apply, quat_apply_inverse, yaw_quat

from world_model.kinematics import ForwardKinematics
from z_parkour.tasks.parkour.terrains.heightmap import hole_scan_offsets, nearby_terrain_clearance


class ContactGeometry(NamedTuple):
    """Terrain and kinematics evaluated at the state before the action."""

    features: torch.Tensor
    force_gate: torch.Tensor
    sole_quat: torch.Tensor
    sole_offset_w: torch.Tensor
    jacobian: torch.Tensor


class TerrainContact(nn.Module):
    """Apply TGI contact constraints and project sole wrenches into GenCoord."""

    def __init__(
        self,
        fk: ForwardKinematics,
        foot_names: Sequence[str],
        height_query: Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
        sole_points_local: torch.Tensor,
        *,
        nearest_height_query: Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> None:
        super().__init__()
        if not foot_names or len(set(foot_names)) != len(foot_names):
            raise ValueError("Expected distinct feet in the contact sensor's order.")
        if sole_points_local.ndim != 2 or sole_points_local.shape[1] != 3 or not len(sole_points_local):
            raise ValueError("Expected a nonempty sole grid of foot-local XYZ points.")
        self.fk = fk
        self.num_joints = fk.num_joints
        self.num_feet = len(foot_names)
        self._feet = tuple(fk.body_names.index(name) for name in foot_names)
        self.height_query = height_query
        self.nearest_height_query = nearest_height_query or height_query

        sole_points = sole_points_local.to(fk.consts)
        center = (sole_points.amin(dim=0) + sole_points.amax(dim=0)) / 2
        sole_xy = sole_points[:, :2] - center[:2]
        sole_offsets = F.pad(sole_xy, (0, 1))
        base_xy = torch.cartesian_prod(
            torch.linspace(-0.3, 0.9, 7, device=center.device, dtype=center.dtype),
            torch.linspace(-0.4, 0.4, 5, device=center.device, dtype=center.dtype),
        )
        self.register_buffer("sole_center", center, persistent=False)
        self.register_buffer("sole_offsets", sole_offsets, persistent=False)
        self.register_buffer("base_offsets", F.pad(base_xy, (0, 1)), persistent=False)
        critic_xy = torch.cartesian_prod(
            torch.linspace(-0.5, 0.9, 8, device=center.device, dtype=center.dtype),
            torch.linspace(-0.4, 0.4, 5, device=center.device, dtype=center.dtype),
        )
        self.register_buffer("critic_offsets", F.pad(critic_xy, (0, 1)), persistent=False)
        self.register_buffer("hole_offsets", hole_scan_offsets(center), persistent=False)
        self.register_buffer("moment_arms", torch.cat((sole_xy.abs().amax(dim=0).flip(0), center.new_tensor([0.02]))))
        self.feature_dim = 1 + len(base_xy) + self.num_feet * (1 + len(sole_points))

    def geometry(self, state: torch.Tensor, dt: float) -> ContactGeometry:
        """Read the base scan, per-foot scans, and sole gaps from the shared height map."""
        root_pos, root_quat = state[..., :3], state[..., 3:7]
        joint_pos = state[..., 7 : 7 + self.num_joints]
        foot_pos, foot_quat, foot_vel, foot_angular = self.fk.from_state(state)
        foot_pos, foot_quat = foot_pos[..., self._feet, :], foot_quat[..., self._feet, :]
        sole_offset_w = quat_apply(foot_quat, self.sole_center)
        sole_pos = foot_pos + sole_offset_w
        sole_samples = self._sole_samples(sole_pos, foot_quat)
        sole_height, sole_valid = self.height_query(sole_samples[..., :2])
        features = self._terrain_features(root_pos, yaw_quat(root_quat), sole_pos, sole_height, sole_valid)

        # Average force can include a touchdown later in the control interval.
        sole_vel = foot_vel[..., self._feet, :] + foot_angular[..., self._feet, :].cross(sole_offset_w, dim=-1)
        displacement = dt * sole_vel
        projected_xy = sole_samples[..., :2] + displacement[..., None, :2]
        projected_height, projected_valid = self.height_query(projected_xy)
        current_gate = self._force_gate(sole_pos[..., 2], sole_height, sole_valid)
        projected_gate = self._force_gate(sole_pos[..., 2] + displacement[..., 2], projected_height, projected_valid)
        force_gate = torch.maximum(current_gate, projected_gate)
        jacobian = self.fk.spatial_jacobian(root_quat, joint_pos)[..., self._feet, :, :]
        return ContactGeometry(features, force_gate, foot_quat, sole_offset_w, jacobian)

    def _sole_samples(self, sole_pos: torch.Tensor, foot_quat: torch.Tensor) -> torch.Tensor:
        return sole_pos.unsqueeze(-2) + quat_apply(yaw_quat(foot_quat).unsqueeze(-2), self.sole_offsets)

    def _root_scan(
        self, root_pos: torch.Tensor, heading: torch.Tensor, offsets: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        samples = root_pos.unsqueeze(-2) + quat_apply(heading.unsqueeze(-2), offsets)
        return self.height_query(samples[..., :2])

    def _terrain_features(
        self,
        root_pos: torch.Tensor,
        heading: torch.Tensor,
        sole_pos: torch.Tensor,
        sole_height: torch.Tensor,
        sole_valid: torch.Tensor,
    ) -> torch.Tensor:
        root_height, root_valid = self.height_query(root_pos[..., :2])
        base_height, base_valid = self._root_scan(root_pos, heading, self.base_offsets)
        center_height, center_valid = self.height_query(sole_pos[..., :2])
        base_clearance = torch.where(root_valid, root_pos[..., 2] - root_height, 1.0)
        base_scan = (base_height - root_height.unsqueeze(-1)).clamp(-1, 1)
        base_scan = torch.where(base_valid & root_valid.unsqueeze(-1), base_scan, -1.0)
        sole_clearance = torch.where(center_valid, sole_pos[..., 2] - center_height, 1.0)
        sole_scan = (sole_height - center_height.unsqueeze(-1)).clamp(-1, 1)
        sole_scan = torch.where(sole_valid & center_valid.unsqueeze(-1), sole_scan, -1.0)
        return torch.cat((base_clearance.unsqueeze(-1), base_scan, sole_clearance, sole_scan.flatten(-2)), dim=-1)

    def root_clearances(self, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return root height above the surface directly below and above the highest nearby surface."""
        root_pos, root_quat = state[..., :3], state[..., 3:7]
        height, valid = self.height_query(root_pos[..., :2])
        return (
            torch.where(valid, root_pos[..., 2] - height, torch.inf),
            nearby_terrain_clearance(root_pos, root_quat, self.hole_offsets, self.height_query),
        )

    @property
    def critic_feature_dim(self) -> int:
        return self.feature_dim + 3 * self.num_feet + len(self.critic_offsets)

    def critic_features(self, state: torch.Tensor) -> torch.Tensor:
        """Return model terrain features, yaw-frame sole positions, and a wider terrain scan."""
        root_pos, root_quat = state[..., :3], state[..., 3:7]
        heading = yaw_quat(root_quat)
        pos, quat, _, _ = self.fk.from_state(state)
        foot_quat = quat[..., self._feet, :]
        sole_pos = pos[..., self._feet, :] + quat_apply(foot_quat, self.sole_center)
        points = self._sole_samples(sole_pos, foot_quat)
        sole_height, sole_valid = self.height_query(points[..., :2])
        terrain = self._terrain_features(root_pos, heading, sole_pos, sole_height, sole_valid)
        feet = quat_apply_inverse(heading.unsqueeze(-2), sole_pos - root_pos.unsqueeze(-2)).flatten(-2)
        height, valid = self._root_scan(root_pos, heading, self.critic_offsets)
        scan = (root_pos[..., 2, None] - height - 0.75).clamp(-1, 1)
        return torch.cat((terrain, feet, torch.where(valid, scan, 1.0)), dim=-1)

    @staticmethod
    def _force_gate(sole_z: torch.Tensor, height: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        highest_index = height.detach().masked_fill(~valid, -torch.inf).argmax(dim=-1, keepdim=True)
        highest = height.gather(-1, highest_index).squeeze(-1)
        has_surface = valid.any(dim=-1)
        gap = torch.where(has_surface, sole_z - highest, 1.0)
        return torch.sigmoid((0.04 - gap) / 0.01) * has_surface

    @torch.no_grad()
    def unsupported_fraction(self, state: torch.Tensor) -> torch.Tensor:
        """Estimate the share of each sole without terrain at its center's support height."""
        pos, quat, _, _ = self.fk.from_state(state)
        foot_quat = quat[..., self._feet, :]
        sole_pos = pos[..., self._feet, :] + quat_apply(foot_quat, self.sole_center)
        center_height, center_valid = self.nearest_height_query(sole_pos[..., :2])
        samples = self._sole_samples(sole_pos, foot_quat)
        height, valid = self.nearest_height_query(samples[..., :2])
        unsupported = torch.sigmoid(((height - center_height.unsqueeze(-1)).abs() - 0.03) / 0.01)
        return torch.where(valid & center_valid.unsqueeze(-1), unsupported, 1.0).mean(dim=-1)

    def forward(
        self,
        root_quat: torch.Tensor,
        geometry: ContactGeometry,
        contact: torch.Tensor,
        friction: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return contact logits, world forces in newtons, and scaled generalized forces."""
        # BCE predicts step-end contact. Average force is gated independently
        # because a foot can exert force and lift off within the same step.
        contact_logits = contact[..., 0]
        normal_force = 100.0 * geometry.force_gate * F.softplus(contact[..., 1])

        # The terrain is a height field with an upward normal, as in TGI.
        tangent = quat_apply(yaw_quat(root_quat).unsqueeze(-2), F.pad(contact[..., 2:4], (0, 1)))
        tangent_norm = (tangent.square().sum(dim=-1, keepdim=True) + 1e-8).sqrt()
        tangent_force = friction.clamp_min(0).unsqueeze(-1) * tangent_norm.tanh() * tangent / tangent_norm
        force_w = normal_force.unsqueeze(-1) * (tangent_force + tangent.new_tensor((0.0, 0.0, 1.0)))
        sole_moment = normal_force.unsqueeze(-1) * self.moment_arms * contact[..., 4:7].tanh()
        moment_w = quat_apply(geometry.sole_quat, sole_moment)

        # J is evaluated at the foot link origin, so shift the sole wrench to that origin.
        origin_moment = moment_w + geometry.sole_offset_w.cross(force_w, dim=-1)
        wrench = torch.cat((force_w, origin_moment), dim=-1)
        generalized = (geometry.jacobian.mT @ wrench.unsqueeze(-1)).squeeze(-1).sum(dim=-2)
        base_force, base_moment, joint_torque = generalized.split((3, 3, self.num_joints), dim=-1)
        scaled = torch.cat(
            (
                quat_apply_inverse(root_quat, base_force) / 350.0,
                quat_apply_inverse(root_quat, base_moment) / 100.0,
                joint_torque / 50.0,
            ),
            dim=-1,
        )
        return contact_logits, force_w, scaled

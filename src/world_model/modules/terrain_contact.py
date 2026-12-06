"""Terrain scans and contact wrenches for GenCoord dynamics."""

from collections.abc import Callable, Sequence
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from isaaclab.utils.math import quat_apply, quat_apply_inverse, yaw_quat

from world_model.kinematics import ForwardKinematics


class ContactGeometry(NamedTuple):
    """Terrain and kinematics evaluated at the state before the action."""

    features: torch.Tensor
    gap: torch.Tensor
    valid: torch.Tensor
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
        self.register_buffer("moment_arms", torch.cat((sole_xy.abs().amax(dim=0).flip(0), center.new_tensor([0.02]))))
        self.feature_dim = 1 + len(base_xy) + self.num_feet * (1 + len(sole_points))

    def geometry(self, state: torch.Tensor) -> ContactGeometry:
        """Read the base scan, per-foot scans, and sole gaps from the shared height map."""
        root_pos, root_quat = state[..., :3], state[..., 3:7]
        joint_pos = state[..., 7 : 7 + self.num_joints]
        foot_pos, foot_quat, _, _ = self.fk.from_state(state)
        foot_pos, foot_quat = foot_pos[..., self._feet, :], foot_quat[..., self._feet, :]
        sole_offset_w = quat_apply(foot_quat, self.sole_center)
        sole_pos = foot_pos + sole_offset_w
        sole_samples = sole_pos.unsqueeze(-2) + quat_apply(yaw_quat(foot_quat).unsqueeze(-2), self.sole_offsets)
        base_samples = root_pos.unsqueeze(-2) + quat_apply(yaw_quat(root_quat).unsqueeze(-2), self.base_offsets)
        root_height, root_valid = self.height_query(root_pos[..., :2])
        base_height, base_valid = self.height_query(base_samples[..., :2])
        sole_height, sole_valid = self.height_query(sole_samples[..., :2])
        center_height, center_valid = self.height_query(sole_pos[..., :2])

        base_clearance = torch.where(root_valid, root_pos[..., 2] - root_height, 1.0)
        base_scan = (base_height - root_height.unsqueeze(-1)).clamp(-1, 1)
        base_scan = torch.where(base_valid & root_valid.unsqueeze(-1), base_scan, -1.0)
        sole_clearance = torch.where(center_valid, sole_pos[..., 2] - center_height, 1.0)
        sole_scan = (sole_height - center_height.unsqueeze(-1)).clamp(-1, 1)
        sole_scan = torch.where(sole_valid & center_valid.unsqueeze(-1), sole_scan, -1.0)
        features = torch.cat((base_clearance.unsqueeze(-1), base_scan, sole_clearance, sole_scan.flatten(-2)), dim=-1)

        highest_index = sole_height.detach().masked_fill(~sole_valid, -torch.inf).argmax(dim=-1, keepdim=True)
        highest = sole_height.gather(-1, highest_index).squeeze(-1)
        valid = sole_valid.any(dim=-1)
        gap = torch.where(valid, sole_pos[..., 2] - highest, 1.0)
        jacobian = self.fk.spatial_jacobian(root_quat, joint_pos)[..., self._feet, :, :]
        return ContactGeometry(features, gap, valid, foot_quat, sole_offset_w, jacobian)

    def forward(
        self,
        root_quat: torch.Tensor,
        geometry: ContactGeometry,
        contact: torch.Tensor,
        friction: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return contact logits, world forces in newtons, and scaled generalized forces."""
        gate = torch.sigmoid((0.04 - geometry.gap) / 0.01) * geometry.valid
        load_probability = gate * contact[..., 0].sigmoid()
        normal_force = 100.0 * load_probability * F.softplus(contact[..., 1])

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
        return torch.logit(load_probability.clamp(1e-5, 1 - 1e-5)), force_w, scaled

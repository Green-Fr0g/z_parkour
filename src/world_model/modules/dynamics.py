"""Differentiable GenCoord dynamics and foot-contact predictions for Parkour."""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
from torch import nn

from isaaclab.utils.math import quat_apply, quat_apply_inverse, quat_mul

from world_model.models import MLP, EmpiricalNormalization

from .terrain_contact import ContactGeometry, TerrainContact


class DynamicsOutput(NamedTuple):
    """Predictions following action[t], aligned with the next in-episode replay row."""

    next_state: torch.Tensor
    foot_contact_logits: torch.Tensor
    foot_contact_force: torch.Tensor  # World axes, [*batch, feet, 3], mean force over the step in newtons.


class _GenCoordDynamics(nn.Module):
    """Shared GenCoord state, action and contact computations.

    State follows the replay layout [root world position, xyzw quaternion,
    joint positions, root world linear and angular velocities, joint velocities].
    The raw context contains friction, torso CoM offset, and joint encoder bias.
    The model scales it using the task's randomization ranges.
    Optional terrain features describe the ground at the current state.
    """

    def __init__(
        self,
        action_scale: torch.Tensor,
        action_offset: torch.Tensor,
        dt: float,
        decimation: int,
        *,
        num_feet: int = 2,
        terrain_feature_dim: int = 0,
        hidden_dims: tuple[int, ...] = (2048, 2048, 2048),
        latent_dim: int = 0,
        sim_context_scale: torch.Tensor | None = None,
        sim_context_midpoint: torch.Tensor | None = None,
        terrain_contact: TerrainContact | None = None,
    ) -> None:
        super().__init__()
        if action_scale.ndim != 1 or not action_scale.numel() or action_offset.shape != action_scale.shape:
            raise ValueError("Action scale and offset must have the same nonempty joint shape.")
        if not math.isfinite(dt) or dt <= 0 or decimation < 1:
            raise ValueError("Control step duration and decimation must be positive.")
        if num_feet < 1 or terrain_feature_dim < 0:
            raise ValueError("Expected a positive foot count and a nonnegative terrain feature width.")

        self.num_joints = action_scale.numel()
        if terrain_contact is not None:
            if terrain_contact.num_joints != self.num_joints or terrain_contact.num_feet != num_feet:
                raise ValueError("Contact kinematics must match the model's joint and foot counts.")
            if terrain_feature_dim:
                raise ValueError("TerrainContact computes its own terrain features.")
            terrain_feature_dim = terrain_contact.feature_dim
        self.terrain_contact = terrain_contact
        self.num_feet = num_feet
        self.terrain_feature_dim = terrain_feature_dim
        self.dt = dt
        self.substep_coeff = (decimation + 1) / (2 * decimation)
        self.state_dim = 13 + 2 * self.num_joints
        self.sim_context_dim = 4 + self.num_joints
        velocity_dim = 6 + self.num_joints
        self._physical_prediction_dim = velocity_dim + 4 * num_feet
        if terrain_contact is not None:
            self._physical_prediction_dim = velocity_dim + 7 * num_feet + velocity_dim**2
        self.register_buffer("action_scale", action_scale.detach().clone())
        self.register_buffer("action_offset", action_offset.detach().clone())

        state_feature_dim = 10 + 2 * self.num_joints
        self.state_normalizer = EmpiricalNormalization(state_feature_dim)
        self.action_normalizer = EmpiricalNormalization(self.num_joints)
        context_shape = (self.sim_context_dim,)
        scale = (
            action_scale.new_ones(context_shape) if sim_context_scale is None else sim_context_scale.to(action_scale)
        )
        midpoint = (
            action_scale.new_zeros(context_shape)
            if sim_context_midpoint is None
            else sim_context_midpoint.to(action_scale)
        )
        if (
            scale.shape != context_shape
            or midpoint.shape != context_shape
            or not torch.isfinite(scale).all()
            or not torch.isfinite(midpoint).all()
            or (scale <= 0).any()
        ):
            raise ValueError("Expected finite context parameters and positive scales in simulation-context order.")
        self.register_buffer("sim_context_scale", scale.detach().clone())
        self.register_buffer("sim_context_midpoint", midpoint.detach().clone())
        width = state_feature_dim + self.num_joints + self.sim_context_dim + terrain_feature_dim + latent_dim
        self.network = MLP(
            width, self._physical_prediction_dim + latent_dim, hidden_dims, activation="gelu", layer_norm=True
        )
        if terrain_contact is not None:
            nn.init.zeros_(self.network[-1].weight)
            nn.init.zeros_(self.network[-1].bias)

    def represent(self, state: torch.Tensor) -> torch.Tensor:
        """Keep root height and express gravity and root twist in the root frame."""
        root_pos, root_quat, joint_pos, root_vel, root_ang_vel, joint_vel = state.split(
            (3, 4, self.num_joints, 3, 3, self.num_joints), dim=-1
        )
        gravity = state.new_tensor((0.0, 0.0, -1.0))
        return torch.cat(
            (
                root_pos[..., 2:3],
                quat_apply_inverse(root_quat, gravity),
                quat_apply_inverse(root_quat, root_vel),
                quat_apply_inverse(root_quat, root_ang_vel),
                joint_pos,
                joint_vel,
            ),
            dim=-1,
        )

    def process_action(self, action: torch.Tensor) -> torch.Tensor:
        """Map raw policy actions to nominal joint position targets."""
        return action * self.action_scale + self.action_offset

    def _input_features(self, state: torch.Tensor, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch_shape = state.shape[:-1]
        if state.shape[-1:] != (self.state_dim,) or action.shape != (*batch_shape, self.num_joints):
            raise ValueError("Expected matching batch shapes and configured widths for state and action.")
        return self.represent(state), self.process_action(action)

    @torch.no_grad()
    def update_normalization(self, state: torch.Tensor, action: torch.Tensor) -> None:
        """Update state and action statistics once per freshly collected row."""
        state_features, joint_target = self._input_features(state, action)
        state_normalizer_training = self.state_normalizer.training
        action_normalizer_training = self.action_normalizer.training
        self.state_normalizer.train()
        self.action_normalizer.train()
        try:
            self.state_normalizer.update(state_features)
            self.action_normalizer.update(joint_target)
        finally:
            self.state_normalizer.train(state_normalizer_training)
            self.action_normalizer.train(action_normalizer_training)

    def _normalized_inputs(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        sim_ctx: torch.Tensor,
        terrain_features: torch.Tensor | None = None,
    ) -> tuple[list[torch.Tensor], ContactGeometry | None]:
        state_features, joint_target = self._input_features(state, action)
        if sim_ctx.shape != (*state.shape[:-1], self.sim_context_dim):
            raise ValueError("Expected one simulation context per state.")
        context = (sim_ctx - self.sim_context_midpoint) / self.sim_context_scale
        features = [
            self.state_normalizer(state_features),
            self.action_normalizer(joint_target),
            context,
        ]
        geometry = None
        if self.terrain_contact is not None:
            if terrain_features is not None:
                raise ValueError("TerrainContact computes its own terrain features.")
            geometry = self.terrain_contact.geometry(state, self.dt)
            terrain_features = geometry.features
        if terrain_features is None:
            if self.terrain_feature_dim:
                raise ValueError("Terrain features are required for this model.")
        else:
            if terrain_features.shape != (*state.shape[:-1], self.terrain_feature_dim):
                raise ValueError("Terrain features must match the state batch shape and configured feature width.")
            features.append(terrain_features)
        return features, geometry

    def _physical_output(
        self,
        state: torch.Tensor,
        prediction: torch.Tensor,
        sim_ctx: torch.Tensor,
        geometry: ContactGeometry | None,
    ) -> DynamicsOutput:
        prediction = prediction.to(state)
        if self.terrain_contact is not None:
            assert geometry is not None
            velocity_dim = 6 + self.num_joints
            free_delta, contact, response = prediction.split((velocity_dim, 7 * self.num_feet, velocity_dim**2), dim=-1)
            logits, force_world, generalized_force = self.terrain_contact(
                state[..., 3:7], geometry, contact.unflatten(-1, (self.num_feet, 7)), sim_ctx[..., :1]
            )
            # B maps scaled generalized forces to velocity increments over this control step.
            response = response.unflatten(-1, (velocity_dim, velocity_dim))
            contact_delta = (response @ generalized_force.unsqueeze(-1)).squeeze(-1)
            return DynamicsOutput(self._integrate(state, free_delta + contact_delta), logits, force_world)

        delta, contact_logits, force = prediction.split((6 + self.num_joints, self.num_feet, 3 * self.num_feet), dim=-1)
        force_world = quat_apply(state[..., None, 3:7], force.unflatten(-1, (self.num_feet, 3)))
        return DynamicsOutput(self._integrate(state, delta), contact_logits, force_world)

    def _integrate(self, state: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        root_pos, root_quat, joint_pos, root_vel, root_ang_vel, joint_vel = state.split(
            (3, 4, self.num_joints, 3, 3, self.num_joints), dim=-1
        )
        delta_vel, delta_ang_vel, delta_joint_vel = delta.split((3, 3, self.num_joints), dim=-1)
        delta_vel = quat_apply(root_quat, delta_vel)
        delta_ang_vel = quat_apply(root_quat, delta_ang_vel)
        # The mean of semi-implicit substep velocities under a constant acceleration.
        next_root_pos = root_pos + (root_vel + self.substep_coeff * delta_vel) * self.dt
        next_joint_pos = joint_pos + (joint_vel + self.substep_coeff * delta_joint_vel) * self.dt
        rotation = (root_ang_vel + self.substep_coeff * delta_ang_vel) * self.dt
        half_angle = 0.5 * torch.linalg.vector_norm(rotation, dim=-1, keepdim=True)
        delta_quat = torch.cat((0.5 * rotation * torch.sinc(half_angle / math.pi), half_angle.cos()), dim=-1)
        next_root_quat = nn.functional.normalize(quat_mul(delta_quat, root_quat), dim=-1)
        return torch.cat(
            (
                next_root_pos,
                next_root_quat,
                next_joint_pos,
                root_vel + delta_vel,
                root_ang_vel + delta_ang_vel,
                joint_vel + delta_joint_vel,
            ),
            dim=-1,
        )


class Dynamics(_GenCoordDynamics):
    """Predict root-frame velocity increments and integrate one control step."""

    def __init__(
        self,
        action_scale: torch.Tensor,
        action_offset: torch.Tensor,
        dt: float,
        decimation: int,
        *,
        num_feet: int = 2,
        terrain_feature_dim: int = 0,
        hidden_dims: tuple[int, ...] = (2048, 2048, 2048),
        sim_context_scale: torch.Tensor | None = None,
        sim_context_midpoint: torch.Tensor | None = None,
        terrain_contact: TerrainContact | None = None,
    ) -> None:
        super().__init__(
            action_scale,
            action_offset,
            dt,
            decimation,
            num_feet=num_feet,
            terrain_feature_dim=terrain_feature_dim,
            hidden_dims=hidden_dims,
            sim_context_scale=sim_context_scale,
            sim_context_midpoint=sim_context_midpoint,
            terrain_contact=terrain_contact,
        )

    def forward(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        sim_ctx: torch.Tensor,
        terrain_features: torch.Tensor | None = None,
    ) -> DynamicsOutput:
        features, geometry = self._normalized_inputs(state, action, sim_ctx, terrain_features)
        return self._physical_output(state, self.network(torch.cat(features, dim=-1)), sim_ctx, geometry)

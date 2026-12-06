"""Fit GenCoord dynamics on contiguous replay sequences."""

import math
from collections.abc import Callable

import torch
from tensordict import TensorDictBase
from torch.nn import functional as F

from isaaclab.utils.math import matrix_from_quat

from world_model.modules import DepthAutoencoder, Dynamics, DynamicsOutput, VisionDynamics
from world_model.utils.optimizer import build_optimizers, optimize_step


class WorldModelLearner:
    """Supervise a physical or visual world model over multiple control steps."""

    def __init__(
        self,
        dynamics: Dynamics | VisionDynamics,
        *,
        depth_model: DepthAutoencoder | None = None,
        terrain_features: Callable[[torch.Tensor], torch.Tensor] | None = None,
        learning_rate: float = 2e-4,
        max_grad_norm: float = 1.0,
        contact_weight: float = 0.5,
        force_weight: float = 0.5,
        latent_weight: float = 1.0,
        force_scale: float = 100.0,
        impact_threshold: float = 450.0,
        nominal_root_position_error: float = 0.01,
        nominal_root_orientation_error: float = 0.02,
        nominal_joint_position_error: float = 0.1,
        nominal_root_velocity_error: float = 1.0,
        nominal_root_angular_velocity_error: float = math.pi,
        nominal_joint_velocity_error: float = 3.14,
    ) -> None:
        if isinstance(dynamics, VisionDynamics):
            if depth_model is None or dynamics.latent_dim != depth_model.latent_dim:
                raise ValueError("Visual dynamics requires a depth model with the same latent width.")
        elif depth_model is not None:
            raise ValueError("The depth model requires visual dynamics.")
        external_terrain = dynamics.terrain_feature_dim > 0 and dynamics.terrain_contact is None
        if external_terrain != (terrain_features is not None):
            raise ValueError("Supply a terrain feature function when the dynamics uses terrain input.")
        if any(not math.isfinite(x) or x <= 0 for x in (max_grad_norm, force_scale)):
            raise ValueError("max_grad_norm and force_scale must be finite and positive.")
        if any(not math.isfinite(x) or x < 0 for x in (contact_weight, force_weight, latent_weight)):
            raise ValueError("Loss weights must be finite and nonnegative.")
        if not math.isfinite(impact_threshold) or impact_threshold < 0:
            raise ValueError("The impact threshold must be finite and nonnegative.")
        nominal_errors = {
            "root_position_loss": nominal_root_position_error,
            "root_orientation_loss": nominal_root_orientation_error,
            "joint_position_loss": nominal_joint_position_error,
            "root_velocity_loss": nominal_root_velocity_error,
            "root_angular_velocity_loss": nominal_root_angular_velocity_error,
            "joint_velocity_loss": nominal_joint_velocity_error,
        }
        if any(not math.isfinite(error) or error <= 0 for error in nominal_errors.values()):
            raise ValueError("Nominal state errors must be finite and positive.")
        self._state_error_squares = {name: error**2 for name, error in nominal_errors.items()}
        self.dynamics = dynamics
        self.depth_model = depth_model
        self.terrain_features = terrain_features
        self.max_grad_norm = max_grad_norm
        self.contact_weight = contact_weight
        self.force_weight = force_weight
        self.latent_weight = latent_weight
        self.force_scale = force_scale
        self.impact_threshold = impact_threshold
        joints = dynamics.num_joints
        self.state_loss_widths = {
            "root_position_loss": 3,
            "root_orientation_loss": 9,
            "joint_position_loss": joints,
            "root_velocity_loss": 3,
            "root_angular_velocity_loss": 3,
            "joint_velocity_loss": joints,
        }
        self.optimizers = build_optimizers([dynamics], learning_rate, next(dynamics.parameters()).device)

    @torch.no_grad()
    def update_normalization(self, state: torch.Tensor, action: torch.Tensor) -> None:
        """Fit the state and action statistics from fresh simulator observations."""
        reference = self.dynamics.action_scale
        self.dynamics.update_normalization(state.to(reference), action.to(reference))

    def update(self, sequence: TensorDictBase) -> dict[str, torch.Tensor]:
        """Fit K successor predictions to K+1 replay rows with batch then time axes."""
        batch = self._prepare_sequence(sequence)
        latent_sequence = self._encode_depth(sequence)
        self.dynamics.train().requires_grad_(True)
        losses = self._sequence_loss(batch, latent_sequence)

        grad_norm = optimize_step(self.optimizers, losses["loss"], self.dynamics.parameters(), self.max_grad_norm)
        assert grad_norm is not None
        return {name: value.detach() for name, value in {**losses, "grad_norm": grad_norm}.items()}

    def _prepare_sequence(self, sequence: TensorDictBase) -> TensorDictBase:
        if sequence.ndim != 2 or sequence.batch_size[0] < 1 or sequence.batch_size[1] < 2:
            raise ValueError("Expected replay sequences with shape [batch, time] and at least two rows.")
        contact_shape = (*sequence.batch_size, self.dynamics.num_feet)
        force_shape = (*contact_shape, 3)
        if sequence["foot_contact"].shape != contact_shape or sequence["foot_contact_force"].shape != force_shape:
            raise ValueError("Replay contact and force targets must match the dynamics foot count.")
        for name in ("terminated", "truncated"):
            flags = sequence.get(name)
            if flags is None:
                continue
            if flags.dtype != torch.bool or flags.shape != sequence.batch_size:
                raise ValueError(f"Expected one boolean {name} flag per replay row.")
            if flags[:, 1:].any():
                raise ValueError("Replay sequences must stay within one episode.")

        fields = sequence.select("state", "action", "sim_ctx", "foot_contact", "foot_contact_force")
        reference = self.dynamics.action_scale
        return fields.apply(lambda value: value.detach().to(reference), device=reference.device)

    @torch.no_grad()
    def _encode_depth(self, sequence: TensorDictBase) -> torch.Tensor | None:
        if self.depth_model is None:
            return None
        depth = sequence["depth"].to(next(self.depth_model.parameters()))
        return self.depth_model.encode(depth).to(self.dynamics.action_scale)

    def _sequence_loss(self, batch: TensorDictBase, latents: torch.Tensor | None) -> dict[str, torch.Tensor]:
        dynamics = self.dynamics
        states = batch["state"]
        actions = batch["action"][:, :-1]
        contexts = batch["sim_ctx"][:, :-1]
        latent = None
        if latents is not None and isinstance(dynamics, VisionDynamics):
            latent = latents[:, 0]
            dynamics.update_latent_stats(latent, latents[:, 1:])

        prediction, predicted_latents = self._rollout(states[:, 0], actions, contexts, latent)
        targets = batch[:, 1:]
        losses = self._compute_losses(prediction, targets)
        losses.update(self._foot_metrics(prediction, targets, batch["foot_contact"][:, :-1]))
        if predicted_latents is not None and latents is not None:
            targets = latents[:, 1:]
            variance = targets.var(dim=(0, 1), correction=0).mean().clamp_min(1e-6)
            latent_loss = F.mse_loss(predicted_latents, targets) / variance
            losses["loss"] = losses["loss"] + self.latent_weight * latent_loss
            losses["latent_loss"] = latent_loss
        return losses

    def _rollout(
        self,
        state: torch.Tensor,
        actions: torch.Tensor,
        contexts: torch.Tensor,
        latent: torch.Tensor | None,
    ) -> tuple[DynamicsOutput, torch.Tensor | None]:
        dynamics = self.dynamics
        predicted_states = []
        contact_logits = []
        predicted_forces = []
        predicted_latents = []
        for step in range(actions.shape[1]):
            terrain = self.terrain_features(state) if self.terrain_features is not None else None
            if isinstance(dynamics, VisionDynamics):
                assert latent is not None
                visual_prediction = dynamics(state, actions[:, step], contexts[:, step], latent, terrain)
                latent = visual_prediction.next_latent
                predicted_latents.append(latent)
                prediction = visual_prediction
            else:
                prediction = dynamics(state, actions[:, step], contexts[:, step], terrain)
            state = prediction.next_state
            predicted_states.append(state)
            contact_logits.append(prediction.foot_contact_logits)
            predicted_forces.append(prediction.foot_contact_force)

        physical = DynamicsOutput(
            torch.stack(predicted_states, dim=1),
            torch.stack(contact_logits, dim=1),
            torch.stack(predicted_forces, dim=1),
        )
        return physical, torch.stack(predicted_latents, dim=1) if predicted_latents else None

    def _compute_losses(self, prediction: DynamicsOutput, targets: TensorDictBase) -> dict[str, torch.Tensor]:
        state_losses = self._state_losses(prediction.next_state, targets["state"])
        state_loss = sum(state_losses[name] * width for name, width in self.state_loss_widths.items())
        state_loss = state_loss / sum(self.state_loss_widths.values())
        contact_loss = F.binary_cross_entropy_with_logits(prediction.foot_contact_logits, targets["foot_contact"])
        force_loss = (
            F.smooth_l1_loss(
                prediction.foot_contact_force / self.force_scale,
                targets["foot_contact_force"] / self.force_scale,
                reduction="none",
            )
            .sum(dim=-1)
            .mean()
        )
        loss = state_loss + self.contact_weight * contact_loss + self.force_weight * force_loss
        return dict(loss=loss, state_loss=state_loss, contact_loss=contact_loss, force_loss=force_loss, **state_losses)

    @torch.no_grad()
    def _foot_metrics(
        self, prediction: DynamicsOutput, targets: TensorDictBase, previous_contact: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        contact = prediction.foot_contact_logits > 0
        actual_contact = targets["foot_contact"].bool()
        true_positive = contact & actual_contact
        touchdown = actual_contact & ~previous_contact.bool()
        sim_force = targets["foot_contact_force"]
        predicted_force = prediction.foot_contact_force
        error = predicted_force - sim_force
        return {
            "contact_accuracy": (contact == actual_contact).float().mean(),
            "contact_recall_first_step": true_positive[:, 0].sum() / actual_contact[:, 0].sum().clamp_min(1),
            "contact_recall_last_step": true_positive[:, -1].sum() / actual_contact[:, -1].sum().clamp_min(1),
            "touchdown_count": touchdown.sum(),
            "touchdown_recall": (contact & touchdown).sum() / touchdown.sum().clamp_min(1),
            "force_error_n": error.norm(dim=-1).mean(),
            "vertical_force_error_n": error[..., 2].abs().mean(),
            "sim_impact": (sim_force.norm(dim=-1) - self.impact_threshold).clamp_min(0.0).mean() / 100.0,
            "predicted_impact": (predicted_force.norm(dim=-1) - self.impact_threshold).clamp_min(0.0).mean() / 100.0,
        }

    def _state_losses(self, predicted: torch.Tensor, target: torch.Tensor) -> dict[str, torch.Tensor]:
        joints = self.dynamics.num_joints
        widths = (3, 4, joints, 3, 3, joints)
        p_pos, p_quat, p_joints, p_vel, p_angular, p_rates = predicted.split(widths, dim=-1)
        t_pos, t_quat, t_joints, t_vel, t_angular, t_rates = target.split(widths, dim=-1)
        # Rotation matrices give the same target for q and -q.
        errors = {
            "root_position_loss": F.mse_loss(p_pos, t_pos),
            "root_orientation_loss": 0.5 * F.mse_loss(matrix_from_quat(p_quat), matrix_from_quat(t_quat)),
            "joint_position_loss": F.mse_loss(p_joints, t_joints),
            "root_velocity_loss": F.mse_loss(p_vel, t_vel),
            "root_angular_velocity_loss": F.mse_loss(p_angular, t_angular),
            "joint_velocity_loss": F.mse_loss(p_rates, t_rates),
        }
        return {name: error / self._state_error_squares[name] for name, error in errors.items()}

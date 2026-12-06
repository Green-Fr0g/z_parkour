"""Differentiable Parkour rollouts for the visual policy."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from tensordict import TensorDict, TensorDictBase

from isaaclab.utils.math import quat_apply_inverse

from world_model.utils.proprio_noise import add_proprio_noise
from z_parkour.tasks.parkour.mdp.commands import (
    goal_offset_b,
    goal_resample_mask,
    sample_parkour_goal,
    velocity_command_from_goal,
)

if TYPE_CHECKING:
    from world_model.kinematics import ForwardKinematics
    from world_model.learners import DiscriminatorLearner
    from world_model.modules import DepthAutoencoder, VisionDynamics
    from world_model.utils.amp_features import AMPFeatures
    from world_model.utils.rewards import ParkourRewards
    from z_parkour.tasks.parkour.mdp.commands import ParkourGoalCommandCfg


class ParkourImaginationEnv:
    """Roll out a visual world model from one replay batch and its recorded goals."""

    def __init__(
        self,
        dynamics: VisionDynamics,
        depth_model: DepthAutoencoder,
        fk: ForwardKinematics,
        rewards: ParkourRewards,
        goal_cfg: ParkourGoalCommandCfg,
        default_joint_pos: torch.Tensor,
        default_joint_vel: torch.Tensor,
        *,
        orientation_limit: float,
        terrain_half_extent: tuple[float, float],
        candidate_goals_w: torch.Tensor,
        termination_softness: float = 0.03,
        min_root_clearance: float = 0.3,
        min_hole_clearance: float = 0.3,
        proprio_noise_bounds: torch.Tensor | None = None,
        include_critic: bool = False,
        touchdown_cutoff: float | None = None,
        amp_features: AMPFeatures | None = None,
        discriminator: DiscriminatorLearner | None = None,
        amp_frame_stride: int = 1,
        task_reward_weight: float = 0.75,
    ) -> None:
        if not math.isfinite(termination_softness) or termination_softness <= 0:
            raise ValueError("Termination softness must be finite and positive.")
        if depth_model.latent_dim != dynamics.latent_dim:
            raise ValueError("The depth encoder and visual dynamics must use the same latent width.")
        if any(not math.isfinite(value) or value < 0 for value in (min_root_clearance, min_hole_clearance)):
            raise ValueError("Terrain clearance thresholds must be finite and nonnegative.")
        if (amp_features is None) != (discriminator is None):
            raise ValueError("AMP requires both a feature projection and a discriminator.")
        if amp_frame_stride < 1 or not 0 <= task_reward_weight <= 1:
            raise ValueError("AMP needs a positive frame stride and a task reward weight in [0, 1].")
        if touchdown_cutoff is not None and (
            not 0 < touchdown_cutoff < 1 or not include_critic or dynamics.terrain_contact is None
        ):
            raise ValueError("A touchdown cutoff requires a critic, terrain contact, and a threshold in (0, 1).")
        self.dynamics = dynamics
        self.depth_model = depth_model
        self.fk = fk
        self.rewards = rewards
        self.goal_cfg = goal_cfg
        reference = dynamics.action_scale
        self.candidate_goals_w = candidate_goals_w.detach().to(reference)
        self.default_joint_pos = default_joint_pos.detach().to(reference)
        self.default_joint_vel = default_joint_vel.detach().to(reference)
        self.terrain_half_extent = reference.new_tensor(terrain_half_extent)
        self.orientation_cosine = math.cos(orientation_limit)
        self.termination_softness = termination_softness
        self.min_root_clearance = min_root_clearance
        self.min_hole_clearance = min_hole_clearance
        self._proprio_noise_bounds = proprio_noise_bounds
        self.include_critic = include_critic
        self.touchdown_cutoff = touchdown_cutoff
        self.amp_features = amp_features
        self.discriminator = discriminator
        self.amp_frame_stride = amp_frame_stride
        self.task_reward_weight = task_reward_weight
        self.amp_history_length = (
            0 if discriminator is None else ((discriminator.discriminator.num_frames - 1) * amp_frame_stride)
        )
        self._state: torch.Tensor | None = None

    @property
    def critic_input_dim(self) -> int:
        dynamics = self.dynamics
        terrain = dynamics.terrain_contact
        return (
            dynamics.state_normalizer.shape[0]
            + 3
            + dynamics.sim_context_dim
            + dynamics.num_joints
            + dynamics.latent_dim
            + dynamics.num_feet
            + (terrain.critic_feature_dim if terrain is not None else 0)
            + (self.amp_history_length * self.amp_features.observation_dim if self.amp_features is not None else 0)
        )

    @torch.no_grad()
    def reset(self, starts: TensorDictBase) -> TensorDict:
        """Initialize the rollout from a causal replay sample."""
        reference = self.dynamics.action_scale
        self._state = starts["state"].detach().to(reference)
        self._sim_ctx = starts["sim_ctx"].detach().to(reference)
        self._goal_record = starts["goal_record"].detach().to(reference, copy=True)
        self._terrain_cell = starts["terrain_cell"].to(device=reference.device)
        self._goal_elapsed_steps = (self._goal_record[:, 4] / self.dynamics.dt).round().long()
        self._actor_history = starts["actor_obs"].detach().to(reference)
        if self._proprio_noise_bounds is not None:
            self._actor_history = add_proprio_noise(self._actor_history, self._proprio_noise_bounds)
            padding = starts.get("history_padding")
            if padding is not None:
                padding = padding.to(device=reference.device)
                first = (~padding).int().argmax(dim=1)
                oldest = self._actor_history[torch.arange(len(first), device=reference.device), first]
                self._actor_history = torch.where(padding.unsqueeze(-1), oldest.unsqueeze(1), self._actor_history)
        self._action_history = starts["pre_action"].detach().to(reference)
        depth = starts["depth"].to(next(self.depth_model.parameters()))
        self._latent = self.depth_model.encode(depth).to(reference)
        self._command, _ = self._build_task_goals(self._state)
        if self.amp_features is not None:
            self._amp_history = self.amp_features(starts["state_history"].detach().to(reference))
        if self.include_critic:
            self._contact = starts["foot_contact"].detach().to(reference)
        return self._observations()

    def step(self, action: torch.Tensor) -> tuple[TensorDict, torch.Tensor, torch.Tensor]:
        """Score the transition against the current command before refreshing the goal."""
        state = self._state
        if state is None:
            raise RuntimeError("Reset the imagined rollout before taking a step.")
        prediction = self.dynamics(state, action, self._sim_ctx, self._latent)
        next_state = prediction.next_state
        _, standing = self._build_task_goals(next_state)
        bodies = self.fk.from_state(next_state)
        reward, _ = self.rewards(
            state,
            prediction,
            bodies=bodies,
            command=self._command,
            action=action,
            pre_action=self._action_history[:, -1],
            standing_requested=standing,
        )
        if self.amp_features is not None:
            assert self.discriminator is not None
            next_amp = self.amp_features.from_bodies(*bodies)
            amp_window = torch.cat((self._amp_history, next_amp.unsqueeze(1)), dim=1)
            style_reward = self.discriminator.reward(amp_window[:, :: self.amp_frame_stride])
            reward = self.task_reward_weight * reward + (1.0 - self.task_reward_weight) * style_reward
            self._amp_history = amp_window[:, 1:]
        actor_obs = self._proprioception(next_state)
        termination = self._termination(next_state, actor_obs[:, 2])
        actor_obs = add_proprio_noise(actor_obs, self._proprio_noise_bounds)
        cutoff = None
        if self.include_critic:
            contact = prediction.foot_contact_logits.sigmoid()
            cutoff = self._touchdown_cutoff(next_state, contact)
            self._contact = contact

        self._actor_history = torch.cat((self._actor_history[:, 1:], actor_obs.unsqueeze(1)), dim=1)
        self._action_history = torch.cat((self._action_history[:, 1:], action.unsqueeze(1)), dim=1)
        self._state = next_state
        self._latent = prediction.next_latent
        self._advance_goals(next_state)
        self._command, _ = self._build_task_goals(next_state)
        observations = self._observations()
        if cutoff is not None:
            observations["bootstrap_cutoff"] = cutoff
        return observations, reward, termination

    @torch.no_grad()
    def _touchdown_cutoff(self, state: torch.Tensor, contact: torch.Tensor) -> torch.Tensor | None:
        if self.touchdown_cutoff is None:
            return None
        terrain = self.dynamics.terrain_contact
        assert terrain is not None
        touchdown = contact * (1.0 - self._contact)
        unsupported = terrain.unsupported_fraction(state)
        return (touchdown * unsupported).amax(dim=-1) > self.touchdown_cutoff

    @torch.no_grad()
    def _build_task_goals(self, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        offset_b = goal_offset_b(state[:, :3], state[:, 3:7], self._goal_record[:, :2])
        return velocity_command_from_goal(offset_b, self._goal_record[:, 2], self._goal_record[:, 3], self.goal_cfg)

    @torch.no_grad()
    def _advance_goals(self, state: torch.Tensor) -> None:
        record = self._goal_record
        dt = self.dynamics.dt
        self._goal_elapsed_steps += 1
        record[:, 4] = self._goal_elapsed_steps * dt
        at_goal = (record[:, :2] - state[:, :2]).norm(dim=-1) <= self.goal_cfg.waypoint_radius
        record[:, 6] += at_goal
        rows = goal_resample_mask(record[:, 6], record[:, 5] - record[:, 4], dt, self.goal_cfg).nonzero().flatten()
        if rows.numel() == 0:
            return
        level, column = self._terrain_cell[rows].unbind(-1)
        state = state[rows]
        first = torch.zeros_like(rows, dtype=torch.bool)
        target, speed, standing, deadline = sample_parkour_goal(
            state[:, :3], state[:, 3:7], self.candidate_goals_w[level, column], first, self.goal_cfg
        )
        record[rows, :2] = target[:, :2]
        record[rows, 2] = speed.masked_fill(standing, 0.0)
        record[rows, 3] = self.goal_cfg.max_yaw_rate
        record[rows, 4] = 0.0
        record[rows, 5] = deadline
        record[rows, 6] = 0.0
        self._goal_elapsed_steps[rows] = 0

    def _proprioception(self, state: torch.Tensor) -> torch.Tensor:
        joints = self.dynamics.num_joints
        _, quat, joint_pos, _, angular_w, joint_vel = state.split((3, 4, joints, 3, 3, joints), dim=-1)
        gravity = quat_apply_inverse(quat, quat.new_tensor((0.0, 0.0, -1.0)))
        angular = quat_apply_inverse(quat, angular_w)
        biased_pos = joint_pos - self.default_joint_pos + self._sim_ctx[:, 4:]
        return torch.cat((gravity, angular, biased_pos, joint_vel - self.default_joint_vel), dim=-1)

    def _termination(self, state: torch.Tensor, gravity_z: torch.Tensor) -> torch.Tensor:
        tilt = torch.sigmoid((self.orientation_cosine + gravity_z) / self.termination_softness)
        margin = (self.terrain_half_extent - state[:, :2].abs()).amin(dim=-1)
        out_of_bounds = torch.sigmoid(-margin / 0.05)
        survival = (1.0 - tilt) * (1.0 - out_of_bounds)
        terrain = self.dynamics.terrain_contact
        if terrain is not None:
            root_clearance, hole_clearance = terrain.root_clearances(state)
            if self.min_root_clearance > 0:
                survival = survival * torch.sigmoid((root_clearance - self.min_root_clearance) / 0.02)
            if self.min_hole_clearance > 0:
                survival = survival * torch.sigmoid((hole_clearance - self.min_hole_clearance) / 0.02)
        return 1.0 - survival

    def _observations(self) -> TensorDict:
        observations = TensorDict(
            {
                "actor_obs": self._actor_history,
                "pre_action": self._action_history,
                "command": self._command,
                # Keep latent recurrence differentiable inside the dynamics.
                "latent": self._latent.detach(),
            },
            batch_size=self._command.shape[:1],
        )
        if self.include_critic:
            assert self._state is not None
            dynamics = self.dynamics
            state = dynamics.state_normalizer(dynamics.represent(self._state))
            context = (self._sim_ctx - dynamics.sim_context_midpoint) / dynamics.sim_context_scale
            features = [state, self._command, context, self._action_history[:, -1], self._latent, self._contact]
            if dynamics.terrain_contact is not None:
                features.append(dynamics.terrain_contact.critic_features(self._state))
            if self.amp_features is not None:
                features.append(self._amp_history.flatten(1))
            observations["critic"] = torch.cat(features, dim=-1)
        return observations

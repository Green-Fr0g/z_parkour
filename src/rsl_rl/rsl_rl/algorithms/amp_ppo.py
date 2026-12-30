# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""PPO with a single adversarial motion prior."""

from __future__ import annotations

import torch
import torch.nn as nn
from collections.abc import Sequence
from itertools import chain
from pathlib import Path
from tensordict import TensorDict
from typing import Any, cast

from rsl_rl.algorithms.ppo import PPO
from rsl_rl.env import VecEnv
from rsl_rl.models import Discriminator, MLPModel, MultiDiscriminator
from rsl_rl.storage import RolloutStorage
from rsl_rl.storage.amp_replay_buffer import AMPBatch, AMPData, AMPFeatureCfg, MultiAMPBatch, MultiAMPData
from rsl_rl.utils import reduce_gradients_in_buckets


class AMPPPO(PPO):
    """Train PPO with AMP reward shaping and a single motion discriminator."""

    def __init__(
        self,
        actor: MLPModel,
        critic: MLPModel,
        storage: RolloutStorage,
        amp_motion_files: str | Path,
        feature: AMPFeatureCfg,
        raw_joint_names: Sequence[str],
        raw_body_names: Sequence[str],
        amp_reward_coef: float = 0.1,
        amp_task_reward_lerp: float = 0.75,
        amp_replay_buffer_size: int = 100_000,
        amp_discr_hidden_dims: tuple[int, ...] | list[int] = (1024, 512, 256),
        amp_trunk_weight_decay: float = 1.0e-3,
        amp_head_weight_decay: float = 0.1,
        amp_num_frames: int = 2,
        amp_frame_stride: int = 1,
        amp_exclude_motion_names: tuple[str, ...] | list[str] = (),
        amp_obs_normalization: bool = True,
        amp_gradient_penalty_coef: float = 10.0,
        **ppo_cfg: Any,
    ) -> None:
        """Initialize the policy, expert data, and discriminator."""
        if not 0.0 <= amp_task_reward_lerp <= 1.0:
            raise ValueError("amp_task_reward_lerp must be in [0, 1]")
        if "amp" not in storage.observations:
            raise KeyError("AMP training requires an 'amp' observation group")

        super().__init__(actor, critic, storage, **ppo_cfg)
        self.amp_data = AMPData(
            amp_motion_files,
            feature,
            raw_joint_names,
            raw_body_names,
            amp_replay_buffer_size,
            device=self.device,
            exclude_motion_names=amp_exclude_motion_names,
            num_frames=amp_num_frames,
            frame_stride=amp_frame_stride,
        )
        raw_dim = self.amp_data.feature.raw_dim
        if storage.observations["amp"].shape[2:] != (raw_dim,):
            raise ValueError(f"Expected one raw AMP frame of width {raw_dim} per environment and step")

        self.discriminator = Discriminator(
            self.amp_data.feature.observation_dim,
            num_frames=amp_num_frames,
            hidden_dims=amp_discr_hidden_dims,
            obs_normalization=amp_obs_normalization,
        ).to(self.device)
        self.optimizer.param_groups[0]["name"] = "policy"
        self.optimizer.add_param_group(
            {
                "params": self.discriminator.trunk.parameters(),
                "weight_decay": amp_trunk_weight_decay,
                "name": "amp_trunk",
            }
        )
        self.optimizer.add_param_group(
            {"params": self.discriminator.head.parameters(), "weight_decay": amp_head_weight_decay, "name": "amp_head"}
        )
        self.amp_reward_coef = amp_reward_coef
        self.amp_task_reward_lerp = amp_task_reward_lerp
        self.amp_gradient_penalty_coef = amp_gradient_penalty_coef

    @torch.no_grad()
    def process_env_step(
        self, obs: TensorDict, rewards: torch.Tensor, dones: torch.Tensor, extras: dict[str, Any]
    ) -> dict[str, torch.Tensor]:
        """Add the AMP reward before storing the transition in PPO."""
        if self.transition.observations is None:
            raise RuntimeError("AMPPPO.act must be called before process_env_step")
        raw = self.transition.observations["amp"]
        done_mask = dones.reshape(-1).bool()
        # Use the pre-action frame for completed environments to avoid scoring a reset observation.
        next_raw = torch.where(done_mask[:, None], raw, obs["amp"])
        self.amp_data.insert(raw, done_mask)

        replay = self.amp_data.policy_buffer
        history = replay._history
        assert history is not None
        # Start one step later than the stored replay window so the last frame is post-action.
        raw_windows = torch.cat((history[:, 1 :: replay.frame_stride], next_raw.to(history).unsqueeze(1)), dim=1)
        amp_reward = self.discriminator.reward(
            self.amp_data.feature(raw_windows), coefficient=self.amp_reward_coef
        )

        task_reward = rewards.reshape(-1)
        combined_rewards = self.amp_task_reward_lerp * task_reward + (1.0 - self.amp_task_reward_lerp) * amp_reward
        step_dict = super().process_env_step(obs, combined_rewards, done_mask, extras)
        step_dict["Amp/task_reward"] = task_reward
        step_dict["Amp/style_reward"] = amp_reward
        return step_dict

    def update(self) -> tuple[dict[str, float], dict[str, float]]:
        """Update PPO and the AMP discriminator together on each mini-batch."""
        mean_value_loss = 0
        mean_surrogate_loss = 0
        mean_entropy_loss = 0
        mean_amp_loss = 0.0
        mean_grad_penalty = 0.0
        mean_policy_logit = 0.0
        mean_expert_logit = 0.0
        # RND loss
        mean_rnd_loss = 0 if self.rnd else None
        # Symmetry loss
        mean_symmetry_loss = 0 if self.symmetry else None

        num_updates = self.num_learning_epochs * self.num_mini_batches
        batch_size = self.storage.num_envs * self.storage.num_transitions_per_env
        if not 1 <= self.num_mini_batches <= batch_size or num_updates < 1:
            raise ValueError("AMP-PPO requires a positive number of epochs and nonempty mini-batches")
        amp_batches = self.amp_data.feed_forward_generator(num_updates, batch_size // self.num_mini_batches)

        # Get mini-batch generator
        if self.actor.is_recurrent or self.critic.is_recurrent:
            generator = self.storage.recurrent_mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        else:
            generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)

        # Iterate over mini-batches
        for batch, amp_batch in zip(generator, amp_batches, strict=True):
            if batch.observations is None or batch.advantages is None:
                raise ValueError("AMP-PPO minibatches require observations and advantages")
            original_batch_size = batch.observations.batch_size[0]

            # Check if we should normalize advantages per mini-batch
            if self.normalize_advantage_per_mini_batch and batch.advantages.numel() > 1:
                with torch.no_grad():
                    batch.advantages = (batch.advantages - batch.advantages.mean()) / (
                        batch.advantages.std() + 1e-8
                    )

            # Perform symmetric augmentation if enabled
            if self.symmetry:
                self.symmetry.augment_batch(batch, original_batch_size)

            # Optionally use mixed precision for the forward pass and loss computation
            with torch.amp.autocast(  # type: ignore
                device_type=torch.device(self.device).type, enabled=self.use_mixed_precision, dtype=torch.bfloat16
            ):
                # Recompute actions log prob and entropy for current batch of transitions
                # Note: We need to do this because we updated the policy with new parameters
                self.actor(
                    batch.observations,
                    masks=batch.masks,
                    hidden_state=batch.hidden_states[0],
                    stochastic_output=True,
                )
                actions_log_prob = self.actor.get_output_log_prob(batch.actions)  # type: ignore
                values = self.critic(batch.observations, masks=batch.masks, hidden_state=batch.hidden_states[1])
                # Note: We only keep the following tensors for the original samples in case of symmetry augmentation
                distribution_params = tuple(p[:original_batch_size] for p in self.actor.output_distribution_params)
                entropy = self.actor.output_entropy[:original_batch_size]

                # Compute KL divergence and adapt the learning rate
                if self.desired_kl is not None and self.schedule == "adaptive":
                    with torch.inference_mode():
                        kl = self.actor.get_kl_divergence(
                            batch.old_distribution_params, distribution_params  # type: ignore
                        )
                        kl_mean = torch.mean(kl)

                        # Reduce the KL divergence across all GPUs
                        if self.is_multi_gpu:
                            torch.distributed.all_reduce(kl_mean, op=torch.distributed.ReduceOp.SUM)
                            kl_mean /= self.gpu_world_size

                        # Update the learning rate only on the main process
                        if self.gpu_global_rank == 0:
                            if kl_mean > self.desired_kl * 2.0:
                                self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                            elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                                self.learning_rate = min(1e-2, self.learning_rate * 1.5)

                        # Update the learning rate for all GPUs
                        if self.is_multi_gpu:
                            lr_tensor = torch.tensor(self.learning_rate, device=self.device)
                            torch.distributed.broadcast(lr_tensor, src=0)
                            self.learning_rate = lr_tensor.item()

                        # Update the learning rate for all parameter groups
                        for param_group in self.optimizer.param_groups:
                            param_group["lr"] = self.learning_rate

                # Surrogate loss
                ratio = torch.exp(actions_log_prob - batch.old_actions_log_prob.squeeze(-1))  # type: ignore
                surrogate = -batch.advantages.squeeze(-1) * ratio  # type: ignore
                surrogate_clipped = -batch.advantages.squeeze(-1) * torch.clamp(  # type: ignore
                    ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
                )
                surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

                # Value function loss
                if self.use_clipped_value_loss:
                    value_clipped = batch.values + (values - batch.values).clamp(-self.clip_param, self.clip_param)
                    value_losses = (values - batch.returns).pow(2)
                    value_losses_clipped = (value_clipped - batch.returns).pow(2)
                    value_loss = torch.max(value_losses, value_losses_clipped).mean()
                else:
                    value_loss = (batch.returns - values).pow(2).mean()

                # Entropy loss
                entropy_loss = -entropy.mean()

                loss = surrogate_loss + self.value_loss_coef * value_loss + self.entropy_coef * entropy_loss

                # RND loss
                rnd_loss = None
                if self.rnd:
                    rnd_loss = self.rnd.compute_loss(batch.observations[:original_batch_size])  # type: ignore

                # Symmetry loss
                if self.symmetry:
                    symmetry_loss = self.symmetry.compute_loss(self.actor, batch, original_batch_size)
                    if self.symmetry.use_mirror_loss:
                        loss = loss + self.symmetry.mirror_loss_coeff * symmetry_loss

            # Train with real expert windows and sampled policy windows in full precision.
            amp_loss, grad_penalty, policy_logits, expert_logits = self._compute_amp_losses(amp_batch)

            # Compute the PPO and AMP gradients for the same optimizer step.
            self.optimizer.zero_grad()
            (loss + amp_loss + grad_penalty).backward()
            # Compute the gradients for RND
            if self.rnd and rnd_loss is not None:
                self.rnd.optimizer.zero_grad()
                rnd_loss.backward()

            # Collect gradients from all GPUs
            if self.is_multi_gpu:
                self.reduce_parameters()

            # Clip each model's gradients before stepping the joint optimizer.
            nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
            nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
            nn.utils.clip_grad_norm_(self.discriminator.parameters(), self.max_grad_norm)
            self.optimizer.step()
            # Apply the gradients for RND
            if self.rnd:
                self.rnd.optimizer.step()

            # Store the losses
            mean_value_loss += value_loss.item()
            mean_surrogate_loss += surrogate_loss.item()
            mean_entropy_loss += entropy_loss.item()
            mean_amp_loss += amp_loss.item()
            mean_grad_penalty += grad_penalty.item()
            mean_policy_logit += policy_logits.mean().item()
            mean_expert_logit += expert_logits.mean().item()
            # RND loss
            if mean_rnd_loss is not None and rnd_loss is not None:
                mean_rnd_loss += rnd_loss.item()
            # Symmetry loss
            if mean_symmetry_loss is not None:
                mean_symmetry_loss += symmetry_loss.item()

        # Update the normalizers
        obs = self.storage.observations.flatten(0, 1)
        self.actor.update_normalization(obs)  # type: ignore
        self.critic.update_normalization(obs)  # type: ignore
        if self.rnd:
            self.rnd.update_normalization(obs)  # type: ignore

        # Divide the losses by the number of updates
        mean_value_loss /= num_updates
        mean_surrogate_loss /= num_updates
        mean_entropy_loss /= num_updates
        if mean_rnd_loss is not None:
            mean_rnd_loss /= num_updates
        if mean_symmetry_loss is not None:
            mean_symmetry_loss /= num_updates

        # Construct the loss dictionary
        loss_dict = {
            "value": mean_value_loss,
            "surrogate": mean_surrogate_loss,
            "entropy": mean_entropy_loss,
            "amp": mean_amp_loss / num_updates,
            "amp_grad_pen": mean_grad_penalty / num_updates,
        }
        if self.rnd:
            loss_dict["rnd"] = mean_rnd_loss
        if self.symmetry:
            loss_dict["symmetry"] = mean_symmetry_loss

        # Construct the stats dictionary
        stats_dict = {
            "Optimizer/learning_rate": self.learning_rate,
            "Model/mean_policy_std": self.actor.output_std.mean().item(),
            "Amp/policy_logit": mean_policy_logit / num_updates,
            "Amp/expert_logit": mean_expert_logit / num_updates,
            "Amp/replay_size": float(self.amp_data.policy_buffer.size),
        }
        if self.rnd:
            stats_dict["Rnd/rnd_weight"] = self.rnd.weight

        # Clear the storage
        self.storage.clear()

        return loss_dict, stats_dict

    def _compute_amp_losses(
        self, amp_batch: AMPBatch
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute discriminator losses and logits for one AMP batch."""
        self.discriminator.update_normalization(torch.cat((amp_batch.policy_features, amp_batch.expert_features)))
        policy_logits = self.discriminator(amp_batch.policy_features)
        expert_logits = self.discriminator(amp_batch.expert_features)
        amp_loss = 0.5 * ((expert_logits - 1.0).square().mean() + (policy_logits + 1.0).square().mean())
        grad_penalty = self.discriminator.gradient_penalty(
            amp_batch.expert_features, coefficient=self.amp_gradient_penalty_coef
        )
        return amp_loss, grad_penalty, policy_logits, expert_logits

    def train_mode(self) -> None:
        """Switch PPO and the discriminator into training mode."""
        super().train_mode()
        self.discriminator.train()

    def eval_mode(self) -> None:
        """Switch PPO and the discriminator into evaluation mode."""
        super().eval_mode()
        self.discriminator.eval()

    def save(self) -> dict:
        """Save PPO, the joint optimizer, and the discriminator with its normalization state."""
        saved = super().save()
        saved["amp_discriminator_state_dict"] = self.discriminator.state_dict()
        return saved

    def get_default_load_cfg(self) -> dict:
        """Include AMP state when resuming an AMP-PPO checkpoint."""
        return {**super().get_default_load_cfg(), "amp": True}

    def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
        """Restore the selected PPO and AMP components."""
        if load_cfg is None:
            load_cfg = self.get_default_load_cfg()
        if load_cfg.get("optimizer") and len(loaded_dict["optimizer_state_dict"]["param_groups"]) != len(
            self.optimizer.param_groups
        ):
            raise ValueError("The checkpoint does not have the joint AMP-PPO optimizer. Load with optimizer=False.")
        load_iteration = super().load(loaded_dict, load_cfg, strict)
        if load_cfg.get("amp") and "amp_discriminator_state_dict" in loaded_dict:
            self.discriminator.load_state_dict(loaded_dict["amp_discriminator_state_dict"], strict=strict)
        return load_iteration

    def broadcast_parameters(self) -> None:
        """Synchronize the discriminator alongside the PPO models."""
        super().broadcast_parameters()
        for tensor in self.discriminator.state_dict().values():
            torch.distributed.broadcast(tensor, src=0)

    def reduce_parameters(self) -> None:
        """Average policy, value, and discriminator gradients across workers."""
        params = chain.from_iterable(group["params"] for group in self.optimizer.param_groups)
        if self.rnd:
            params = chain(params, self.rnd.parameters())
        reduce_gradients_in_buckets(params, self.gpu_world_size, self.grad_reduce_bucket_mb)

    @staticmethod
    def construct_algorithm(obs: TensorDict, env: VecEnv, cfg: dict, device: str) -> AMPPPO:
        """Resolve AMP feature and articulation options before invoking the PPO factory."""
        algorithm_cfg = dict(cfg["algorithm"])
        if not isinstance(algorithm_cfg.get("amp_motion_files"), (str, Path)):
            raise ValueError("AMPPPO requires one expert motion file or directory")
        feature_cfg = algorithm_cfg.get("feature")
        if isinstance(feature_cfg, dict):
            algorithm_cfg["feature"] = AMPFeatureCfg(**feature_cfg)
        elif not isinstance(feature_cfg, AMPFeatureCfg):
            raise ValueError("AMPPPO requires algorithm.feature as an AMPFeatureCfg or its serialized fields")

        if "raw_joint_names" not in algorithm_cfg or "raw_body_names" not in algorithm_cfg:
            scene = getattr(getattr(env, "unwrapped", env), "scene", None)
            if scene is None:
                raise ValueError("AMPPPO requires raw_joint_names and raw_body_names when the environment has no scene")
            robot = scene["robot"]
            algorithm_cfg.setdefault("raw_joint_names", tuple(robot.joint_names))
            algorithm_cfg.setdefault("raw_body_names", tuple(robot.body_names))
        ppo_cfg = {**cfg, "algorithm": algorithm_cfg}
        algorithm = PPO.construct_algorithm(obs, env, ppo_cfg, device)
        cfg["obs_groups"] = ppo_cfg["obs_groups"]
        return cast(AMPPPO, algorithm)


class MultiAMPPPO(AMPPPO):
    """Train PPO with task-conditioned motion discriminators."""

    discriminator: MultiDiscriminator

    def __init__(
        self,
        actor: MLPModel,
        critic: MLPModel,
        storage: RolloutStorage,
        amp_motion_files: Sequence[str | Path],
        feature: AMPFeatureCfg,
        raw_joint_names: Sequence[str],
        raw_body_names: Sequence[str],
        amp_label_key: str = "amp_label",
        amp_reward_coef: float = 0.1,
        amp_task_reward_lerp: float = 0.75,
        amp_replay_buffer_size: int = 100_000,
        amp_discr_hidden_dims: tuple[int, ...] | list[int] = (1024, 512, 256),
        amp_trunk_weight_decay: float = 1.0e-3,
        amp_head_weight_decay: float = 0.1,
        amp_num_frames: int = 2,
        amp_frame_stride: int = 1,
        amp_exclude_motion_names: tuple[str, ...] | list[str] = (),
        amp_obs_normalization: bool = True,
        amp_gradient_penalty_coef: float = 10.0,
        **ppo_cfg: Any,
    ) -> None:
        """Initialize policy, grouped expert data, and one discriminator per group."""
        if not 0.0 <= amp_task_reward_lerp <= 1.0:
            raise ValueError("amp_task_reward_lerp must be in [0, 1]")
        if "amp" not in storage.observations:
            raise KeyError("AMP training requires an 'amp' observation group")
        if not amp_label_key:
            raise ValueError("amp_label_key must not be empty")

        PPO.__init__(self, actor, critic, storage, **ppo_cfg)
        self.amp_data = MultiAMPData(
            amp_motion_files,
            feature,
            raw_joint_names,
            raw_body_names,
            amp_replay_buffer_size,
            device=self.device,
            exclude_motion_names=amp_exclude_motion_names,
            num_frames=amp_num_frames,
            frame_stride=amp_frame_stride,
        )
        raw_dim = self.amp_data.feature.raw_dim
        if storage.observations["amp"].shape[2:] != (raw_dim,):
            raise ValueError(f"Expected one raw AMP frame of width {raw_dim} per environment and step")
        label_shape = storage.observations.get(amp_label_key)
        if label_shape is None or label_shape.shape[2:] != (self.amp_data.num_groups,):
            raise ValueError(
                f"Expected observation group {amp_label_key!r} with width {self.amp_data.num_groups}"
            )

        self.discriminator = MultiDiscriminator(
            self.amp_data.feature.observation_dim,
            num_discriminators=self.amp_data.num_groups,
            num_frames=amp_num_frames,
            hidden_dims=amp_discr_hidden_dims,
            obs_normalization=amp_obs_normalization,
        ).to(self.device)
        self.optimizer.param_groups[0]["name"] = "policy"
        discriminators = cast(Sequence[Discriminator], self.discriminator.discriminators)
        self.optimizer.add_param_group(
            {
                "params": [parameter for model in discriminators for parameter in model.trunk.parameters()],
                "weight_decay": amp_trunk_weight_decay,
                "name": "amp_trunk",
            }
        )
        self.optimizer.add_param_group(
            {
                "params": [parameter for model in discriminators for parameter in model.head.parameters()],
                "weight_decay": amp_head_weight_decay,
                "name": "amp_head",
            }
        )
        self.amp_label_key = amp_label_key
        self.amp_reward_coef = amp_reward_coef
        self.amp_task_reward_lerp = amp_task_reward_lerp
        self.amp_gradient_penalty_coef = amp_gradient_penalty_coef

    @torch.no_grad()
    def process_env_step(
        self, obs: TensorDict, rewards: torch.Tensor, dones: torch.Tensor, extras: dict[str, Any]
    ) -> dict[str, torch.Tensor]:
        """Add group-routed AMP reward and collect labeled policy frames."""
        if self.transition.observations is None:
            raise RuntimeError("MultiAMPPPO.act must be called before process_env_step")
        raw = self.transition.observations["amp"]
        labels = self.transition.observations[self.amp_label_key]
        done_mask = dones.reshape(-1).bool()
        next_raw = torch.where(done_mask[:, None], raw, obs["amp"])
        self.amp_data.insert(raw, done_mask, labels)

        replay = self.amp_data.policy_buffer
        history = replay._history
        assert history is not None
        raw_windows = torch.cat((history[:, 1 :: replay.frame_stride], next_raw.to(history).unsqueeze(1)), dim=1)
        amp_reward = self.discriminator.reward(
            self.amp_data.feature(raw_windows), labels, coefficient=self.amp_reward_coef
        )
        task_reward = rewards.reshape(-1)
        combined_rewards = self.amp_task_reward_lerp * task_reward + (1.0 - self.amp_task_reward_lerp) * amp_reward
        step_dict = PPO.process_env_step(self, obs, combined_rewards, done_mask, extras)
        step_dict["Amp/task_reward"] = task_reward
        step_dict["Amp/style_reward"] = amp_reward
        return step_dict

    def _compute_amp_losses(
        self, amp_batch: AMPBatch
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute discriminator losses using the matching policy and expert labels."""
        if not isinstance(amp_batch, MultiAMPBatch):
            raise TypeError("MultiAMPPPO requires MultiAMPBatch from MultiAMPData")
        labels = amp_batch.one_hot
        self.discriminator.update_normalization(
            torch.cat((amp_batch.policy_features, amp_batch.expert_features)), torch.cat((labels, labels))
        )
        policy_logits = self.discriminator(amp_batch.policy_features, labels)
        expert_logits = self.discriminator(amp_batch.expert_features, labels)
        amp_loss = 0.5 * ((expert_logits - 1.0).square().mean() + (policy_logits + 1.0).square().mean())
        grad_penalty = self.discriminator.gradient_penalty(
            amp_batch.expert_features, labels, coefficient=self.amp_gradient_penalty_coef
        )
        return amp_loss, grad_penalty, policy_logits, expert_logits

    def train_mode(self) -> None:
        """Switch PPO and all motion discriminators into training mode."""
        PPO.train_mode(self)
        self.discriminator.train()

    def eval_mode(self) -> None:
        """Switch PPO and all motion discriminators into evaluation mode."""
        PPO.eval_mode(self)
        self.discriminator.eval()

    @staticmethod
    def construct_algorithm(obs: TensorDict, env: VecEnv, cfg: dict, device: str) -> MultiAMPPPO:
        """Resolve multi-motion AMP configuration before invoking the PPO factory."""
        algorithm_cfg = dict(cfg["algorithm"])
        motion_files = algorithm_cfg.get("amp_motion_files")
        if not isinstance(motion_files, Sequence) or isinstance(motion_files, (str, bytes)):
            raise ValueError("MultiAMPPPO requires amp_motion_files as a sequence of expert paths")
        feature_cfg = algorithm_cfg.get("feature")
        if isinstance(feature_cfg, dict):
            algorithm_cfg["feature"] = AMPFeatureCfg(**feature_cfg)
        elif not isinstance(feature_cfg, AMPFeatureCfg):
            raise ValueError("MultiAMPPPO requires algorithm.feature as an AMPFeatureCfg or its serialized fields")

        if "raw_joint_names" not in algorithm_cfg or "raw_body_names" not in algorithm_cfg:
            scene = getattr(getattr(env, "unwrapped", env), "scene", None)
            if scene is None:
                raise ValueError("MultiAMPPPO requires raw_joint_names and raw_body_names when the environment has no scene")
            robot = scene["robot"]
            algorithm_cfg.setdefault("raw_joint_names", tuple(robot.joint_names))
            algorithm_cfg.setdefault("raw_body_names", tuple(robot.body_names))
        ppo_cfg = {**cfg, "algorithm": algorithm_cfg}
        algorithm = PPO.construct_algorithm(obs, env, ppo_cfg, device)
        cfg["obs_groups"] = ppo_cfg["obs_groups"]
        return cast(MultiAMPPPO, algorithm)

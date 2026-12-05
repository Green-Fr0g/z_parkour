"""Train the AMP discriminator and score imagined motion."""

import math
from collections.abc import Iterator
from contextlib import contextmanager

import torch

from world_model.models import EmpiricalNormalization
from world_model.modules import Discriminator
from world_model.storage import AMPReplayBuffer, ExpertTransitions
from world_model.utils.optimizer import optimize_step


class DiscriminatorLearner:
    """Fit a least-squares classifier on aligned expert and policy motion windows."""

    def __init__(
        self,
        discriminator: Discriminator,
        *,
        learning_rate: float = 1e-3,
        gradient_penalty: float = 10.0,
        trunk_weight_decay: float = 1e-3,
        head_weight_decay: float = 0.1,
        reward_coef: float = 0.1,
    ) -> None:
        if any(not math.isfinite(value) or value < 0 for value in (gradient_penalty, reward_coef)):
            raise ValueError("Gradient penalty and reward coefficient must be finite and nonnegative.")
        self.discriminator = discriminator
        self.normalizer = EmpiricalNormalization(discriminator.observation_dim).to(discriminator.head.weight)
        self.gradient_penalty = gradient_penalty
        self.reward_coef = reward_coef
        self.optimizer = torch.optim.Adam(
            [
                {"params": discriminator.trunk.parameters(), "weight_decay": trunk_weight_decay},
                {"params": discriminator.head.parameters(), "weight_decay": head_weight_decay},
            ],
            lr=learning_rate,
        )

    def update(
        self, expert: ExpertTransitions, policy: AMPReplayBuffer, batch_size: int, num_batches: int = 1
    ) -> dict[str, torch.Tensor]:
        """Sample and train on equally sized expert and policy minibatches."""
        if batch_size < 1 or num_batches < 1:
            raise ValueError("AMP batch size and batch count must be positive.")
        expected_shape = (self.discriminator.num_frames, self.discriminator.observation_dim)
        expert_shape = (expert.num_frames, expert.observation_dim)
        policy_shape = (policy.num_frames, policy.observation_dim)
        if expert_shape != expected_shape or policy_shape != expected_shape:
            raise ValueError(f"Expected expert and policy windows with trailing shape {expected_shape}.")
        if expert.frame_stride != policy.frame_stride:
            raise ValueError("Expert and policy AMP windows must use the same frame stride.")

        self.discriminator.train()
        self.normalizer.train()
        totals: dict[str, torch.Tensor] = {}
        for _ in range(num_batches):
            expert_windows, policy_windows = self._prepare_batch(expert, policy, batch_size)
            for name, value in self._train_batch(expert_windows, policy_windows).items():
                totals[name] = totals[name] + value if name in totals else value
        return {name: total / num_batches for name, total in totals.items()}

    @torch.no_grad()
    def _prepare_batch(
        self, expert: ExpertTransitions, policy: AMPReplayBuffer, batch_size: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        parameter = self.discriminator.head.weight
        expert_windows = expert.sample(batch_size).to(parameter)
        policy_windows = policy.sample(batch_size).to(parameter)
        self.normalizer.update(torch.cat((expert_windows, policy_windows), dim=0))
        return self.normalizer(expert_windows), self.normalizer(policy_windows)

    def _compute_losses(self, expert: torch.Tensor, policy: torch.Tensor) -> dict[str, torch.Tensor]:
        expert_logits = self.discriminator(expert)
        policy_logits = self.discriminator(policy)
        classification = 0.5 * ((expert_logits - 1).square().mean() + (policy_logits + 1).square().mean())
        penalty = self.discriminator.gradient_penalty(expert, self.gradient_penalty)
        return {
            "loss": classification + penalty,
            "classification_loss": classification,
            "gradient_penalty": penalty,
            "expert_logit": expert_logits.mean(),
            "policy_logit": policy_logits.mean(),
        }

    def _train_batch(self, expert: torch.Tensor, policy: torch.Tensor) -> dict[str, torch.Tensor]:
        losses = self._compute_losses(expert, policy)
        optimize_step([self.optimizer], losses["loss"], self.discriminator.parameters())
        return {name: value.detach() for name, value in losses.items()}

    @contextmanager
    def frozen(self) -> Iterator[None]:
        """Freeze AMP parameters and statistics during a policy rollout."""
        parameters = tuple(self.discriminator.parameters())
        requires_grad = tuple(p.requires_grad for p in parameters)
        discriminator_training = self.discriminator.training
        normalizer_training = self.normalizer.training
        self.discriminator.eval().requires_grad_(False)
        self.normalizer.eval()
        try:
            yield
        finally:
            self.discriminator.train(discriminator_training)
            self.normalizer.train(normalizer_training)
            for parameter, trainable in zip(parameters, requires_grad, strict=True):
                parameter.requires_grad_(trainable)

    def reward(self, windows: torch.Tensor) -> torch.Tensor:
        """Score motion windows with input gradients enabled."""
        windows = windows.to(self.discriminator.head.weight)
        logits = self.discriminator(self.normalizer(windows)).squeeze(-1)
        return self.reward_coef * (1.0 - 0.25 * (logits - 1.0).square()).clamp_min(0.0)

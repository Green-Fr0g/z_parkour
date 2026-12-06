"""Optimize the visual actor through differentiable world-model rollouts."""

import math
from typing import Protocol

import torch
from tensordict import TensorDict, TensorDictBase
from torch import nn
from torch.nn import functional as F

from world_model.modules import VisionVelocityActor
from world_model.utils.optimizer import build_optimizers, optimize_step


class ImaginationEnv(Protocol):
    """Differentiable rollout contract for the policy learner.

    Observations supply actor_obs, pre_action, command, and latent. A critic
    also reads the critic observation. An optional bootstrap_cutoff flag on
    the successor replaces the remaining actor return with that state's value.
    A step returns per-env reward and termination probability for the transition.
    """

    def reset(self, starts: TensorDictBase) -> TensorDictBase: ...

    def step(self, action: torch.Tensor) -> tuple[TensorDictBase, torch.Tensor, torch.Tensor]: ...


class PolicyLearner:
    """Optimize imagined return with an optional GAE value critic.

    The default discount is 1.0 for pure BPTT and 0.99 with a critic.
    """

    def __init__(
        self,
        actor: VisionVelocityActor,
        env: ImaginationEnv,
        horizon: int,
        *,
        critic: nn.Module | None = None,
        learning_rate: float = 2e-4,
        critic_learning_rate: float = 2e-4,
        gamma: float | None = None,
        gae_lambda: float = 0.95,
        max_grad_norm: float = 1.0,
    ) -> None:
        if gamma is None:
            gamma = 1.0 if critic is None else 0.99
        if horizon < 1 or not 0 <= gamma <= 1 or not 0 <= gae_lambda <= 1:
            raise ValueError("Expected a positive horizon and discounts in [0, 1].")
        if not math.isfinite(max_grad_norm) or max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be finite and positive.")
        self.actor = actor
        self.env = env
        self.horizon = horizon
        self.critic = critic
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.max_grad_norm = max_grad_norm
        self.actor_optimizers = build_optimizers([actor], learning_rate, next(actor.parameters()).device)
        self.critic_optimizers = (
            build_optimizers([critic], critic_learning_rate, next(critic.parameters()).device)
            if critic is not None
            else []
        )

    def update(self, starts: TensorDictBase) -> dict[str, torch.Tensor]:
        """Start from a batch of replay states and take one policy optimizer step."""
        if starts.ndim != 1 or starts.batch_size[0] == 0:
            raise ValueError("Expected a nonempty batch of imagined rollout starts.")
        self.actor.train()
        if self.critic is not None:
            self.critic.train()
        return self._train_batch(starts)

    def _train_batch(self, starts: TensorDictBase) -> dict[str, torch.Tensor]:
        critic_parameters = () if self.critic is None else tuple(self.critic.parameters())
        trainable = tuple(parameter.requires_grad for parameter in critic_parameters)
        if self.critic is not None:
            self.critic.eval().requires_grad_(False)
        try:
            total_return, rollout, last_observations, survival = self._collect_model_rollout(starts)
            bootstrap = self._bootstrap(last_observations, survival)
        finally:
            if self.critic is not None:
                self.critic.train()
                for parameter, requires_grad in zip(critic_parameters, trainable, strict=True):
                    parameter.requires_grad_(requires_grad)
        if bootstrap is not None:
            total_return = total_return + self.gamma**self.horizon * survival * bootstrap

        actor_loss = -total_return.mean()
        grad_norm = self._update_actor(actor_loss)
        metrics = {"actor_loss": actor_loss.detach(), "actor_grad_norm": grad_norm.detach()}
        if bootstrap is not None:
            trajectory = torch.stack(rollout)
            metrics["critic_loss"] = self._fit_critic(trajectory, bootstrap.detach())
            metrics["touchdown_cutoff_fraction"] = trajectory["bootstrap_cutoff"].float().mean()
        return metrics

    def _collect_model_rollout(
        self, starts: TensorDictBase
    ) -> tuple[torch.Tensor, list[TensorDict], TensorDictBase, torch.Tensor]:
        """Accumulate live returns and record detached critic training data."""
        observations = self.env.reset(starts.detach())
        parameter = next(self.actor.parameters())
        survival = parameter.new_ones(starts.batch_size)
        total_return = torch.zeros_like(survival)
        rollout = []
        for step in range(self.horizon):
            critic_input = observations["critic"].detach().clone() if self.critic is not None else None
            action = self.actor(
                observations["actor_obs"], observations["pre_action"], observations["command"], observations["latent"]
            )
            next_observations, reward, termination = self.env.step(action)
            if reward.shape != starts.batch_size or termination.shape != starts.batch_size:
                raise ValueError("Expected one reward and termination probability per rollout.")
            continuation = 1.0 - termination.to(reward)
            total_return = total_return + self.gamma**step * survival * reward
            survival = survival * continuation
            if critic_input is not None:
                cutoff = next_observations.get("bootstrap_cutoff")
                if cutoff is None:
                    cutoff = torch.zeros_like(termination, dtype=torch.bool)
                elif cutoff.dtype != torch.bool or cutoff.shape != starts.batch_size:
                    raise ValueError("Expected one boolean bootstrap cutoff flag per rollout.")
                elif step + 1 < self.horizon:
                    value = self._bootstrap(next_observations, survival)
                    assert value is not None
                    total_return = total_return + self.gamma ** (step + 1) * survival * value.masked_fill(~cutoff, 0)
                    survival = survival.masked_fill(cutoff, 0)
                rollout.append(
                    TensorDict(
                        {
                            "critic": critic_input,
                            "reward": reward.detach().clone(),
                            "continuation": continuation.detach(),
                            "bootstrap_cutoff": cutoff,
                        },
                        batch_size=starts.batch_size,
                    )
                )
            observations = next_observations
        return total_return, rollout, observations, survival

    def _bootstrap(self, observations: TensorDictBase, survival: torch.Tensor) -> torch.Tensor | None:
        """Evaluate the final state for bootstrapping."""
        if self.critic is None:
            return None
        return self.critic(observations["critic"]).reshape_as(survival)

    def _update_actor(self, loss: torch.Tensor) -> torch.Tensor:
        grad_norm = optimize_step(self.actor_optimizers, loss, self.actor.parameters(), self.max_grad_norm)
        assert grad_norm is not None
        return grad_norm

    def _fit_critic(self, rollout: TensorDictBase, bootstrap: torch.Tensor) -> torch.Tensor:
        assert self.critic is not None
        values = self.critic(rollout["critic"]).reshape(rollout.batch_size)
        targets = self._value_targets(values.detach(), bootstrap, rollout["reward"], rollout["continuation"])
        loss = F.mse_loss(values, targets)
        optimize_step(self.critic_optimizers, loss, self.critic.parameters(), self.max_grad_norm)
        return loss.detach()

    def _value_targets(
        self,
        values: torch.Tensor,
        next_value: torch.Tensor,
        rewards: torch.Tensor,
        continuations: torch.Tensor,
    ) -> torch.Tensor:
        targets = torch.empty_like(values)
        advantage = torch.zeros_like(next_value)
        for step in reversed(range(self.horizon)):
            discount = self.gamma * continuations[step]
            delta = rewards[step] + discount * next_value - values[step]
            advantage = delta + discount * self.gae_lambda * advantage
            targets[step] = values[step] + advantage
            next_value = values[step]
        return targets

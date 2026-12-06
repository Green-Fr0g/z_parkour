"""Regression coverage for touchdown bootstrapping."""

import torch
from tensordict import TensorDict
from torch import nn

from world_model.learners import PolicyLearner


def test_unsupported_touchdown_bootstraps_only_the_affected_rollout():
    class Actor(nn.Module):
        def __init__(self):
            super().__init__()
            self.actions = nn.Parameter(torch.tensor([1.0, 3.0]))

        def forward(self, observation, pre_action, command, latent):
            return self.actions[observation].unsqueeze(-1)

    class Imagination:
        def reset(self, starts):
            self.step_index = 0
            return self._observations(torch.zeros(2, 1))

        def _observations(self, value_input):
            return TensorDict(
                actor_obs=torch.full((2,), self.step_index, dtype=torch.long),
                pre_action=value_input,
                command=value_input,
                latent=value_input,
                critic=value_input,
                bootstrap_cutoff=torch.tensor([self.step_index == 1, False]),
                batch_size=[2],
            )

        def step(self, action):
            self.step_index += 1
            first_termination = 0.25 if self.step_index == 1 else 0.0
            return self._observations(action), action.squeeze(-1), action.new_tensor([first_termination, 0])

    actor = Actor()
    critic = nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        critic.weight.fill_(2)
    learner = PolicyLearner(actor, Imagination(), 2, critic=critic, gamma=0.5, max_grad_norm=100)
    metrics = learner.update(TensorDict({}, batch_size=[2]))
    # First sample switches to V(s1), second retains reward[1] and V(s2).
    torch.testing.assert_close(metrics["actor_loss"], torch.tensor(-(1.75 + 4.0) / 2))
    torch.testing.assert_close(actor.actions.grad, torch.tensor([-1.375, -0.5]))
    torch.testing.assert_close(metrics["touchdown_cutoff_fraction"], torch.tensor(0.25))
    assert metrics["critic_loss"].isfinite()

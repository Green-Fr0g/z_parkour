"""Visual policy construction and history handling for collection and playback."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import nn

from world_model.modules import DepthAutoencoder, VisionVelocityActor

if TYPE_CHECKING:
    from z_parkour.tasks.parkour.rl_cfg import ParkourRunnerCfg


def build_vision_policy(cfg: ParkourRunnerCfg, task) -> tuple[VisionVelocityActor, DepthAutoencoder]:
    """Build the actor and depth codec from the task's actual observation sizes."""
    reference = task.action_manager.action
    num_actions = reference.shape[-1]
    observations = task.observation_manager
    depth_index = observations.active_terms["vision"].index("depth")
    image_shape = observations.group_obs_term_dim["vision"][depth_index][-2:]
    actor = VisionVelocityActor(
        6 + 2 * num_actions,
        num_actions,
        cfg.history_length,
        latent_dim=cfg.depth.latent_dim,
        hidden_dims=cfg.policy.hidden_dims,
        num_experts=cfg.policy.num_experts,
    ).to(reference)
    depth = DepthAutoencoder(cfg.depth.history_length, tuple(image_shape), cfg.depth.latent_dim).to(reference)
    return actor, depth


def advance_history(
    history: torch.Tensor | None, frame: torch.Tensor, length: int, done: torch.Tensor | None
) -> torch.Tensor:
    """Append the newest frame, filling reset environments with their first frame."""
    first = frame.unsqueeze(1)
    if history is None:
        return first.clone().expand(-1, length, *frame.shape[1:])
    assert done is not None
    updated = torch.cat((history[:, 1:], first), dim=1)
    reset = done.reshape(-1, *([1] * frame.ndim))
    return torch.where(reset, first, updated)


class VisionPolicy(nn.Module):
    """Deploy a trained actor directly on chronological histories and a depth stack."""

    def __init__(self, actor: VisionVelocityActor, depth_model: DepthAutoencoder) -> None:
        super().__init__()
        self.actor = actor
        self.encoder = depth_model.encoder

    def forward(
        self, actor_obs: torch.Tensor, pre_action: torch.Tensor, command: torch.Tensor, depth: torch.Tensor
    ) -> torch.Tensor:
        return self.actor(actor_obs, pre_action, command, self.encoder(depth))

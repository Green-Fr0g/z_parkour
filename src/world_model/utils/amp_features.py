"""Convert each frame of robot state to SuperAMP link features."""

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.utils.math import matrix_from_quat, quat_apply

if TYPE_CHECKING:
    from world_model.kinematics import ForwardKinematics


def body_amp_features(
    pos: torch.Tensor,
    quat: torch.Tensor,
    linear: torch.Tensor,
    angular: torch.Tensor,
    anchor: int,
    indices: Sequence[int],
) -> torch.Tensor:
    """Project world-frame link poses and velocities to one feature vector per frame."""
    rotations = matrix_from_quat(quat)
    world_to_anchor = rotations[..., anchor, :, :].mT.unsqueeze(-3)
    body_rot = rotations[..., indices, :, :]
    offset = pos[..., indices, :] - pos[..., anchor, :].unsqueeze(-2)
    relative_pos = (world_to_anchor @ offset.unsqueeze(-1)).squeeze(-1)
    relative_rot = (world_to_anchor @ body_rot)[..., :2]
    body_lin = (body_rot.mT @ linear[..., indices, :].unsqueeze(-1)).squeeze(-1)
    body_ang = (body_rot.mT @ angular[..., indices, :].unsqueeze(-1)).squeeze(-1)
    return torch.cat(
        (relative_pos.flatten(-2), relative_rot.flatten(-3), body_lin.flatten(-2), body_ang.flatten(-2)), -1
    )


class AMPFeatures:
    """Project generalized-coordinate robot states with arbitrary leading batch dimensions."""

    def __init__(self, fk: "ForwardKinematics", anchor_name: str, body_names: Sequence[str]):
        self.fk = fk
        self.anchor_name = anchor_name
        self.body_names = tuple(body_names)
        if not self.body_names or len(set(self.body_names)) != len(self.body_names):
            raise ValueError("AMP requires a nonempty ordered list of distinct bodies.")
        self.anchor = fk.body_names.index(anchor_name)
        self.indices = [fk.body_names.index(name) for name in self.body_names]
        self.observation_dim = 15 * len(self.indices)

    def __call__(self, state: torch.Tensor) -> torch.Tensor:
        return self.from_bodies(*self.fk.from_state(state))

    def from_bodies(
        self, pos: torch.Tensor, quat: torch.Tensor, linear: torch.Tensor, angular: torch.Tensor
    ) -> torch.Tensor:
        return body_amp_features(pos, quat, linear, angular, self.anchor, self.indices)

    def from_prediction(self, aux: torch.Tensor, rep: torch.Tensor) -> torch.Tensor:
        """Restore each predicted GenCoord frame before projecting its link features."""
        _, _, linear, angular, angles, rates = rep.split((1, 3, 3, 3, self.fk.num_joints, self.fk.num_joints), -1)
        quat = aux[..., 3:]
        state = torch.cat((aux, angles, quat_apply(quat, linear), quat_apply(quat, angular), rates), -1)
        return self(state)

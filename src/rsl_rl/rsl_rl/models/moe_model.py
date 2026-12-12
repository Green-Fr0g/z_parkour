# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


from __future__ import annotations

from tensordict import TensorDict

from rsl_rl.models.mlp_model import MLPModel
from rsl_rl.modules import MoE


class MoEModel(MLPModel):
    """Mixture-of-experts model with the same interface as :class:`MLPModel`."""

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        obs_set: str,
        output_dim: int,
        hidden_dims: tuple[int, ...] | list[int] = (256, 128, 128),
        activation: str = "elu",
        obs_normalization: bool = False,
        distribution_cfg: dict | None = None,
        num_experts: int = 3,
        top_k: int | None = None,
    ) -> None:
        """Initialize the mixture-of-experts model.

        Args:
            obs: Observation dictionary.
            obs_groups: Dictionary mapping observation sets to lists of observation groups.
            obs_set: Observation set to use for this model, such as ``"actor"`` or ``"critic"``.
            output_dim: Dimension of the output.
            hidden_dims: Hidden dimensions of each expert MLP.
            activation: Activation function used by each expert MLP.
            obs_normalization: Whether to normalize observations before processing them.
            distribution_cfg: Configuration dictionary for the output distribution.
            num_experts: Number of MLP experts.
            top_k: Number of experts used for each input. Defaults to ``num_experts``.
        """
        super().__init__(
            obs,
            obs_groups,
            obs_set,
            output_dim,
            hidden_dims,
            activation,
            obs_normalization,
            distribution_cfg,
        )

        moe_output_dim = self.distribution.input_dim if self.distribution is not None else output_dim
        self.mlp = MoE(
            self._get_latent_dim(),
            moe_output_dim,
            hidden_dims,
            num_experts=num_experts,
            top_k=top_k,
            activation=activation,
        )

        # Initialize distribution-specific output weights in each expert.
        if self.distribution is not None:
            for expert in self.mlp.experts:
                self.distribution.init_mlp_weights(expert)

# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


from __future__ import annotations

from tensordict import TensorDict

from rsl_rl.models.mlp_model import MLPModel


class MoEModel(MLPModel):
    """Mixture-of-experts model for 1D observation groups.

    Observation selection, normalization, distribution handling, and model export are inherited from
    :class:`~rsl_rl.models.mlp_model.MLPModel`. The MLP head is configured as a top-k mixture of experts.
    """

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        obs_set: str,
        output_dim: int,
        hidden_dims: tuple[int, ...] | list[int] = (256, 256, 256),
        activation: str = "elu",
        obs_normalization: bool = False,
        distribution_cfg: dict | None = None,
        num_experts: int = 4,
        top_k: int | None = 2,
    ) -> None:
        """Initialize the mixture-of-experts model.

        Args:
            obs: Observation dictionary.
            obs_groups: Dictionary mapping observation sets to lists of observation groups.
            obs_set: Observation set to use for this model (e.g., ``"actor"`` or ``"critic"``).
            output_dim: Dimension of the output.
            hidden_dims: Hidden dimensions of each expert.
            activation: Activation function of the experts.
            obs_normalization: Whether to normalize observations before the experts.
            distribution_cfg: Configuration dictionary for the output distribution.
            num_experts: Number of independently parameterized experts.
            top_k: Number of experts selected for each input. ``None`` selects all experts.
        """
        super().__init__(
            obs,
            obs_groups,
            obs_set,
            output_dim,
            hidden_dims=hidden_dims,
            activation=activation,
            obs_normalization=obs_normalization,
            network_cfg={
                "class_name": "rsl_rl.modules.MixtureOfExperts",
                "hidden_dims": hidden_dims,
                "num_experts": num_experts,
                "top_k": top_k,
                "activation": activation,
            },
            distribution_cfg=distribution_cfg,
        )

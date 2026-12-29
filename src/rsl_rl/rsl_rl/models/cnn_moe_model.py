# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


from __future__ import annotations

from typing import Any

import torch.nn as nn
from tensordict import TensorDict

from rsl_rl.models.cnn_model import CNNModel


class CNNMoEModel(CNNModel):
    """CNN and mixture-of-experts model for image and vector observations.

    CNN encoders process 2D observation groups. Their latent features are combined with optional 1D observation
    groups and passed to a top-k mixture-of-experts head. Observation handling, distributions, and export follow
    :class:`~rsl_rl.models.cnn_model.CNNModel`.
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
        cnn_cfg: dict[str, dict] | dict[str, Any] | None = None,
        cnns: nn.ModuleDict | dict[str, nn.Module] | None = None,
        num_experts: int = 4,
        top_k: int | None = 2,
    ) -> None:
        """Initialize the CNN mixture-of-experts model.

        Args:
            obs: Observation dictionary.
            obs_groups: Dictionary mapping observation sets to lists of observation groups.
            obs_set: Observation set to use for this model (e.g., ``"actor"`` or ``"critic"``).
            output_dim: Dimension of the output.
            hidden_dims: Hidden dimensions of each expert.
            activation: Activation function of the CNN and experts.
            obs_normalization: Whether to normalize 1D observations before the experts.
            distribution_cfg: Configuration dictionary for the output distribution.
            cnn_cfg: Configuration of the CNN encoder(s).
            cnns: CNN modules to use, e.g., for sharing encoders between actor and critic.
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
            cnn_cfg=cnn_cfg,
            cnns=cnns,
        )

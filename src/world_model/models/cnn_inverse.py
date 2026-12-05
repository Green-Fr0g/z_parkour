"""Convolutional decoder for reconstructing images from latent vectors."""

import math
from collections.abc import Sequence

from torch import nn

from .utils import resolve_nn_activation


class CNNInverse(nn.Sequential):
    """Decode a batch of latent vectors into images of shape (C, H, W)."""

    def __init__(
        self,
        latent_dim: int,
        output_dim: tuple[int, int],
        output_channels: int,
        hidden_channels: Sequence[int] = (32, 16),
        activation: str = "elu",
        last_activation: str | None = None,
        *,
        seed_activation: str | None = None,
    ) -> None:
        if len(output_dim) != 2 or min(output_dim) < 1 or not hidden_channels:
            raise ValueError("Expected positive output height and width and at least one hidden channel stage.")
        # For a stride-two transpose convolution, each axis grows from n to 2n-1 or 2n.
        sizes = [output_dim]
        for _ in hidden_channels:
            h, w = sizes[-1]
            sizes.append(((h + 1) // 2, (w + 1) // 2))
        sizes.reverse()
        seed_shape = (hidden_channels[0], *sizes[0])
        layers: list[nn.Module] = [nn.Linear(latent_dim, math.prod(seed_shape))]
        if seed_activation is not None:
            layers.append(resolve_nn_activation(seed_activation))
        layers.append(nn.Unflatten(1, seed_shape))
        channels = (*hidden_channels, output_channels)
        for i, (src, dst) in enumerate(zip(channels[:-1], channels[1:], strict=True)):
            padding = tuple(target - (2 * start - 1) for start, target in zip(sizes[i], sizes[i + 1], strict=True))
            layers.append(nn.ConvTranspose2d(src, dst, 3, stride=2, padding=1, output_padding=padding))
            if i + 1 < len(hidden_channels):
                layers.append(resolve_nn_activation(activation))
        if last_activation is not None:
            layers.append(resolve_nn_activation(last_activation))
        super().__init__(*layers)

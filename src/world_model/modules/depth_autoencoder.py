"""Encode and reconstruct chronological stacks of Parkour depth frames."""

import torch
from torch import nn

from world_model.models import CNN, CNNInverse


class DepthAutoencoder(nn.Module):
    """Map depth stacks (..., frames, height, width) in [0, 1] to visual latents."""

    def __init__(
        self,
        depth_frames: int = 8,
        image_shape: tuple[int, int] = (18, 36),
        latent_dim: int = 128,
    ) -> None:
        super().__init__()
        if depth_frames < 1 or latent_dim < 1:
            raise ValueError("Expected a positive depth frame count and latent width.")
        if len(image_shape) != 2 or min(image_shape) < 4:
            raise ValueError("The two stride-two convolutions require an image height and width of at least 4.")
        self.depth_shape = (depth_frames, *image_shape)
        self.latent_dim = latent_dim
        self.encoder = CNN(
            image_shape, depth_frames, (16, 32), kernel_size=3, stride=2, padding="zeros", linear_output_dim=latent_dim
        )
        self.decoder = CNNInverse(
            latent_dim, image_shape, depth_frames, last_activation="sigmoid", seed_activation="elu"
        )

    def encode(self, depth: torch.Tensor) -> torch.Tensor:
        """Encode every stack independently, preserving leading batch and time dimensions."""
        if depth.shape[-3:] != self.depth_shape:
            raise ValueError(f"Expected depth stacks with trailing shape {self.depth_shape}.")
        latent = self.encoder(depth.reshape(-1, *self.depth_shape))
        return latent.reshape(*depth.shape[:-3], self.latent_dim)

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        """Return a reconstructed depth stack for each visual latent."""
        if latent.shape[-1:] != (self.latent_dim,):
            raise ValueError(f"Expected visual latents with width {self.latent_dim}.")
        depth = self.decoder(latent.reshape(-1, self.latent_dim))
        return depth.reshape(*latent.shape[:-1], *self.depth_shape)

    def forward(self, depth: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(depth))

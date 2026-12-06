"""Train the depth autoencoder on paired replay stacks."""

import torch
from tensordict import TensorDictBase

from world_model.modules import DepthAutoencoder
from world_model.utils.optimizer import build_optimizers, optimize_step


class DepthLearner:
    """Reconstruct clean depth stacks from the corresponding noisy observations."""

    def __init__(
        self, autoencoder: DepthAutoencoder, learning_rate: float = 2e-4, *, consistency_weight: float = 0.1
    ) -> None:
        self.autoencoder = autoencoder
        self.consistency_weight = consistency_weight
        self.optimizers = build_optimizers([autoencoder], learning_rate, next(autoencoder.parameters()).device)

    def update(self, batch: TensorDictBase) -> dict[str, torch.Tensor]:
        """Update the encoder and decoder using aligned depth and clean_depth."""
        self.autoencoder.train()
        reconstruction_loss, consistency_loss = self._compute_losses(batch)
        loss = reconstruction_loss + self.consistency_weight * consistency_loss
        optimize_step(self.optimizers, loss, self.autoencoder.parameters())
        return {
            "reconstruction_loss": reconstruction_loss.detach(),
            "latent_consistency_loss": consistency_loss.detach(),
        }

    def _compute_losses(self, batch: TensorDictBase) -> tuple[torch.Tensor, torch.Tensor]:
        noisy, clean = batch["depth"], batch["clean_depth"]
        if noisy.shape != clean.shape or not noisy.numel():
            raise ValueError("Expected matching nonempty noisy and clean depth stacks.")
        padding = batch.get("vision_padding")
        if padding is not None and (padding.dtype != torch.bool or padding.shape != noisy.shape[:-2]):
            raise ValueError("Expected one boolean padding flag per depth frame.")

        parameter = next(self.autoencoder.parameters())
        clean = clean.detach().to(parameter)
        noisy_latent = self.autoencoder.encode(noisy.detach().to(parameter))
        clean_latent = self.autoencoder.encode(clean)
        consistency_loss = (clean_latent - noisy_latent).square().sum(dim=-1).mean()
        reconstruction = self.autoencoder.decode(noisy_latent)
        frame_error = (reconstruction - clean).abs().mean(dim=(-2, -1))
        if padding is None:
            return frame_error.mean(), consistency_loss
        padding = padding.to(frame_error.device)
        reconstruction_loss = frame_error.masked_fill(padding, 0).sum() / (~padding).sum().clamp_min(1)
        return reconstruction_loss, consistency_loss

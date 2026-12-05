"""Train the depth autoencoder on paired replay stacks."""

import torch
from tensordict import TensorDictBase

from world_model.modules import DepthAutoencoder
from world_model.utils.optimizer import build_optimizers, optimize_step


class DepthLearner:
    """Reconstruct clean depth stacks from the corresponding noisy observations."""

    def __init__(self, autoencoder: DepthAutoencoder, learning_rate: float = 2e-4) -> None:
        self.autoencoder = autoencoder
        self.optimizers = build_optimizers([autoencoder], learning_rate, next(autoencoder.parameters()).device)

    def update(self, batch: TensorDictBase) -> dict[str, torch.Tensor]:
        """Update the encoder and decoder using aligned depth and clean_depth."""
        self.autoencoder.train()
        loss = self._reconstruction_loss(batch)
        optimize_step(self.optimizers, loss, self.autoencoder.parameters())
        return {"reconstruction_loss": loss.detach()}

    def _reconstruction_loss(self, batch: TensorDictBase) -> torch.Tensor:
        noisy, clean = batch["depth"], batch["clean_depth"]
        if noisy.shape != clean.shape or not noisy.numel():
            raise ValueError("Expected matching nonempty noisy and clean depth stacks.")
        padding = batch.get("vision_padding")
        if padding is not None and (padding.dtype != torch.bool or padding.shape != noisy.shape[:-2]):
            raise ValueError("Expected one boolean padding flag per depth frame.")

        parameter = next(self.autoencoder.parameters())
        reconstruction = self.autoencoder(noisy.detach().to(parameter))
        frame_error = (reconstruction - clean.detach().to(reconstruction)).abs().mean(dim=(-2, -1))
        if padding is None:
            return frame_error.mean()
        padding = padding.to(frame_error.device)
        return frame_error.masked_fill(padding, 0).sum() / (~padding).sum().clamp_min(1)

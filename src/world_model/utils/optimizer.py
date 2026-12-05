"""SuperMimic-style optimizer construction and gradient updates."""

from collections.abc import Iterable, Sequence

import torch
from torch import nn


def build_optimizers(
    modules: Sequence[nn.Module],
    learning_rate: float,
    device: torch.device | str,
    betas: tuple[float, float] = (0.9, 0.999),
) -> list[torch.optim.Optimizer]:
    """Use Muon for intermediate linear weights and Adam for the remaining parameters."""
    parameters = dict.fromkeys(parameter for module in modules for parameter in module.parameters())
    muon_parameters: set[nn.Parameter] = set()
    for module in modules:
        for sequential in module.modules():
            if isinstance(sequential, nn.Sequential):
                linear_layers = [layer for layer in sequential if isinstance(layer, nn.Linear)]
                muon_parameters.update(layer.weight for layer in linear_layers[1:-1])

    adam_weights = [parameter for parameter in parameters if parameter not in muon_parameters]
    muon_weights = [parameter for parameter in parameters if parameter in muon_parameters]
    device = torch.device(device)
    if device.type == "cuda":
        adam = torch.optim.Adam(
            adam_weights, lr=torch.tensor(learning_rate, device=device), betas=betas, fused=True, capturable=True
        )
    else:
        adam = torch.optim.Adam(adam_weights, lr=learning_rate, betas=betas)
    optimizers: list[torch.optim.Optimizer] = [adam]
    if muon_weights:
        optimizers.append(torch.optim.Muon(muon_weights, lr=learning_rate, adjust_lr_fn="match_rms_adamw"))
    return optimizers


def optimize_step(
    optimizers: Sequence[torch.optim.Optimizer],
    loss: torch.Tensor,
    parameters: Iterable[torch.Tensor] | None = None,
    max_grad_norm: float | None = None,
    grad_clip_value: float = 0.0,
) -> torch.Tensor | None:
    """Zero gradients, backpropagate to the supplied parameters, clip, and step."""
    if parameters is not None:
        parameters = tuple(parameter for parameter in parameters if parameter.requires_grad)
    for optimizer in optimizers:
        optimizer.zero_grad(set_to_none=True)
    loss.backward(inputs=parameters)

    grad_norm = None
    if parameters is not None and max_grad_norm is not None:
        grad_norm = nn.utils.clip_grad_norm_(parameters, max_grad_norm)
        if grad_clip_value > 0:
            nn.utils.clip_grad_value_(parameters, grad_clip_value)
    for optimizer in optimizers:
        optimizer.step()
    return grad_norm

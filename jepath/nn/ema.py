"""Exponential moving average of a network's weights (NWM, RAE-NWM)."""

from __future__ import annotations

import copy

import torch
from torch import nn


def make_ema(model: nn.Module) -> nn.Module:
    """A frozen copy of ``model`` (eval mode, no gradient) to hold its moving average."""
    ema = copy.deepcopy(model)
    ema.requires_grad_(False)
    return ema.eval()


@torch.no_grad()
def update_ema(ema: nn.Module, model: nn.Module, decay: float = 0.9999) -> None:
    """``ema <- decay * ema + (1 - decay) * model`` for every parameter, frozen ones included.

    Buffers are not averaged. ``decay=0`` copies the weights.
    """
    ema_params = dict(ema.named_parameters())
    for name, param in model.named_parameters():
        ema_params[name].mul_(decay).add_(param.data, alpha=1 - decay)

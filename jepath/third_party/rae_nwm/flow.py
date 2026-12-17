# Derived from the transport code of the RAE repository (https://github.com/bytetriper/RAE,
# src/stage2/transport/{transport,path,integrators}.py, MIT licence, Copyright (c) 2025 Boyang
# Zheng), itself from SiT (https://github.com/willisma/SiT, MIT licence, Copyright (c) Meta
# Platforms, Inc. and affiliates), as used by 20robo/raenwm (MIT licence, Copyright (c) 2026
# Zhang Mingkun).
#
# Modified by the JEPath authors: only the configuration RAE-NWM trains and samples with is kept
# (velocity prediction, linear path, uniform time with a shift, unweighted loss, deterministic
# Euler sampler), written as two functions. The Euler sampler replaces the call to
# torchdiffeq.odeint(method="euler") and reproduces it bit for bit (see euler_sample).
"""Flow matching of RAE-NWM: the training loss and the fixed-grid Euler sampler.

Time runs from data (``t = 0``) to noise (``t = 1``): ``x_t = (1 - t) x_data + t x_noise`` and the
model predicts the velocity ``x_noise - x_data``. Times are drawn uniformly in ``[0, 0.999)`` and
warped towards the noise end by the shift ``s``: ``t <- s t / (1 + (s - 1) t)``.
"""

from __future__ import annotations

import math
from typing import Any, Callable

import torch
from torch import Tensor

#: Upper end of the training and sampling time interval (``1 - 1 / 1000``).
T_MAX = 1 - 1 / 1000

VelocityModel = Callable[..., Tensor]


def time_shift(dims: int, base: int = 4096) -> float:
    """Shift of the time distribution for a latent of ``dims`` values: ``sqrt(dims / base)``.

    6.9282 for the 768 x 16 x 16 latent of RAE-NWM.
    """
    return math.sqrt(dims / float(base))


def shift_time(t: Tensor, shift: float) -> Tensor:
    """Warp ``t`` in [0, 1] towards 1 (noise): ``shift * t / (1 + (shift - 1) * t)``."""
    return shift * t / (1 + (shift - 1) * t)


def flow_matching_loss(
    model: VelocityModel, x1: Tensor, shift: float, model_kwargs: dict[str, Any]
) -> Tensor:
    """Per-sample velocity regression loss ``(N,)`` for the data latents ``x1`` ``(N, ...)``.

    Random numbers, in this order: the noise ``x0 = randn_like(x1)`` (on ``x1``'s device), then
    the times ``t ~ U[0, 0.999)`` from torch's CPU generator.
    """
    x0 = torch.randn_like(x1)
    t = torch.rand((x1.shape[0],)) * T_MAX
    t = shift_time(t.to(x1), shift)
    t_x = t.view(t.shape[0], *([1] * (x1.dim() - 1)))
    xt = (1 - t_x) * x1 + t_x * x0
    ut = x0 - x1  # the original computes -1 * x1 + 1 * x0: the same float, bit for bit
    pred = model(xt, t, **model_kwargs)
    return ((pred - ut) ** 2).mean(dim=list(range(1, x1.dim())))


def euler_grid(num_points: int, shift: float) -> Tensor:
    """The ``num_points`` sampling times, from ``1`` (noise) down to ``shift_time(0.001)``.

    Float32 on the CPU, in the original's operation order.
    """
    t = 1 - torch.linspace(0, T_MAX, num_points)
    return shift_time(t, shift)


@torch.no_grad()
def euler_sample(
    model: VelocityModel, noise: Tensor, grid: Tensor, model_kwargs: dict[str, Any]
) -> Tensor:
    """Integrate ``dx/dt = model(x, t)`` from ``noise`` at ``grid[0]`` to ``grid[-1]``.

    ``len(grid) - 1`` Euler steps; the model is called at ``grid[0] .. grid[-2]`` and never at
    the last point. The state stays in the dtype of ``noise`` (float32) while the model output
    may be bfloat16 under autocast.

    Args:
        model: velocity model ``model(x, t, **model_kwargs)`` with ``t`` of shape ``(N,)``.
        noise: ``(N, ...)`` starting point.
        grid: decreasing times, as returned by :func:`euler_grid`.

    Returns:
        the state at ``grid[-1]``, same shape and dtype as ``noise``.
    """
    grid = grid.to(noise.device)
    x = noise
    for i in range(len(grid) - 1):
        t = torch.ones(x.shape[0], device=x.device) * grid[i]
        velocity = model(x, t, **model_kwargs)
        # The step is a 0-dim float32 tensor, which torch casts to the velocity's dtype: under
        # autocast the increment is computed in bfloat16, then added to the float32 state. This
        # is what torchdiffeq's Euler step does; a Python-float step would round differently.
        x = x + (grid[i + 1] - grid[i]) * velocity
    return x

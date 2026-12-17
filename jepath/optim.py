"""Optimisation helpers shared by the training scripts.

Three small pieces: the learning-rate schedule as a pure function of the optimizer step
(:func:`lr_factor`), the optimizer of a method (:func:`build_optimizer`) and the function that
writes the scheduled learning rate into it (:func:`set_lr`). There is no scheduler object, so
nothing has to be saved or restored when a run is resumed: the step alone fixes the learning rate.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Optional, Sequence, Union

import torch
from torch import nn

NamedParameters = Iterable[tuple[str, nn.Parameter]]
ParameterGroups = Sequence[Mapping[str, Any]]


def lr_factor(
    step: int,
    *,
    warmup_steps: int,
    decay_start_step: int,
    decay_steps: int,
    final_factor: float,
) -> float:
    """Multiplier of the base learning rate for the update ``step -> step + 1``.

    ``step`` counts the optimizer updates already done. The factor rises linearly from 0 to 1
    over ``warmup_steps`` updates (so the very first update runs at learning rate 0; Adam's
    moments still move), stays at 1, then falls linearly from the update after
    ``decay_start_step`` to ``final_factor`` over ``decay_steps`` updates and stays there.
    """
    # Both branches keep the operation order of the schedulers the paper models were trained
    # with, so that `base_lr * lr_factor(step)` reproduces their learning rate bit for bit.
    if step < warmup_steps:
        return step / warmup_steps
    if step > decay_start_step:
        done = step - decay_start_step
        return final_factor + max((1.0 - final_factor) * (decay_steps - done) / decay_steps, 0)
    return 1.0


def schedule_factor(step: int, schedule: Optional[Mapping[str, Any]]) -> float:
    """:func:`lr_factor` for a ``schedule:`` configuration block; 1 when there is no schedule."""
    if not schedule:
        return 1.0
    return lr_factor(
        step,
        warmup_steps=int(schedule["warmup_steps"]),
        decay_start_step=int(schedule["decay_start_step"]),
        decay_steps=int(schedule["decay_steps"]),
        final_factor=float(schedule["final_factor"]),
    )


def build_optimizer(
    params: Union[NamedParameters, ParameterGroups], cfg: Mapping[str, Any]
) -> torch.optim.AdamW:
    """AdamW with the hyper-parameters of an ``optim:`` configuration block.

    Args:
        params: either ``(name, parameter)`` pairs, in which case every parameter with
            ``requires_grad`` goes into ONE group, in the given order, with weight decay on all
            of them (biases and normalisation gains included), or a list of parameter groups
            ``{"params": [...], "lr": ..., "weight_decay": ...}`` chosen by the method; a
            hyper-parameter a group does not set takes the block's value.
        cfg: mapping with ``lr``, ``betas``, ``eps`` and ``weight_decay`` (and optionally
            ``optimizer: adamw``).
    """
    if cfg.get("optimizer", "adamw") != "adamw":
        raise ValueError(f"only AdamW is implemented, got optimizer={cfg['optimizer']!r}")
    params = list(params)
    if params and isinstance(params[0], Mapping):
        groups: list[Any] = [dict(group) for group in params]
    else:
        groups = [parameter for _, parameter in params if parameter.requires_grad]
    if not groups:
        raise ValueError("build_optimizer received no trainable parameter")
    beta1, beta2 = cfg["betas"]
    # `foreach` and `fused` stay at torch's defaults: the fused kernel rounds differently from
    # the implementation the paper models were trained with.
    return torch.optim.AdamW(
        groups,
        lr=float(cfg["lr"]),
        betas=(float(beta1), float(beta2)),
        eps=float(cfg["eps"]),
        weight_decay=float(cfg["weight_decay"]),
    )


def base_learning_rates(optimizers: Sequence[torch.optim.Optimizer]) -> list[list[float]]:
    """Learning rate of every parameter group, read once right after the optimizers are built."""
    return [[float(group["lr"]) for group in optimizer.param_groups] for optimizer in optimizers]


def set_lr(
    optimizers: Sequence[torch.optim.Optimizer],
    base_lrs: Sequence[Sequence[float]],
    factor: float,
) -> None:
    """Write ``base_lr * factor`` into every parameter group.

    ``base_lrs[i][j]`` is the learning rate group ``j`` of optimizer ``i`` was built with
    (:func:`base_learning_rates`). It is passed in, never read back from the group, so a learning
    rate restored with an optimizer state cannot become the base of the schedule.
    """
    for optimizer, group_lrs in zip(optimizers, base_lrs, strict=True):
        for group, base_lr in zip(optimizer.param_groups, group_lrs, strict=True):
            group["lr"] = base_lr * factor

"""Learning-rate schedule and optimizer construction (``jepath/optim.py``)."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from jepath.optim import base_learning_rates, build_optimizer, lr_factor, schedule_factor, set_lr

#: The JEPath / JEPA-WM schedule: 250 warmup steps from 0, constant to 102,825, then a linear decay
#: to 1% over 15,000 steps.
PAPER = dict(
    warmup_steps=250,
    decay_start_step=102825,
    decay_steps=15000,
    final_factor=0.01,
)
OPTIM = {"lr": 5e-4, "betas": [0.9, 0.95], "eps": 1e-8, "weight_decay": 0.05}


@pytest.mark.parametrize(
    "step, lr",
    [
        (0, 0.0),
        (9, 1.8e-5),
        (249, 4.98e-4),
        (250, 5e-4),
        (102825, 5e-4),
        (102826, 4.99967e-4),
        (110325, 2.525e-4),
        (116991, 3.2522e-5),
        (116992, 3.2489e-5),  # the learning rate stored in the paper checkpoints
        (117824, 5.033e-6),
        (117825, 5e-6),
        (200000, 5e-6),
    ],
)
def test_paper_schedule_anchors(step: int, lr: float) -> None:
    assert 5e-4 * lr_factor(step, **PAPER) == pytest.approx(lr, rel=1e-4, abs=1e-12)


def test_first_update_runs_at_zero_and_warmup_is_linear() -> None:
    assert lr_factor(0, **PAPER) == 0.0
    assert [lr_factor(s, **PAPER) for s in (50, 125, 200)] == [0.2, 0.5, 0.8]


def test_decay_from_the_first_update_without_warmup() -> None:
    """The RAE-NWM schedule: no warmup, linear decay from step 0 to 1% at step 117,000."""
    sched = dict(warmup_steps=0, decay_start_step=0, decay_steps=117000, final_factor=0.01)
    assert lr_factor(0, **sched) == 1.0
    assert lr_factor(58500, **sched) == pytest.approx(0.505, rel=1e-12)
    assert lr_factor(117000, **sched) == lr_factor(10**7, **sched) == pytest.approx(0.01)


def test_schedule_factor_reads_a_config_block() -> None:
    block = dict(PAPER)
    assert all(schedule_factor(s, block) == lr_factor(s, **PAPER) for s in range(0, 120000, 997))
    assert schedule_factor(123, None) == 1.0  # a method without schedule (DINO-WM, TS, NWM)


def _named(model: nn.Module) -> list[tuple[str, nn.Parameter]]:
    return list(model.named_parameters())


def test_build_optimizer_one_group_over_trainable_parameters_in_order() -> None:
    model = nn.Sequential(nn.Linear(3, 4), nn.LayerNorm(4), nn.Linear(4, 2))
    model[0].requires_grad_(False)
    opt = build_optimizer(_named(model), OPTIM)
    assert isinstance(opt, torch.optim.AdamW) and len(opt.param_groups) == 1
    group = opt.param_groups[0]
    expected = [p for p in model.parameters() if p.requires_grad]
    assert len(group["params"]) == 4 and all(a is b for a, b in zip(group["params"], expected))
    assert group["lr"] == 5e-4 and group["betas"] == (0.9, 0.95) and group["eps"] == 1e-8
    assert group["weight_decay"] == 0.05  # decay on biases and LayerNorm gains too
    assert group["foreach"] is None and group["fused"] is None and group["amsgrad"] is False


def test_build_optimizer_with_method_groups() -> None:
    a, b = nn.Linear(2, 2), nn.Linear(2, 2)
    groups = [
        {"params": list(a.parameters()), "lr": 1e-5, "weight_decay": 0.0},
        {"params": list(b.parameters())},
    ]
    opt = build_optimizer(groups, dict(OPTIM, weight_decay=0.01))
    assert [g["lr"] for g in opt.param_groups] == [1e-5, 5e-4]
    assert [g["weight_decay"] for g in opt.param_groups] == [0.0, 0.01]


def test_build_optimizer_refusals() -> None:
    model = nn.Linear(2, 2)
    with pytest.raises(ValueError, match="AdamW"):
        build_optimizer(_named(model), dict(OPTIM, optimizer="sgd"))
    model.requires_grad_(False)
    with pytest.raises(ValueError, match="no trainable"):
        build_optimizer(_named(model), OPTIM)


def test_set_lr_uses_the_build_time_base_not_a_restored_state() -> None:
    a, b = nn.Linear(2, 2), nn.Linear(2, 2)
    opt = build_optimizer(
        [{"params": list(a.parameters()), "lr": 1e-5}, {"params": list(b.parameters())}], OPTIM
    )
    base = base_learning_rates([opt])
    assert base == [[1e-5, 5e-4]]
    state = opt.state_dict()
    for group in state["param_groups"]:
        group["lr"] = 123.0  # what a resume file could carry
    opt.load_state_dict(state)
    set_lr([opt], base, lr_factor(9, **PAPER))
    assert [g["lr"] for g in opt.param_groups] == [1e-5 * (9 / 250), 5e-4 * (9 / 250)]
    with pytest.raises(ValueError):
        set_lr([opt], [[1e-5]], 1.0)  # one base per group, strictly

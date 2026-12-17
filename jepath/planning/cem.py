# Derived from the planner of facebookresearch/jepa-wms
# (https://github.com/facebookresearch/jepa-wms, evals/simu_env_planning/planning/planning),
# whose files carry the notice:
#     Copyright (c) Facebook, Inc. and its affiliates.
#     All rights reserved.
#     This source code is licensed under the license found in the
#     LICENSE file in the root directory of this source tree.
# That licence is CC BY-NC 4.0 (https://creativecommons.org/licenses/by-nc/4.0/).
# Changes: the sampling distribution is a categorical over discrete actions (one per planning
# step) instead of a Gaussian, the greedy sequence is always one of the candidates, and the
# sequence returned is the best one sampled over all iterations.
"""Cross-entropy method over sequences of discrete actions.

The planner keeps one categorical distribution per planning step. At every iteration it samples
candidate sequences, scores them with a cost function, keeps the cheapest ones (the elites) and
refits each categorical on the elites' action counts. The sequence it returns is the cheapest
candidate seen over all iterations.

Random numbers: one ``torch.multinomial`` call per iteration, on the planner's device and from
torch's global generator, and nothing else. Reseeding torch therefore reproduces a plan exactly
on the same device type (the CUDA and CPU generators give different streams).
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Any, Callable, Mapping, Optional, Union

import torch
from torch import Tensor

#: A cost function: candidate actions ``(S, H)`` int64 on the planner's device -> cost ``(S,)``.
CostFn = Callable[[Tensor], Tensor]


@dataclass(frozen=True)
class CEMConfig:
    """Settings of the planner (defaults: the paper's protocol).

    Attributes:
        num_samples: candidate sequences per iteration, the greedy one included.
        num_elites: candidates kept to refit the distribution.
        iterations: sample / score / refit rounds per plan.
        horizon: actions per candidate sequence.
        temperature: divides the logits before sampling (above 1 flattens the distribution).
        smoothing: pseudo-count added to every action when the distribution is refitted.
    """

    num_samples: int = 150
    num_elites: int = 30
    iterations: int = 5
    horizon: int = 10
    temperature: float = 2.0
    smoothing: float = 1.0

    def __post_init__(self) -> None:
        if self.horizon < 1 or self.iterations < 1:
            raise ValueError("horizon and iterations must be at least 1")
        if not 1 <= self.num_elites <= self.num_samples:
            raise ValueError(
                f"num_elites must be in [1, num_samples], got {self.num_elites} "
                f"with num_samples={self.num_samples}"
            )
        if not self.temperature > 0 or not self.smoothing >= 0:
            raise ValueError("temperature must be positive and smoothing non-negative")

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any]) -> "CEMConfig":
        """Build from a mapping; unknown keys are refused, missing ones take the defaults."""
        unknown = set(cfg) - {f.name for f in fields(cls)}
        if unknown:
            raise KeyError(f"unknown CEM settings {sorted(unknown)}")
        values = {}
        for name, value in cfg.items():
            number = float(value)
            if name in _COUNTS:
                if not number.is_integer():
                    raise ValueError(f"CEM setting {name} must be an integer, got {value!r}")
                values[name] = int(number)
            else:
                values[name] = number
        return cls(**values)


#: The integer settings of :class:`CEMConfig`.
_COUNTS = frozenset({"num_samples", "num_elites", "iterations", "horizon"})


@dataclass
class CEMResult:
    """Outcome of one plan.

    Attributes:
        actions: ``(H,)`` int64 on the CPU, the cheapest sequence sampled over all iterations.
        cost: its cost.
        trace: one entry per iteration: ``iteration``, ``min_cost``, ``elite_mean``,
            ``elite_std`` (sample standard deviation of the elites' costs) and ``best_so_far``.
    """

    actions: Tensor
    cost: float
    trace: list[dict[str, float]] = field(default_factory=list)


class DiscreteCEM:
    """Cross-entropy planner over ``horizon`` discrete actions out of ``num_actions``.

    Args:
        cfg: planner settings.
        num_actions: size of the action table.
        device: where the distribution lives and the candidates are drawn (the cost function
            receives them there).
    """

    def __init__(self, cfg: CEMConfig, num_actions: int, device: Union[torch.device, str]) -> None:
        if num_actions < 1:
            raise ValueError(f"num_actions must be at least 1, got {num_actions}")
        self.cfg = cfg
        self.num_actions = int(num_actions)
        self.device = torch.device(device)

    @torch.no_grad()
    def plan(self, cost_fn: CostFn) -> CEMResult:
        """Search for the action sequence that minimises ``cost_fn``.

        Every plan starts from uniform distributions; nothing is carried over from the last one.
        """
        cfg = self.cfg
        horizon, samples, n_act = cfg.horizon, cfg.num_samples, self.num_actions
        logits = torch.zeros(horizon, n_act, device=self.device)
        greedy: Optional[Tensor] = None  # most likely action per step after the last refit
        best_cost = float("inf")
        best_actions: Optional[Tensor] = None
        trace: list[dict[str, float]] = []

        for iteration in range(cfg.iterations):
            probs = torch.softmax(logits / cfg.temperature, dim=-1)
            # ONE draw for all candidates, rows ordered (step, candidate): the layout of this
            # single call fixes how the random stream is consumed, hence every sampled action.
            rows = probs.unsqueeze(1).expand(-1, samples, -1).reshape(-1, n_act)
            actions = torch.multinomial(rows, num_samples=1).reshape(horizon, samples)
            # Candidate 0 is the greedy sequence (all-idle at the first iteration, when the
            # distribution is uniform), so the refitted mode is always scored.
            actions[:, 0] = greedy if greedy is not None else logits.argmax(dim=-1)

            cost = cost_fn(actions.t().contiguous())
            if cost.shape != (samples,):
                raise ValueError(
                    f"cost function returned {tuple(cost.shape)}, expected ({samples},)"
                )
            elite_idx = torch.topk(-cost, cfg.num_elites, dim=0).indices
            elite_cost = cost[elite_idx]
            elite_actions = actions[:, elite_idx]  # (H, E)

            # Strict comparison of python floats: on a tie the earlier iteration is kept.
            if elite_cost[0].item() < best_cost:
                best_cost = elite_cost[0].item()
                best_actions = actions[:, elite_idx[0]].clone()
            trace.append(
                {
                    "iteration": iteration,
                    "min_cost": cost.min().item(),
                    "elite_mean": elite_cost.mean().item(),
                    "elite_std": elite_cost.std().item() if cfg.num_elites > 1 else 0.0,
                    "best_so_far": best_cost,
                }
            )

            # Refit: smoothed frequency of each action among the elites, per step.
            counts = torch.zeros_like(logits)
            counts.scatter_add_(1, elite_actions, torch.ones_like(elite_actions, dtype=torch.float))
            logits = torch.log(
                (counts + cfg.smoothing) / (cfg.num_elites + cfg.smoothing * n_act + 1e-8)
            )
            greedy = logits.argmax(dim=-1)

        if best_actions is None:  # every cost was NaN: fall back to the refitted mode
            best_actions = logits.argmax(dim=-1)
        return CEMResult(actions=best_actions.cpu(), cost=best_cost, trace=trace)

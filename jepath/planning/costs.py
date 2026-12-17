# Derived from the planning objectives of facebookresearch/jepa-wms
# (https://github.com/facebookresearch/jepa-wms, evals/simu_env_planning/planning/planning),
# whose files carry the notice:
#     Copyright (c) Facebook, Inc. and its affiliates.
#     All rights reserved.
#     This source code is licensed under the license found in the
#     LICENSE file in the root directory of this source tree.
# That licence is CC BY-NC 4.0 (https://creativecommons.org/licenses/by-nc/4.0/).
# Changes: the objectives are three functions of a rollout and a goal, combined by named
# weights. The image + pose-embedding sum follows the planning objective of DINO-WM
# (https://github.com/gaoyuezhou/dino_wm, MIT licence, Copyright (c) 2025 gaoyuezhou).
"""Planning costs: how far the end of an imagined rollout is from the goal.

Three terms exist, each ``(S,)`` for ``S`` candidate action sequences and each read on the LAST
imagined frame:

* ``image``: mean squared error between the predicted and the goal latents, averaged over every
  token and channel the model predicts per frame;
* ``position``: Euclidean distance, in world units, between the imagined position and the goal
  position;
* ``proprio``: mean squared error between the model's own pose embedding of the imagined frame
  and its embedding of the goal pose, averaged over channels.

The terms are raw (not normalised): an image error is a mean over thousands of elements while
the position term is a distance in world units, so their weights are not comparable across
terms. The paper's settings are ``position=1`` for JEPath, ``image=1`` for DINO-WM, TS, NWM and
RAE-NWM, ``image=1, proprio=1`` for DINO-WM_prop and JEPA-WM_prop, and ``image=1-w,
position=w`` for the cost-mix figure.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from typing import Any, Callable, Mapping

import torch
from torch import Tensor

from jepath.methods.base import Goal, Rollout

#: Rollout stream each cost term reads.
TERM_STREAMS = {"image": "latents", "position": "poses", "proprio": "proprio"}


@dataclass(frozen=True)
class CostWeights:
    """Weight of each cost term; a term with weight 0 is neither computed nor rolled out.

    With a single non-zero weight the cost is that raw term (the weight is not applied: the
    planner only ranks candidates). With two, the cost is their weighted sum. The position and
    proprio terms are the spatial term of two different model families and cannot be combined.
    """

    image: float = 0.0
    position: float = 0.0
    proprio: float = 0.0

    def __post_init__(self) -> None:
        for f in fields(self):
            value = getattr(self, f.name)
            if not (math.isfinite(value) and value >= 0.0):
                raise ValueError(f"cost weight {f.name} must be a finite number >= 0, got {value}")
        if not self.active:
            raise ValueError("nothing to optimise: every cost weight is 0")
        if self.position > 0.0 and self.proprio > 0.0:
            raise ValueError(
                "the position term (a decoded pose) and the proprio term (a pose embedding) "
                "belong to different model families; set one of them to 0"
            )

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any]) -> "CostWeights":
        """Build from a mapping such as ``{"image": 1.0, "proprio": 1.0}``."""
        unknown = set(cfg) - {f.name for f in fields(cls)}
        if unknown:
            raise KeyError(
                f"unknown cost terms {sorted(unknown)}; expected image, position, proprio"
            )
        return cls(**{name: float(value) for name, value in cfg.items()})

    @property
    def active(self) -> tuple[str, ...]:
        """Names of the terms with a non-zero weight, in the order they are summed."""
        return tuple(f.name for f in fields(self) if getattr(self, f.name) > 0.0)

    @property
    def streams(self) -> frozenset[str]:
        """Rollout streams the active terms read."""
        return frozenset(TERM_STREAMS[name] for name in self.active)


def image_cost(rollout: Rollout, goal: Goal) -> Tensor:
    """Latent mean squared error of the last imagined frame, ``(S,)``.

    ``rollout.latents`` is ``(S, 1 + H, N, D)`` and ``goal.latents`` ``(1, N, D)``.
    """
    # The mean is reduced over ALL 1 + H frames and indexed afterwards: on CUDA the summation
    # order depends on the number of outputs, and reducing the last frame alone changes the
    # result by an ulp for some token counts, enough to flip a tie between candidates.
    return (goal.latents[:, None] - rollout.latents).pow(2).mean(dim=(2, 3))[:, -1]


def position_cost(rollout: Rollout, goal: Goal) -> Tensor:
    """Distance of the last imagined position to the goal position in world units, ``(S,)``.

    ``rollout.poses`` is ``(S, 1 + H, 3)``; only ``(x, y)`` of the last pose is read.
    """
    xy = rollout.poses[:, -1, :2]
    goal_xy = torch.tensor(goal.pose[:2], dtype=torch.float32, device=xy.device).view(1, 2)
    return (goal_xy - xy).pow(2).sum(dim=-1).sqrt()


def proprio_cost(rollout: Rollout, goal: Goal) -> Tensor:
    """Pose-embedding mean squared error of the last imagined frame, ``(S,)``.

    ``rollout.proprio`` is ``(S, 1 + H, P)`` and ``goal.proprio`` ``(1, 1, P)``.
    """
    # Same reduce-then-index form as the image term.
    return (goal.proprio[:, None] - rollout.proprio[:, :, None]).pow(2).mean(dim=(2, 3))[:, -1]


def cost_terms(
    weights: CostWeights,
    rollout: Rollout,
    goal: Goal,
    image_fn: Callable[[Rollout, Goal], Tensor] = image_cost,
) -> dict[str, Tensor]:
    """Raw value ``(S,)`` of every active term, in summation order.

    ``image_fn`` is the image term to use; pass a model's own ``image_cost`` when it defines one
    (a model that imagines pixels compares images, not latents).
    """
    term_fns = {"image": image_fn, "position": position_cost, "proprio": proprio_cost}
    terms = {}
    for name in weights.active:
        if getattr(rollout, TERM_STREAMS[name]) is None:
            raise ValueError(f"the {name} cost needs the rollout's {TERM_STREAMS[name]!r} stream")
        terms[name] = term_fns[name](rollout, goal)
    return terms


def total_cost(
    weights: CostWeights,
    rollout: Rollout,
    goal: Goal,
    image_fn: Callable[[Rollout, Goal], Tensor] = image_cost,
) -> Tensor:
    """Planning cost ``(S,)`` of ``S`` rollouts: the weighted sum of the active terms."""
    return combine(weights, cost_terms(weights, rollout, goal, image_fn))


def combine(weights: CostWeights, terms: Mapping[str, Tensor]) -> Tensor:
    """Weighted sum of raw terms; a single term is returned as is (see :class:`CostWeights`)."""
    names = weights.active
    if len(names) == 1:
        return terms[names[0]]
    first, second = names
    return getattr(weights, first) * terms[first] + getattr(weights, second) * terms[second]

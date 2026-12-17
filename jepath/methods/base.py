"""Interfaces shared by every method.

Two families exist. A :class:`WorldModel` predicts what a sequence of actions leads to and is
used by a planner; a :class:`Policy` maps an observation and a goal to an action. Each model of
the paper is one file of this package that subclasses one of the two.

Conventions used everywhere:

* a pose is ``(x, y, yaw)``: world units and degrees counter-clockwise from +x;
* an action is an integer index into the environment's action table;
* ``frames[t]`` is the observation the agent sees at step ``t``, ``actions[t]`` the action executed
  FROM ``frames[t]`` and ``poses[t]`` the pose OF ``frames[t]``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, ClassVar, Mapping, Optional

import numpy as np
import torch
from torch import Tensor, nn

from jepath.data.spec import DataSpec


@dataclass
class Context:
    """What the agent knows when it has to decide (built by the runner at every decision).

    Attributes:
        frames: ``(K, H, W, 3)`` uint8, oldest first; ``frames[-1]`` is the current observation.
        actions: ``(K - 1,)`` int64; ``actions[t]`` led from ``frames[t]`` to ``frames[t + 1]``.
        poses: ``(K, 3)`` float32 pose of each frame, or ``None`` when the method reads no pose.
        anchor: pose the planner is told for ``frames[-1]`` (the true pose, or the
            noisy one of the pose-noise option). It seeds the integration of predicted
            motions; a model that takes no pose input must not feed it to its network.
    """

    frames: np.ndarray
    actions: np.ndarray
    poses: Optional[np.ndarray] = None
    anchor: Optional[tuple[float, float, float]] = None


@dataclass
class Rollout:
    """What ``S`` candidate action sequences of length ``H`` lead to.

    Index 0 along the time axis is the LAST CONTEXT frame, indices ``1..H`` are the imagined ones.
    A stream the model cannot provide, or that was not asked for, is ``None``.

    Attributes:
        latents: ``(S, 1 + H, N, D)`` every token the model predicts per frame.
        poses: ``(S, 1 + H, 3)`` imagined poses in world units, ``poses[:, 0]`` being the anchor.
        proprio: ``(S, 1 + H, P)`` the model's own pose embedding of each frame.
    """

    latents: Optional[Tensor] = None
    poses: Optional[Tensor] = None
    proprio: Optional[Tensor] = None


@dataclass
class Goal:
    """The goal of an episode in the representations the planning cost compares against.

    Attributes:
        pose: goal ``(x, y, yaw)`` from the pairs file.
        latents: ``(1, N, D)`` encoding of the goal observation (image cost), or ``None``.
        proprio: ``(1, 1, P)`` the model's embedding of the goal pose (proprio cost), or ``None``.
    """

    pose: tuple[float, float, float]
    latents: Optional[Tensor] = None
    proprio: Optional[Tensor] = None


class _Method(nn.Module):
    """Behaviour common to world models and policies: configuration and checkpoints."""

    #: Registry name of the method (the ``method:`` key of its yaml).
    name: ClassVar[str] = ""
    #: Attribute names of frozen pretrained sub-modules. They are rebuilt from their public
    #: weights and never stored in a checkpoint.
    frozen_modules: ClassVar[tuple[str, ...]] = ()

    def __init__(self, cfg: Mapping[str, Any], stats: Optional[Mapping[str, Any]] = None) -> None:
        super().__init__()
        self.cfg = cfg
        self.stats = dict(stats) if stats is not None else {}

    def training_state(self) -> dict[str, Tensor]:
        """Every tensor of the state dict but the frozen pretrained sub-modules' (CPU copies)."""
        prefixes = tuple(f"{name}." for name in self.frozen_modules)
        state = self.state_dict()
        return {k: v.detach().cpu() for k, v in state.items() if not k.startswith(prefixes)}

    def load_training_state(self, state: Mapping[str, Tensor]) -> None:
        """Load :meth:`training_state` strictly: no missing and no unexpected trained tensor."""
        prefixes = tuple(f"{name}." for name in self.frozen_modules)
        missing, unexpected = self.load_state_dict(state, strict=False)
        missing = [k for k in missing if not k.startswith(prefixes)]
        if missing or unexpected:
            raise RuntimeError(
                f"{type(self).__name__}: the stored tensors do not match the model "
                f"(missing {missing[:5]}, unexpected {list(unexpected)[:5]})"
            )

    def checkpoint_state(self) -> dict[str, Tensor]:
        """Tensors a release checkpoint stores: :meth:`training_state` (NWM keeps fewer)."""
        return self.training_state()

    def load_checkpoint_state(self, state: Mapping[str, Tensor]) -> None:
        """Load :meth:`checkpoint_state`."""
        self.load_training_state(state)

    def checkpoint_stats(self) -> dict[str, Any]:
        """Dataset statistics this model depends on at inference; stored inside the checkpoint."""
        return dict(self.stats)


class WorldModel(_Method):
    """A model that imagines the outcome of action sequences.

    Training half: :attr:`data`, :meth:`training_step`, :meth:`configure_optimizers`,
    :meth:`on_after_optimizer_step`. Planning half: :attr:`context_frames`,
    :attr:`needs_context_poses`, :attr:`provides`, :meth:`encode_context`, :meth:`rollout`,
    :meth:`encode_goal`, :meth:`image_cost`.
    """

    #: Number of past frames ``K`` the planner feeds.
    context_frames: int = 4
    #: Whether the model takes the pose of each context frame as an input.
    needs_context_poses: bool = False
    #: Rollout streams the model can return: a subset of ``latents``, ``poses``, ``proprio``.
    provides: frozenset[str] = frozenset()
    #: Applied in the data workers to every training and validation clip, for the inputs a
    #: method must compute on the CPU (DINO-WM's pose features); ``None`` for most methods.
    sample_fn: Optional[Callable[[dict[str, Any]], dict[str, Any]]] = None

    # ------------------------------------------------------------------ training
    @property
    def data(self) -> DataSpec:
        """Data requirements of the method (the ``data:`` block of its yaml)."""
        return DataSpec.from_config(self.cfg["data"])

    def training_step(self, batch: Mapping[str, Tensor]) -> tuple[Tensor, dict[str, Tensor]]:
        """Loss of one batch and detached scalars to log (also the validation loss)."""
        raise NotImplementedError

    def configure_optimizers(self, cfg: Mapping[str, Any]) -> list[torch.optim.Optimizer]:
        """Optimizers of the method. Default: one optimizer over the trainable parameters."""
        from jepath.optim import build_optimizer

        return [build_optimizer(self.named_parameters(), cfg["optim"])]

    def on_after_optimizer_step(self) -> None:
        """Called after every optimizer step (weight averaging, for instance)."""

    # ------------------------------------------------------------------ planning
    def encode_context(self, ctx: Context) -> Any:
        """Encode the context once per decision; the result is passed back to :meth:`rollout`."""
        raise NotImplementedError

    def rollout(self, state: Any, actions: Tensor, want: frozenset[str]) -> Rollout:
        """Imagine ``actions`` ``(S, H)`` int64 from ``state``; return the streams in ``want``.

        All candidates of a planner iteration arrive in one call, in the planner's order.
        """
        raise NotImplementedError

    def encode_goal(
        self, frame: Optional[np.ndarray], pose: tuple[float, float, float], want: frozenset[str]
    ) -> Goal:
        """Goal representations for the streams in ``want``. ``frame`` is the observation at the
        goal pose ``(H, W, 3)`` uint8, or ``None`` when no image term is asked for."""
        raise NotImplementedError

    def image_cost(self, rollout: Rollout, goal: Goal) -> Tensor:
        """Image term of the planning cost, ``(S,)``. Default: token-wise mean squared error."""
        from jepath.planning.costs import image_cost

        return image_cost(rollout, goal)


class Policy(_Method):
    """A goal-conditioned policy: the current frame, the agent pose and the goal give an action."""

    def losses(self, batch: Mapping[str, Tensor]) -> dict[str, Tensor]:
        """Named losses of one batch; each key has an optimizer of the same name."""
        raise NotImplementedError

    def configure_optimizers(self, cfg: Mapping[str, Any]) -> dict[str, torch.optim.Optimizer]:
        """One optimizer per loss, in the order they are stepped."""
        raise NotImplementedError

    def post_step(self) -> None:
        """Called after every training step (target-network update, for instance)."""

    def act(
        self, frame: np.ndarray, pose: tuple[float, float, float], goal_xy: tuple[float, float]
    ) -> int:
        """Greedy action for an observation ``(H, W, 3)`` uint8 at ``pose`` towards ``goal_xy``."""
        raise NotImplementedError

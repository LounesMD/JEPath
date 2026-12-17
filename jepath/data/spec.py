"""What a method asks of the dataloader."""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any, Mapping, Optional

REGIMES = ("random_window", "sliding_windows", "transitions")


@dataclass(frozen=True)
class DataSpec:
    """Data requirements of one method (the ``data:`` block of its yaml).

    Attributes:
        regime: how training samples are drawn. ``random_window``: one random clip per episode
            per epoch. ``sliding_windows``: every window of every episode, in one fixed permuted
            order. ``transitions``: goal-conditioned transitions from an in-memory frame cache.
        clip_len: frames per sample (for ``transitions``: the hindsight window).
        frame_transform: key of ``jepath.data.transforms.FRAME_TRANSFORMS``; ``None`` keeps raw
            uint8 frames.
        frame_size: ``(height, width)`` argument of the transform, if it takes one.
        order_seed: seed of the fixed permutation of ``sliding_windows``.
        val: validation rule, e.g. ``{"source": "test", "window_seed": 0}``,
            ``{"source": "test", "first_episodes": 300}`` or
            ``{"source": "train_holdout", "fraction": 0.05, "seed": 42}``.
    """

    regime: str
    clip_len: int
    frame_transform: Optional[str] = None
    frame_size: Optional[tuple[int, int]] = None
    order_seed: Optional[int] = None
    val: Optional[Mapping[str, Any]] = None

    def __post_init__(self) -> None:
        if self.regime not in REGIMES:
            raise ValueError(f"unknown data regime {self.regime!r}; expected one of {REGIMES}")
        if self.clip_len < 2:
            raise ValueError(f"clip_len must be at least 2, got {self.clip_len}")

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any]) -> "DataSpec":
        """Build a spec from the ``data:`` mapping of a method yaml (unknown keys are refused)."""
        known = {f.name for f in fields(cls)}
        unknown = set(cfg) - known
        if unknown:
            raise KeyError(f"unknown data keys {sorted(unknown)}; known keys: {sorted(known)}")
        values = dict(cfg)
        if values.get("frame_size") is not None:
            values["frame_size"] = tuple(int(v) for v in values["frame_size"])
        if values.get("val") is not None:
            values["val"] = dict(values["val"])
        return cls(**values)

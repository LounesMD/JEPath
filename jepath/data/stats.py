"""Dataset statistics, and the one codec between poses and normalised pose states.

``scripts/compute_stats.py`` writes ``<root>/stats.json`` from the training split::

    {"schema_version": 1, "split": "train", "num_episodes": E, "num_frames": R, "action_dim": 19,
     "units": "world units; yaw in degrees, counter-clockwise from +x",
     "pose_minmax": {"min": [x, y], "max": [x, y]},
     "ego_motion": {"stride": 1, "count": N, "layout": ["dx_body", "dy_body", "dyaw_rad"],
                    "mean": [...], "std": [...], "sigma": [sx, sy]},
     "pose_zscore": {"layout": ["x", "y", "sin_yaw", "cos_yaw"], "dtype": "float32", "ddof": 1,
                     "episodes": "all", "mean": [...], "std": [...]}}

Who uses what (and copies it into its checkpoint): JEPath the ego-motion scale ``sigma``;
JEPA-WM and the policies the pose box ``pose_minmax``; DINO-WM the pose z-score. TS z-scores
the pose over its own training episodes (:func:`training_stats`). Evaluation never reads this
file.

Every statistic is computed from the episode index with the floating-point recipe of the paper's
runs: ``pose_minmax`` and ``ego_motion`` in float64 on raw parquet rows, ``pose_zscore`` in
float32 on aligned rows. ``pose_minmax``, ``sigma`` and ``pose_zscore`` are reproducible bit for
bit; the unrounded float64 ``ego_motion.mean`` / ``std`` depend on the summation order in their
last digits.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union

import numpy as np
import torch
from torch import Tensor

from jepath.data.dataloader import EpisodeIndex, holdout_split
from jepath.data.spec import DataSpec

SCHEMA_VERSION = 1
UNITS = "world units; yaw in degrees, counter-clockwise from +x"
#: Floor of a standard deviation or a half-range (a degenerate axis must not divide by zero).
MIN_SCALE = 1e-6


def round_significant(value: float, digits: int = 4) -> float:
    """``value`` rounded to ``digits`` significant digits (``float(f"{value:.4g}")``)."""
    return float(f"{value:.{digits}g}")


# ---------------------------------------------------------------------- computations
def compute_pose_minmax(index: EpisodeIndex) -> dict[str, list[float]]:
    """Per-axis minimum and maximum of ``(x, y)`` over every raw row of the split."""
    lo = index.pose[:, :2].min(axis=0)
    hi = index.pose[:, :2].max(axis=0)
    if np.any(hi - lo < MIN_SCALE):
        raise ValueError(
            f"degenerate position range in {index.directory}: x [{lo[0]}, {hi[0]}], "
            f"y [{lo[1]}, {hi[1]}]; the agent never moved along one axis"
        )
    return {"min": [float(v) for v in lo], "max": [float(v) for v in hi]}


def compute_ego_motion(index: EpisodeIndex) -> dict[str, Any]:
    """Mean and population std of the body-frame displacement between consecutive raw rows.

    Per episode, the world displacement from row ``i`` to ``i + 1`` is rotated into the
    frame of row ``i``'s heading; the heading change is wrapped to ``[-pi, pi)``. ``sigma`` (the
    scale of JEPath's motion target) is the ``(dx, dy)`` std rounded to 4 significant digits;
    a channel that never moves (std at the floor) takes the other channel's value.
    """
    count = 0
    total = np.zeros(3, dtype=np.float64)
    total_sq = np.zeros(3, dtype=np.float64)
    for e in range(index.num_episodes):
        rows = index.pose[index.offsets[e] : index.offsets[e + 1]]
        if len(rows) <= 1:
            continue
        x, y, angle = rows[:, 0], rows[:, 1], rows[:, 2]
        dx_world = x[1:] - x[:-1]
        dy_world = y[1:] - y[:-1]
        yaw = np.deg2rad(angle[:-1])
        cos_y, sin_y = np.cos(yaw), np.sin(yaw)
        dx_body = dx_world * cos_y + dy_world * sin_y
        dy_body = -dx_world * sin_y + dy_world * cos_y
        dyaw = np.deg2rad(angle[1:] - angle[:-1])
        dyaw = (dyaw + np.pi) % (2.0 * np.pi) - np.pi
        deltas = np.stack([dx_body, dy_body, dyaw], axis=-1)
        # Per-episode sums accumulated in episode order: the summation order of the paper's stats.
        count += deltas.shape[0]
        total += deltas.sum(axis=0)
        total_sq += (deltas * deltas).sum(axis=0)
    if count == 0:
        raise ValueError(f"no episode of {index.directory} has more than one row")
    mean = total / count
    std = np.maximum(np.sqrt(np.maximum(total_sq / count - mean * mean, 0.0)), MIN_SCALE)
    sx, sy = float(std[0]), float(std[1])
    if sy <= MIN_SCALE < sx:
        sy = sx
    elif sx <= MIN_SCALE < sy:
        sx = sy
    return {
        "stride": 1,
        "count": int(count),
        "layout": ["dx_body", "dy_body", "dyaw_rad"],
        "mean": [float(v) for v in mean],
        "std": [float(v) for v in std],
        "sigma": [round_significant(sx), round_significant(sy)],
    }


def compute_pose_zscore(
    index: EpisodeIndex, episodes: Optional[Sequence[int]] = None
) -> dict[str, Any]:
    """Mean and unbiased std of ``(x, y, sin yaw, cos yaw)`` over the aligned frames.

    Every frame of every listed episode contributes the pose of its aligned row (so the last
    frame repeats the pose of the one before it). Computed in float32 with torch on the CPU over
    the rows concatenated in ``episodes`` order, as the DINO-WM and TS runs did; the std is
    floored at ``1e-6``.
    """
    selection = range(index.num_episodes) if episodes is None else episodes
    poses = np.concatenate(
        [index.aligned(e, np.arange(index.lengths[e]))[1] for e in selection]
    )
    proprio = pose_features(torch.from_numpy(poses))
    return {
        "layout": ["x", "y", "sin_yaw", "cos_yaw"],
        "dtype": "float32",
        "ddof": 1,
        "episodes": "all" if episodes is None else len(selection),
        "mean": _float32_list(proprio.mean(0)),
        "std": _float32_list(proprio.std(0).clamp_min(MIN_SCALE)),
    }


def compute_stats(
    directory: Union[str, Path], action_dim: int, workers: int = 32
) -> dict[str, Any]:
    """Every statistic of a training split folder (the content of ``stats.json``)."""
    index = EpisodeIndex.load(directory, workers=workers)
    index.check_actions(action_dim)
    return {
        "schema_version": SCHEMA_VERSION,
        "split": "train",
        "num_episodes": index.num_episodes,
        "num_frames": index.num_frames,
        "action_dim": int(action_dim),
        "units": UNITS,
        "pose_minmax": compute_pose_minmax(index),
        "ego_motion": compute_ego_motion(index),
        "pose_zscore": compute_pose_zscore(index),
    }


def training_stats(dataset_cfg: Mapping[str, Any], spec: DataSpec) -> dict[str, Any]:
    """The dataset statistics a method trains with.

    ``<root>/<stats_file>`` as written by ``compute_stats.py``. When the method validates on
    held-out training episodes (``spec.val["source"] == "train_holdout"``), the pose z-score is
    recomputed over its training episodes only, in split order.
    """
    root = Path(str(dataset_cfg["root"]))
    stats = load_stats(root / str(dataset_cfg["stats_file"]))
    if int(stats["action_dim"]) != int(dataset_cfg["action_dim"]):
        raise ValueError(
            f"{root} was recorded with {stats['action_dim']} actions, the configuration says "
            f"{dataset_cfg['action_dim']}"
        )
    val = dict(spec.val or {})
    if val.get("source") == "train_holdout":
        index = EpisodeIndex.load(root / str(dataset_cfg["train_dir"]))
        train_eps, _ = holdout_split(index.num_episodes, val["fraction"], val["seed"])
        stats["pose_zscore"] = compute_pose_zscore(index, train_eps)
    return stats


# ---------------------------------------------------------------------- json
def _float32_list(values: Tensor) -> list[float]:
    """float32 values as python floats: the exact decimal of each float32, read back unchanged."""
    return [float(v) for v in values.to(torch.float32).tolist()]


def save_stats(stats: Mapping[str, Any], path: Union[str, Path]) -> Path:
    """Write ``stats`` as indented json, each list of numbers or names on one line."""
    text = json.dumps(stats, indent=2)
    flat_list = re.compile(r"\[\s+([^\[\]{}]*?)\s+\]")
    text = flat_list.sub(lambda m: "[" + re.sub(r",\s+", ", ", m[1]) + "]", text)
    path = Path(path)
    path.write_text(text + "\n")
    return path


def load_stats(path: Union[str, Path]) -> dict[str, Any]:
    """Read a ``stats.json`` written by :func:`save_stats`."""
    stats = json.loads(Path(path).read_text())
    if stats.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"{path}: unsupported stats schema {stats.get('schema_version')!r}")
    return stats


# ---------------------------------------------------------------------- pose <-> state codec
def minmax_affine(stats: Mapping[str, Any]) -> tuple[tuple[float, float], tuple[float, float]]:
    """``(offset, scale)`` of the min-max box: ``x_n = (x - offset) / scale`` maps it to [-1, 1].

    ``offset = (max + min) / 2``, ``scale = max((max - min) / 2, 1e-6)``, per axis, as python
    floats.
    """
    box = stats["pose_minmax"]
    lo, hi = box["min"], box["max"]
    offset = tuple((float(h) + float(m)) / 2.0 for m, h in zip(lo, hi))
    scale = tuple(max((float(h) - float(m)) / 2.0, MIN_SCALE) for m, h in zip(lo, hi))
    return (offset[0], offset[1]), (scale[0], scale[1])


def pose_features(poses: Tensor) -> Tensor:
    """``(..., 3)`` float32 ``(x, y, yaw_deg)`` -> ``(..., 4)`` ``(x, y, sin yaw, cos yaw)``."""
    yaw = torch.deg2rad(poses[..., 2])
    return torch.stack([poses[..., 0], poses[..., 1], torch.sin(yaw), torch.cos(yaw)], dim=-1)


def pose_to_state(poses: Tensor, stats: Mapping[str, Any]) -> Tensor:
    """``(..., 3)`` float32 poses -> ``(..., 4)`` normalised states ``(x_n, y_n, sin, cos)``.

    ``x_n = (x - offset) / scale`` with the python-float affine of :func:`minmax_affine` applied
    to the float32 tensor, and the heading through ``torch.deg2rad``, ``sin``, ``cos``: the
    exact arithmetic of the paper's training data.
    """
    (ox, oy), (sx, sy) = minmax_affine(stats)
    yaw = torch.deg2rad(poses[..., 2])
    return torch.stack(
        [(poses[..., 0] - ox) / sx, (poses[..., 1] - oy) / sy, torch.sin(yaw), torch.cos(yaw)],
        dim=-1,
    )

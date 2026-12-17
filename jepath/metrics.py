"""Evaluation metrics: success rate and SPL for navigation, displacement errors for odometry.

Navigation (every planning table of the paper). An episode is the sequence of poses the agent
occupied: ``xy[0]`` is where planning starts and ``xy[k]`` the pose after the ``k``-th executed
action; the episode always runs its whole action budget.

* Success: ANY of these poses lies within ``radius`` of the goal (inclusive, index 0 included).
  This is success with oracle stopping: the agent is not asked to stop at the goal.
* SPL (Anderson et al., 2018, "On Evaluation of Embodied Navigation Agents"):
  ``success * l / max(l, p)``, where ``l`` is the shortest-path length from the start to the goal
  on the walkable mask (:func:`geodesic`) and ``p`` the length of the executed path up to the
  FIRST pose within ``radius``.
* A table cell is the mean over the pairs of a set, in percent, then the mean and the standard
  deviation over runs (:func:`aggregate`).

Odometry: :func:`displacement` and :func:`odometry_summary` (ADE / FDE per horizon).

Everything here is numpy only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from jepath.envs.masks import WalkableMask
from jepath.envs.pathfinding import plan_path

#: Reach radius of the paper's success rate and SPL, in world units.
REACH_RADIUS = 25.0


@dataclass(frozen=True)
class EpisodeScore:
    """Score of one episode.

    Attributes:
        success: 1 when a pose lies within the radius of the goal, else 0.
        spl: success weighted by path length, in ``[0, 1]``.
        path_len: length of the executed path up to the first pose within the radius; the whole
            path when the episode fails.
        first_reach: index of the first pose within the radius, ``-1`` when there is none.
        min_dist: closest approach to the goal over all poses.
    """

    success: int
    spl: float
    path_len: float
    first_reach: int
    min_dist: float


def success_spl(
    xy: Any,
    goal: Sequence[float],
    geodesic: float,
    radius: float = REACH_RADIUS,
) -> EpisodeScore:
    """Success and SPL of one executed path.

    Args:
        xy: ``(n, 2)`` positions, ``n = actions + 1``. They are scored in float64 AFTER a cast to
            float32, the precision episodes are stored in, so that a path scores the same before
            and after it is written to disk.
        goal: goal ``(x, y)``; a third component (a heading) is ignored.
        geodesic: shortest-path length ``l`` from the start to the goal; NaN (no path) gives SPL 0.
        radius: reach radius; a pose at exactly ``radius`` from the goal counts.

    Returns:
        The :class:`EpisodeScore`. A success whose charged path has zero length (the start is
        already within the radius) has SPL 0.

    Raises:
        ValueError: when ``xy`` is not ``(n, 2)`` with ``n >= 1``, or holds a non-finite value.
    """
    xy = np.asarray(xy, dtype=np.float32).astype(np.float64)
    if xy.ndim != 2 or xy.shape[1] != 2 or len(xy) == 0:
        raise ValueError(f"positions must have shape (n, 2) with n >= 1, got {xy.shape}")
    if not np.isfinite(xy).all():
        raise ValueError("positions hold a non-finite value")

    n = len(xy)
    # The expressions below (hypot of the transposed differences, numpy's pairwise sum) are the
    # ones every published number was computed with; another order differs in the last bits.
    dist = np.hypot(*(xy - np.asarray(goal[:2], dtype=np.float64)).T)
    hits = [k for k in range(n) if dist[k] <= radius]
    end = hits[0] if hits else n - 1
    path_len = float(np.hypot(*np.diff(xy[: end + 1], axis=0).T).sum()) if end > 0 else 0.0
    success = bool(hits)
    counted = success and geodesic == geodesic and path_len > 0
    spl = geodesic / max(geodesic, path_len) if counted else 0.0
    return EpisodeScore(
        success=int(success),
        spl=float(spl),
        path_len=path_len,
        first_reach=hits[0] if hits else -1,
        min_dist=float(dist.min()),
    )


def geodesic(mask: WalkableMask, start: Sequence[float], goal: Sequence[float]) -> float:
    """Shortest-path length between two world points on a walkable mask (the ``l`` of SPL).

    The path is the 8-connected grid path of :func:`jepath.envs.pathfinding.plan_path` on the raw
    mask, bracketed by the exact start and goal points.

    Returns:
        The length in world units, or NaN when the start or the goal is not on a walkable cell or
        the two are not connected.

    Raises:
        ValueError: when the start or the goal lies outside the mask window.
    """
    plan = plan_path(mask, (float(start[0]), float(start[1])), (float(goal[0]), float(goal[1])))
    return float("nan") if plan is None else float(plan[1][-1])


def aggregate(per_run_values: Sequence[Any], ddof: int = 1) -> tuple[float, float, list[float]]:
    """Mean and spread over runs of a per-episode quantity, in percent.

    Args:
        per_run_values: one array per run (per seed) holding the per-episode values (success as
            0 / 1, or SPL). Each run is averaged over the episodes it is given: checking that a
            run is complete is the caller's job.
        ddof: delta degrees of freedom of the standard deviation over runs (1: sample standard
            deviation, the default; 0: population standard deviation).

    Returns:
        ``(mean, std, per_run)``: the mean over runs, the standard deviation over runs (NaN with
        a single run) and the per-run means, all in percent.
    """
    if len(per_run_values) == 0:
        raise ValueError("no run to aggregate")
    per_run = []
    for values in per_run_values:
        values = np.asarray(values, dtype=np.float64)
        if values.size == 0:
            raise ValueError("a run without any episode cannot be aggregated")
        per_run.append(float(np.mean(values) * 100))
    std = float(np.std(per_run, ddof=ddof)) if len(per_run) > 1 else float("nan")
    return float(np.mean(per_run)), std, per_run


def _to_numpy(values: Any) -> np.ndarray:
    """Array-like or (possibly GPU) tensor -> numpy array, dtype unchanged."""
    if hasattr(values, "detach"):
        values = values.detach().cpu().numpy()
    return np.asarray(values)


def displacement(pred: Any, gt: Any) -> np.ndarray:
    """Position error of predicted trajectories.

    Args:
        pred, gt: ``(N, H, >= 2)`` predicted and true poses; the first two components are
            ``(x, y)`` in world units.

    Returns:
        ``(N, H)`` Euclidean distance between predicted and true positions, in the input's dtype.
    """
    pred, gt = _to_numpy(pred), _to_numpy(gt)
    if pred.shape[:-1] != gt.shape[:-1] or pred.shape[-1] < 2 or gt.shape[-1] < 2:
        raise ValueError(f"expected two (N, H, >= 2) arrays, got {pred.shape} and {gt.shape}")
    return np.linalg.norm(pred[..., :2] - gt[..., :2], axis=-1)


def odometry_summary(d: Any) -> dict[str, Any]:
    """ADE / FDE of ``N`` trajectories over a horizon of ``H`` steps.

    With ``d[n, h - 1]`` the position error of clip ``n`` after ``h`` steps:
    ``FDE@h = mean_n d[n, h - 1]`` and ``ADE@h = mean of d over the clips and the steps 1..h``.
    Means are accumulated in float64 whatever the dtype of ``d``.

    Args:
        d: ``(N, H)`` displacements, e.g. from :func:`displacement`.

    Returns:
        ``{"ADE": ADE@H, "FDE": FDE@H, "ADE_std": sample std over clips of the per-clip mean
        error, "ade_at_h": [H], "fde_at_h": [H], "fde_at_h_se": [H] standard error of FDE@h
        (sample std over clips / sqrt(N))}``. The two spreads are NaN for a single clip.
    """
    d = _to_numpy(d).astype(np.float64)
    if d.ndim != 2 or d.size == 0:
        raise ValueError(f"expected (N, H) displacements with N, H >= 1, got shape {d.shape}")
    n_clips, horizon = d.shape
    fde_at_h = d.mean(axis=0)
    ade_at_h = np.array([d[:, :h].mean() for h in range(1, horizon + 1)])
    if n_clips > 1:
        ade_std = float(d.mean(axis=1).std(ddof=1))
        fde_se = d.std(axis=0, ddof=1) / np.sqrt(n_clips)
    else:
        ade_std = float("nan")
        fde_se = np.full(horizon, np.nan)
    return {
        "ADE": float(ade_at_h[-1]),
        "FDE": float(fde_at_h[-1]),
        "ADE_std": ade_std,
        "ade_at_h": ade_at_h.tolist(),
        "fde_at_h": fde_at_h.tolist(),
        "fde_at_h_se": fde_se.tolist(),
    }

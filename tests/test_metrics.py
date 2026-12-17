"""Success rate, SPL, their aggregation over runs, and the odometry displacement metrics."""

from __future__ import annotations

import math

import numpy as np
import pytest

from jepath.metrics import (
    REACH_RADIUS,
    aggregate,
    displacement,
    odometry_summary,
    success_spl,
)

GOAL = (100.0, 0.0)


def straight(xs) -> np.ndarray:
    """Positions along the x axis."""
    return np.stack([np.asarray(xs, dtype=np.float64), np.zeros(len(xs))], axis=1)


def test_radius_is_inclusive() -> None:
    on_radius = straight([0.0, 50.0, 100.0 - REACH_RADIUS])
    assert success_spl(on_radius, GOAL, 80.0).success == 1
    just_out = straight([0.0, 50.0, 100.0 - REACH_RADIUS - 1e-3])
    assert success_spl(just_out, GOAL, 80.0).success == 0
    assert success_spl(on_radius, GOAL, 80.0, radius=REACH_RADIUS - 1e-6).success == 0


def test_start_within_the_radius_succeeds_with_spl_zero() -> None:
    score = success_spl(straight([80.0, 60.0, 40.0]), GOAL, 20.0)
    assert (score.success, score.first_reach, score.path_len, score.spl) == (1, 0, 0.0, 0.0)


def test_path_length_stops_at_the_first_reach() -> None:
    xs = [0.0, 30.0, 60.0, 80.0, 90.0, 0.0, -50.0, 100.0, 100.0, 100.0, 100.0]
    score = success_spl(straight(xs), GOAL, 70.0)
    assert score.first_reach == 3
    assert score.path_len == 80.0
    assert score.spl == 70.0 / 80.0
    assert score.min_dist == 0.0


def test_failure_charges_the_whole_path_and_scores_zero() -> None:
    score = success_spl(straight([0.0, 10.0, 0.0, 10.0]), GOAL, 70.0)
    assert (score.success, score.spl, score.first_reach) == (0, 0.0, -1)
    assert score.path_len == 30.0 and score.min_dist == 90.0


def test_spl_is_capped_at_one() -> None:
    # The charged path stops up to `radius` short of the goal, the geodesic goes to the goal.
    score = success_spl(straight([0.0, 40.0, 76.0]), GOAL, 100.0)
    assert score.success == 1 and score.path_len == 76.0 and score.spl == 1.0


def test_nan_geodesic_scores_zero_spl() -> None:
    score = success_spl(straight([0.0, 90.0]), GOAL, math.nan)
    assert score.success == 1 and score.spl == 0.0


def test_positions_are_scored_through_float32() -> None:
    xy = np.array([[0.1, 0.2], [74.900001, 0.3]])
    a = success_spl(xy, GOAL, 80.0)
    b = success_spl(xy.astype(np.float32), GOAL, 80.0)
    assert a == b
    stored = xy.astype(np.float32).astype(np.float64)
    assert a.path_len == float(np.hypot(*np.diff(stored, axis=0).T).sum())


def test_any_pose_counts() -> None:
    xs = [0.0, 95.0] + [0.0] * 18 + [50.0]  # 21 poses: in range only at pose 1
    score = success_spl(straight(xs), GOAL, 50.0)
    assert score.success == 1 and score.first_reach == 1


def test_one_pose_path() -> None:
    inside = straight([90.0])
    any_step = success_spl(inside, GOAL, 50.0)
    assert (any_step.success, any_step.spl, any_step.path_len) == (1, 0.0, 0.0)


def test_invalid_positions_raise() -> None:
    with pytest.raises(ValueError, match="non-finite"):
        success_spl([[0.0, 0.0], [math.nan, 1.0]], GOAL, 10.0)
    with pytest.raises(ValueError, match="shape"):
        success_spl(np.zeros((3, 3)), GOAL, 10.0)
    with pytest.raises(ValueError, match="shape"):
        success_spl(np.zeros((0, 2)), GOAL, 10.0)


def test_aggregate_sample_and_population_std() -> None:
    runs = [
        np.r_[np.ones(7265), np.zeros(2735)],
        np.r_[np.ones(751), np.zeros(249)],
        [1] * 7408 + [0] * 2592,
    ]
    mean, std, per_run = aggregate(runs)
    assert per_run == pytest.approx([72.65, 75.10, 74.08], abs=1e-9)
    assert mean == pytest.approx(73.9433333333, abs=1e-9)
    assert round(std, 2) == 1.23
    _, population, _ = aggregate(runs, ddof=0)
    assert round(population, 2) == 1.00
    assert population == pytest.approx(np.std([72.65, 75.10, 74.08]), abs=1e-9)


def test_aggregate_one_run_and_empty_input() -> None:
    mean, std, per_run = aggregate([[1, 0, 1, 1]])
    assert mean == 75.0 and per_run == [75.0] and math.isnan(std)
    with pytest.raises(ValueError):
        aggregate([])
    with pytest.raises(ValueError):
        aggregate([[1, 0], []])


def test_displacement_and_odometry_summary() -> None:
    gt = np.zeros((2, 3, 3), dtype=np.float32)
    pred = gt.copy()
    pred[0, :, 0] = [3.0, 0.0, 6.0]
    pred[0, :, 1] = [4.0, 1.0, 8.0]
    pred[1, :, 0] = [1.0, 2.0, 0.0]
    pred[:, :, 2] = 45.0  # headings are ignored
    d = displacement(pred, gt)
    assert d.shape == (2, 3) and d.dtype == np.float32
    assert d.tolist() == [[5.0, 1.0, 10.0], [1.0, 2.0, 0.0]]
    summary = odometry_summary(d)
    assert summary["fde_at_h"] == [3.0, 1.5, 5.0]
    assert summary["ade_at_h"] == pytest.approx([3.0, 2.25, 19.0 / 6.0])
    assert summary["ADE"] == summary["ade_at_h"][-1] and summary["FDE"] == 5.0
    assert summary["ADE_std"] == pytest.approx(np.std([16.0 / 3.0, 1.0], ddof=1))
    assert summary["fde_at_h_se"] == pytest.approx(
        list(np.std(d.astype(np.float64), axis=0, ddof=1) / np.sqrt(2))
    )
    single = odometry_summary(d[:1])
    assert math.isnan(single["ADE_std"]) and all(math.isnan(v) for v in single["fde_at_h_se"])
    with pytest.raises(ValueError):
        displacement(pred[:, :2], gt)
    with pytest.raises(ValueError):
        odometry_summary(np.zeros(4))


def test_goal_heading_is_ignored() -> None:
    xy = straight([0.0, 40.0, 80.0])
    assert success_spl(xy, (100.0, 0.0, 270.0), 90.0) == success_spl(xy, GOAL, 90.0)

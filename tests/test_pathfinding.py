"""Shortest paths, the straight-line corridor test and the wall distance field on small masks."""

from __future__ import annotations

import math

import numpy as np
import pytest

from jepath.envs.masks import WalkableMask
from jepath.envs.pathfinding import (
    astar,
    plan_path,
    straight_line_clear,
    wall_clearance_cost,
    wall_distance_field,
    world_to_pixel_array,
)
from jepath.metrics import geodesic

DETOUR = 14 * math.sqrt(2) + 6  # two octile legs of 7 diagonal + 3 straight cells each


def wall_with_gap(gap_row: int = 2) -> WalkableMask:
    """20 x 30 cells of 1 x 1 unit, a wall on column 15 with one open cell at ``gap_row``."""
    grid = np.ones((20, 30), dtype=bool)
    grid[:, 15] = False
    grid[gap_row, 15] = True
    return WalkableMask(mask=grid, xmin=0.0, ymin=0.0, ppu=1.0, name="gap")


def test_row_zero_is_the_largest_y() -> None:
    mask = wall_with_gap(gap_row=2)
    assert mask.world_to_pixel(15.5, 17.5) == (15, 2)
    assert mask.is_walkable(15.5, 17.5)
    assert not mask.is_walkable(15.5, 2.5)


def test_detour_through_the_gap_has_the_hand_computed_length() -> None:
    mask = wall_with_gap()
    polyline, arc = plan_path(mask, (5.0, 10.0), (25.0, 10.0))
    assert arc[-1] == pytest.approx(DETOUR, abs=1e-12)
    assert geodesic(mask, (5.0, 10.0), (25.0, 10.0)) == pytest.approx(DETOUR, abs=1e-12)
    # The path goes through the gap, at world y = 17 (row 2, minimum corner).
    assert any(tuple(v) == (15.0, 17.0) for v in polyline)
    # Start and goal sit on cell corners: the bracketing segments have zero length and are kept.
    assert tuple(polyline[0]) == tuple(polyline[1]) == (5.0, 10.0)
    assert tuple(polyline[-1]) == tuple(polyline[-2]) == (25.0, 10.0)
    assert np.all(np.diff(arc) >= 0)


def test_exact_endpoints_bracket_the_cell_path() -> None:
    mask = wall_with_gap()
    polyline, arc = plan_path(mask, (5.7, 10.2), (25.3, 10.9))
    assert tuple(polyline[0]) == (5.7, 10.2) and tuple(polyline[-1]) == (25.3, 10.9)
    assert tuple(polyline[1]) == (5.0, 10.0) and tuple(polyline[-2]) == (25.0, 10.0)
    first = math.hypot(0.7, 0.2)
    last = math.hypot(0.3, 0.9)
    assert arc[-1] == pytest.approx(first + DETOUR + last, abs=1e-12)


def test_disconnected_and_blocked_endpoints_give_nan() -> None:
    closed = wall_with_gap()
    closed.mask[2, 15] = False
    assert plan_path(closed, (5.0, 10.0), (25.0, 10.0)) is None
    assert math.isnan(geodesic(closed, (5.0, 10.0), (25.0, 10.0)))
    open_mask = wall_with_gap()
    assert math.isnan(geodesic(open_mask, (15.5, 10.5), (25.0, 10.0)))  # start on the wall
    assert math.isnan(geodesic(open_mask, (5.0, 10.0), (15.5, 3.5)))  # goal on the wall


def test_points_outside_the_window_raise() -> None:
    mask = wall_with_gap()
    for outside in ((-5.0, 10.0), (5.0, 25.0), (31.0, 10.0), (5.0, -2.0)):
        with pytest.raises(ValueError, match="outside"):
            geodesic(mask, outside, (25.0, 10.0))
    # Truncation toward zero folds the band less than one cell left of the window onto column 0.
    assert mask.world_to_pixel(-0.5, 10.0) == (0, 9)
    assert not math.isnan(geodesic(mask, (-0.5, 10.0), (25.0, 10.0)))


def test_diagonal_steps_cut_wall_corners() -> None:
    grid = np.ones((3, 3), dtype=bool)
    grid[0, 1] = grid[1, 0] = False  # the two cells beside the diagonal (row 1, col 1) -> (0, 0)
    mask = WalkableMask(mask=grid, xmin=0.0, ymin=0.0, ppu=1.0)
    assert astar(mask, (1, 1), (0, 0)) == [(1, 1), (0, 0)]


def test_extra_cost_pushes_the_path_away() -> None:
    grid = np.ones((20, 30), dtype=bool)
    mask = WalkableMask(mask=grid, xmin=0.0, ymin=0.0, ppu=1.0)
    direct = astar(mask, (2, 9), (27, 9))
    assert {row for _, row in direct} == {9}
    cost = np.zeros(grid.shape)
    cost[8:11, 5:25] = 10.0
    detour = astar(mask, (2, 9), (27, 9), extra_cost=cost)
    assert not any(8 <= row <= 10 and 5 <= col < 25 for col, row in detour)
    length = sum(math.hypot(c1 - c0, r1 - r0) for (c0, r0), (c1, r1) in zip(detour, detour[1:]))
    assert length > 25.0  # longer than the straight 25-cell path


def test_wall_distance_field_is_float32_world_units() -> None:
    mask = wall_with_gap()
    half = WalkableMask(mask=mask.mask, xmin=0.0, ymin=0.0, ppu=0.5)
    for m, cell in ((mask, 1.0), (half, 2.0)):
        field = wall_distance_field(m)
        assert field.dtype == np.float32 and field.shape == m.mask.shape
        assert field[5, 15] == 0.0 and field[5, 14] == cell and field[5, 13] == 2 * cell


def test_wall_clearance_cost_rounds_in_float32() -> None:
    field = wall_distance_field(wall_with_gap())
    assert wall_clearance_cost(field, 0.0, 0.05) is None
    cost = wall_clearance_cost(field, 4.5, 0.05)
    expected = (0.05 * np.clip(np.float32(4.5) - field, 0, None)).astype(np.float64)
    assert cost.dtype == np.float64
    assert np.array_equal(cost, expected)
    assert cost[5, 14] == float(np.float32(0.05) * np.float32(3.5))


def test_straight_line_clear() -> None:
    mask = wall_with_gap()
    field = wall_distance_field(mask)
    clear, tightest = straight_line_clear(mask, field, (2.0, 10.0), (12.0, 10.0), 1.0)
    assert clear and tightest == 3.0  # column 12 is three cells from the wall on column 15
    blocked, _ = straight_line_clear(mask, field, (5.0, 10.0), (25.0, 10.0), 0.0)
    assert not blocked
    too_close, tightest = straight_line_clear(mask, field, (2.0, 10.0), (14.0, 10.0), 2.0)
    assert not too_close and tightest == 1.0
    bare, tightest = straight_line_clear(mask, None, (2.0, 10.0), (12.0, 10.0), 16.0)
    assert bare and tightest == math.inf


def test_world_to_pixel_array_matches_the_scalar_transform_and_clamps() -> None:
    mask = wall_with_gap()
    points = np.array([[5.7, 10.2], [0.0, 19.9], [29.9, 0.0], [-3.0, 40.0]])
    cols, rows = world_to_pixel_array(mask, points)
    for (x, y), col, row in zip(points[:3], cols[:3], rows[:3]):
        assert (col, row) == mask.world_to_pixel(x, y)
    assert (cols[3], rows[3]) == (0, 0)

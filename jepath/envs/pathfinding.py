"""Shortest paths and line-of-sight tests on a walkable mask.

Three consumers share this module, so that they can never disagree about a path:

* the scorer: the geodesic ``l`` of SPL is the length of :func:`plan_path` between the start and
  the goal of a pair (:func:`jepath.metrics.geodesic`);
* the pair builder: a pair is kept when a straight line does not solve it
  (:func:`straight_line_clear`) and its shortest path is long enough compared with that line;
* the data collector: the expert follows :func:`plan_path`, optionally pushed away from walls by
  an additive cost (:func:`wall_clearance_cost`).

The search is an 8-connected A* on the mask grid (one cell is ``1 / ppu`` world units). A diagonal
step only needs its two end cells to be free, so the path may cut the corner of a wall cell. The
benchmark's geodesics, pair sets and training trajectories were all produced with exactly these
numerics; the arithmetic below is kept in the same order so that they can be regenerated bit for
bit.
"""

from __future__ import annotations

import heapq
import math
from typing import Optional

import numpy as np

from jepath.envs.masks import WalkableMask

Point = tuple[float, float]
Cell = tuple[int, int]

#: 8-connected neighbour offsets ``(d_row, d_col, step cost in cells)``, in expansion order.
NEIGHBOURS: tuple[tuple[int, int, float], ...] = (
    (-1, -1, math.sqrt(2)),
    (-1, 0, 1.0),
    (-1, 1, math.sqrt(2)),
    (0, -1, 1.0),
    (0, 1, 1.0),
    (1, -1, math.sqrt(2)),
    (1, 0, 1.0),
    (1, 1, math.sqrt(2)),
)


def astar(
    mask: WalkableMask,
    start: Cell,
    goal: Cell,
    extra_cost: Optional[np.ndarray] = None,
) -> Optional[list[Cell]]:
    """8-connected A* between two cells of the mask grid.

    Args:
        mask: the walkable mask.
        start, goal: ``(column, row)`` cells, as returned by ``mask.world_to_pixel``.
        extra_cost: optional ``(h, w)`` array of non-negative costs, in cells, added when a cell
            is entered (see :func:`wall_clearance_cost`). ``None`` gives the plain shortest path.

    Returns:
        The cells of the path from ``start`` to ``goal`` (both included) as ``(column, row)``,
        or ``None`` when either end is not walkable or the two are not connected.

    Raises:
        ValueError: when ``start`` or ``goal`` lies outside the grid.
    """
    grid = mask.mask
    height, width = grid.shape
    start_col, start_row = start
    goal_col, goal_row = goal
    for name, (col, row) in (("start", start), ("goal", goal)):
        if not (0 <= col < width and 0 <= row < height):
            raise ValueError(
                f"{name} cell (column {col}, row {row}) is outside the {width} x {height} mask"
                + (f" of {mask.name}" if mask.name else "")
            )
    if not grid[start_row, start_col] or not grid[goal_row, goal_col]:
        return None

    # Heap entries are (f, row, col): ties between equal f are broken by row, then column. The
    # tie-break selects among equal-cost paths, and with it the order of the float sum of the
    # path length, so it is part of the definition of the geodesic.
    frontier: list[tuple[float, int, int]] = [(0.0, start_row, start_col)]
    parent: dict[tuple[int, int], tuple[int, int]] = {}
    cost = {(start_row, start_col): 0.0}
    while frontier:
        _, row, col = heapq.heappop(frontier)
        if (row, col) == (goal_row, goal_col):
            path = [(col, row)]
            while (row, col) in parent:
                row, col = parent[(row, col)]
                path.append((col, row))
            return path[::-1]
        for d_row, d_col, step in NEIGHBOURS:
            n_row, n_col = row + d_row, col + d_col
            if 0 <= n_row < height and 0 <= n_col < width and grid[n_row, n_col]:
                tentative = cost[(row, col)] + step
                if extra_cost is not None:
                    tentative += float(extra_cost[n_row, n_col])
                if tentative < cost.get((n_row, n_col), float("inf")):
                    cost[(n_row, n_col)] = tentative
                    parent[(n_row, n_col)] = (row, col)
                    estimate = tentative + math.hypot(n_col - goal_col, n_row - goal_row)
                    heapq.heappush(frontier, (estimate, n_row, n_col))
    return None


def plan_path(
    mask: WalkableMask,
    start: Point,
    goal: Point,
    extra_cost: Optional[np.ndarray] = None,
) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """Shortest path from ``start`` to ``goal`` in world units.

    The polyline is the exact ``start`` point, then the minimum corner of every cell of the
    :func:`astar` path, then the exact ``goal`` point; its two bracketing segments are therefore
    shorter than one cell diagonal (and of zero length when an end is a cell corner).

    Args:
        mask: the walkable mask.
        start, goal: world ``(x, y)``.
        extra_cost: optional additive cost field, see :func:`astar`.

    Returns:
        ``(polyline, arc_length)``: ``(m, 2)`` float64 world vertices and the ``(m,)`` cumulative
        length along them (``arc_length[-1]`` is the path length), or ``None`` when there is no
        path.
    """
    cells = astar(
        mask, mask.world_to_pixel(*start), mask.world_to_pixel(*goal), extra_cost=extra_cost
    )
    if cells is None:
        return None
    vertices = [start, *(mask.pixel_to_world(col, row) for col, row in cells), goal]
    polyline = np.array(vertices)
    segments = np.linalg.norm(np.diff(polyline, axis=0), axis=1)
    return polyline, np.concatenate([[0.0], np.cumsum(segments)])


def wall_distance_field(mask: WalkableMask) -> np.ndarray:
    """Distance from every cell to the nearest non-walkable cell.

    Returns:
        ``(h, w)`` float32, world units; 0 on non-walkable cells. The field is float32 on purpose:
        the wall clearance cost and the corridor test read it in that precision.
    """
    from scipy.ndimage import distance_transform_edt

    return distance_transform_edt(mask.mask).astype(np.float32) * (1.0 / mask.ppu)


def wall_clearance_cost(
    wall_distance: np.ndarray, clearance: float, weight: float
) -> Optional[np.ndarray]:
    """Additive A* cost that pushes a path away from walls.

    A cell closer than ``clearance`` world units to a wall costs ``weight`` times its intrusion
    into that band, on top of the step cost (in cells). The product is rounded in float32 before
    the cast to float64, which is what the recorded trajectories were planned with.

    Args:
        wall_distance: the field of :func:`wall_distance_field`.
        clearance: width of the penalised band, world units.
        weight: cost, in cells, per world unit of intrusion.

    Returns:
        ``(h, w)`` float64 cost field for ``extra_cost``, or ``None`` when ``clearance <= 0``.
    """
    if clearance <= 0.0:
        return None
    intrusion = np.clip(clearance - wall_distance, 0.0, None)
    return (weight * intrusion).astype(np.float64)


def world_to_pixel_array(mask: WalkableMask, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorised ``mask.world_to_pixel`` over ``(n, 2)`` world points, clamped to the grid.

    Returns:
        ``(columns, rows)``, two ``(n,)`` integer arrays. A point outside the grid window maps to
        the nearest border cell.
    """
    cols = np.clip(((xy[:, 0] - mask.xmin) * mask.ppu).astype(int), 0, mask.w - 1)
    rows = np.clip(mask.h - 1 - ((xy[:, 1] - mask.ymin) * mask.ppu).astype(int), 0, mask.h - 1)
    return cols, rows


def straight_line_clear(
    mask: WalkableMask,
    wall_distance: Optional[np.ndarray],
    start: Point,
    goal: Point,
    clearance: float,
) -> tuple[bool, float]:
    """Whether walking from ``start`` to ``goal`` in a straight line is enough.

    The segment is sampled every half cell. It is clear when every sample is on a walkable cell
    and at least ``clearance`` world units from the nearest wall. The distance is Euclidean while
    the engine collides on axis-aligned boxes, which errs on the safe side: a segment reported
    blocked is blocked for the agent's box as well.

    Args:
        mask: the walkable mask.
        wall_distance: the field of :func:`wall_distance_field`; ``None`` tests the bare line.
        start, goal: world ``(x, y)``.
        clearance: half-width of the corridor, world units (16 is the agent's radius in ViZDoom).

    Returns:
        ``(clear, tightest)``: the verdict and the smallest wall distance met along the segment
        (``inf`` without a field).
    """
    p0 = np.asarray(start, dtype=np.float64)
    p1 = np.asarray(goal, dtype=np.float64)
    span = float(np.hypot(*(p1 - p0)))
    count = max(2, int(math.ceil(span / (0.5 * (1.0 / mask.ppu)))) + 1)
    points = p0 + np.linspace(0.0, 1.0, count)[:, None] * (p1 - p0)
    cols, rows = world_to_pixel_array(mask, points)
    on_mask = bool(mask.mask[rows, cols].all())
    tightest = math.inf if wall_distance is None else float(wall_distance[rows, cols].min())
    return (on_mask and tightest >= clearance), tightest

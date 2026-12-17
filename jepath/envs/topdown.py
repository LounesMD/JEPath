"""The top-down view (ADoom): the walkable mask with a marker at the agent's position.

The view is drawn from the map's :class:`~jepath.envs.masks.WalkableMask` and the agent's pose,
not by the engine, so it is available for every simulator. The mask is stretched to the output
frame independently along each axis (nearest neighbour): free space is white, everything else
black, and the agent is a red marker. With the default marker the frames are those the ADoom
dataset was encoded from (frame ``t`` of an episode is the view at the pose after action ``t``).
"""

from __future__ import annotations

from typing import Optional, Sequence, Union

import numpy as np

from jepath.envs.masks import WalkableMask

#: Radius of the dot marker, in output pixels, at ``marker_scale=1``.
DOT_RADIUS = 4.5
#: Triangle marker at ``marker_scale=1``: distance centre -> tip and half base width, in pixels.
TRIANGLE_FORWARD = 9.0
TRIANGLE_HALF_BASE = 5.5
#: Fraction of the triangle's height (base to tip), measured from the tip, painted in TIP_COLOR.
TRIANGLE_TIP_FRACTION = 0.5

BODY_COLOR = (255, 0, 0)
TIP_COLOR = (0, 0, 255)

MARKERS = ("dot", "triangle_bluetip")


def stamp_dot(frame: np.ndarray, row: int, col: int, radius: float) -> None:
    """Paint a filled red disc of ``radius`` pixels centred on ``(row, col)``, clipped to the frame.

    Args:
        frame: ``(h, w, 3)`` uint8, modified in place.
        row, col: centre pixel (may lie outside the frame).
        radius: disc radius in pixels (fractional values allowed).
    """
    h, w = frame.shape[:2]
    reach = int(np.ceil(radius))
    dy, dx = np.ogrid[-reach : reach + 1, -reach : reach + 1]
    disc = (dx * dx + dy * dy) <= radius * radius
    r0, r1 = max(row - reach, 0), min(row + reach + 1, h)
    c0, c1 = max(col - reach, 0), min(col + reach + 1, w)
    if r0 >= r1 or c0 >= c1:
        return
    dr, dc = r0 - (row - reach), c0 - (col - reach)
    frame[r0:r1, c0:c1][disc[dr : dr + (r1 - r0), dc : dc + (c1 - c0)]] = BODY_COLOR


def stamp_triangle(
    frame: np.ndarray, row: int, col: int, yaw: float, forward: float, half_base: float
) -> None:
    """Paint an isosceles triangle pointing along ``yaw``: red body, blue tip.

    The tip lies ``forward`` pixels ahead of ``(row, col)`` and the base ``forward / 2`` behind
    it; the front :data:`TRIANGLE_TIP_FRACTION` of the height is blue so that the heading can be
    read from colour. Clipped to the frame.

    Args:
        frame: ``(h, w, 3)`` uint8, modified in place.
        row, col: centre pixel.
        yaw: heading in degrees, counter-clockwise from +x (image rows grow towards -y).
        forward: distance from the centre to the tip, in pixels.
        half_base: half width of the base, in pixels.
    """
    theta = np.deg2rad(yaw)
    fcol, frow = np.cos(theta), -np.sin(theta)
    rcol, rrow = -frow, fcol
    tip = np.array([col + forward * fcol, row + forward * frow])
    base = np.array([col - 0.5 * forward * fcol, row - 0.5 * forward * frow])
    corners = np.stack(
        [tip, base + half_base * np.array([rcol, rrow]), base - half_base * np.array([rcol, rrow])]
    )

    h, w = frame.shape[:2]
    cmin = max(int(np.floor(corners[:, 0].min())), 0)
    cmax = min(int(np.ceil(corners[:, 0].max())), w - 1)
    rmin = max(int(np.floor(corners[:, 1].min())), 0)
    rmax = min(int(np.ceil(corners[:, 1].max())), h - 1)
    if cmin > cmax or rmin > rmax:
        return
    cc, rr = np.meshgrid(np.arange(cmin, cmax + 1), np.arange(rmin, rmax + 1))
    # A pixel is inside when the three edge functions do not disagree in sign (either winding).
    edges = []
    for a, b in ((0, 1), (1, 2), (2, 0)):
        ax, ay = corners[a]
        bx, by = corners[b]
        edges.append((bx - ax) * (rr - ay) - (by - ay) * (cc - ax))
    d1, d2, d3 = edges
    negative = (d1 < 0) | (d2 < 0) | (d3 < 0)
    positive = (d1 > 0) | (d2 > 0) | (d3 > 0)
    inside = ~(negative & positive)
    along = (cc - col) * fcol + (rr - row) * frow
    is_tip = inside & (along >= forward - TRIANGLE_TIP_FRACTION * 1.5 * forward)
    window = frame[rmin : rmax + 1, cmin : cmax + 1]
    window[inside & ~is_tip] = BODY_COLOR
    window[is_tip] = TIP_COLOR


class TopDownRenderer:
    """Renders the top-down view of one map.

    Args:
        mask: walkable mask of the map.
        marker: ``"dot"`` (a red disc: position only, the ADoom dataset's marker) or
            ``"triangle_bluetip"`` (a red triangle with a blue tip: position and heading).
        marker_scale: multiplier on the marker's pixel size.
        out_size: ``(width, height)`` of the rendered frame.
    """

    def __init__(
        self,
        mask: WalkableMask,
        marker: str = "dot",
        marker_scale: float = 1.0,
        out_size: tuple[int, int] = (320, 240),
    ) -> None:
        if marker not in MARKERS:
            raise ValueError(f"marker must be one of {MARKERS}, got {marker!r}")
        if marker_scale <= 0:
            raise ValueError(f"marker_scale must be positive, got {marker_scale!r}")
        out_w, out_h = int(out_size[0]), int(out_size[1])
        if out_w <= 0 or out_h <= 0:
            raise ValueError(f"out_size must be positive, got {out_size!r}")
        self.marker = marker
        self.marker_scale = float(marker_scale)
        self.out_size = (out_w, out_h)

        grid = np.asarray(mask.mask, dtype=bool)
        h, w = grid.shape
        self._xmin, self._ymin = float(mask.xmin), float(mask.ymin)
        self._xmax = self._xmin + w / mask.ppu
        self._ymax = self._ymin + h / mask.ppu
        # Nearest-neighbour stretch: output pixel centres mapped back onto the grid.
        col_src = np.floor((np.arange(out_w) + 0.5) / out_w * w).astype(np.intp).clip(0, w - 1)
        row_src = np.floor((np.arange(out_h) + 0.5) / out_h * h).astype(np.intp).clip(0, h - 1)
        stretched = grid[np.ix_(row_src, col_src)]
        self._background = np.where(stretched[..., None], np.uint8(255), np.uint8(0)).repeat(
            3, axis=2
        )

    @property
    def frame_size(self) -> tuple[int, int]:
        """``(height, width)`` of the rendered frames."""
        return self.out_size[1], self.out_size[0]

    def pixel(self, x: float, y: float) -> tuple[int, int]:
        """Output pixel ``(row, col)`` of the marker centre for a world position."""
        out_w, out_h = self.out_size
        # Python's round (half to even) on float64, as the dataset frames were drawn.
        col = int(round((x - self._xmin) / (self._xmax - self._xmin) * out_w - 0.5))
        row = int(round((self._ymax - y) / (self._ymax - self._ymin) * out_h - 0.5))
        return row, col

    def render(
        self,
        x: Union[float, Sequence[float]],
        y: Optional[float] = None,
        yaw: Optional[float] = None,
    ) -> np.ndarray:
        """Draw the view for one pose, given as ``render(pose)`` or ``render(x, y, yaw)``.

        Args:
            x: world x, or a whole pose ``(x, y)`` / ``(x, y, yaw)`` such as ``env.pose()``.
            y: world y (omitted when ``x`` is a pose).
            yaw: heading in degrees; required by the triangle marker, ignored by the dot.

        Returns:
            ``(height, width, 3)`` uint8 RGB frame (a new array).
        """
        if y is None:
            pose = tuple(x)
            x, y = pose[0], pose[1]
            yaw = pose[2] if len(pose) > 2 else None
        row, col = self.pixel(float(x), float(y))
        frame = self._background.copy()
        if self.marker == "dot":
            stamp_dot(frame, row, col, DOT_RADIUS * self.marker_scale)
        else:
            if yaw is None:
                raise ValueError("the triangle marker needs the heading (yaw)")
            stamp_triangle(
                frame,
                row,
                col,
                float(yaw),
                TRIANGLE_FORWARD * self.marker_scale,
                TRIANGLE_HALF_BASE * self.marker_scale,
            )
        return frame

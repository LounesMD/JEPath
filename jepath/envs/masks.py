"""Walkable masks: the floor plan of a map as a boolean grid.

A mask marks the cells the agent's centre can stand on. It serves the top-down view (ADoom), the
shortest-path geodesic behind SPL, the data collector and the pair builder. One ``.npz`` file per
map holds the grid and its world-to-pixel transform.

Grid convention: row 0 is the map's largest ``y`` (north up), column 0 its smallest ``x``;
``ppu`` is the number of pixels per world unit (0.25: one cell is 4 x 4 world units).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Union

import numpy as np

#: Clearance, in world units, used by default when a pose must be safely inside free space.
SAFE_RADIUS = 24.0


@dataclass(frozen=True)
class WalkableMask:
    """Boolean floor plan of one map with its world <-> pixel transform.

    Attributes:
        mask: ``(h, w)`` bool, True where the agent's centre can stand.
        xmin, ymin: world coordinates of the grid's lower-left corner.
        ppu: pixels per world unit.
        name: map name.
    """

    mask: np.ndarray
    xmin: float
    ymin: float
    ppu: float
    name: str = ""

    @property
    def h(self) -> int:
        return int(self.mask.shape[0])

    @property
    def w(self) -> int:
        return int(self.mask.shape[1])

    def world_to_pixel(self, x: float, y: float) -> tuple[int, int]:
        """World ``(x, y)`` -> grid ``(column, row)`` (truncating, as the masks were built)."""
        return int((x - self.xmin) * self.ppu), self.h - 1 - int((y - self.ymin) * self.ppu)

    def pixel_to_world(self, col: int, row: int) -> tuple[float, float]:
        """Grid ``(column, row)`` -> world coordinates of the cell's minimum corner."""
        return self.xmin + col / self.ppu, self.ymin + (self.h - 1 - row) / self.ppu

    def contains(self, x: float, y: float) -> bool:
        """Whether ``(x, y)`` falls inside the grid window."""
        col, row = self.world_to_pixel(x, y)
        return 0 <= col < self.w and 0 <= row < self.h

    def is_walkable(self, x: float, y: float) -> bool:
        """Whether the cell under ``(x, y)`` is free."""
        col, row = self.world_to_pixel(x, y)
        return 0 <= col < self.w and 0 <= row < self.h and bool(self.mask[row, col])

    def is_safe(self, x: float, y: float, radius: float = SAFE_RADIUS) -> bool:
        """Whether the square of half-side ``radius`` (world units, rounded up to cells) around
        ``(x, y)`` is free."""
        r = int(np.ceil(radius * self.ppu)) + 1
        col, row = self.world_to_pixel(x, y)
        if not (r <= col < self.w - r and r <= row < self.h - r):
            return False
        return bool(self.mask[row - r : row + r + 1, col - r : col + r + 1].all())


def save_mask(mask: WalkableMask, path: Union[str, Path]) -> Path:
    """Write a mask as a compressed ``.npz`` (grid + transform)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        mask=np.asarray(mask.mask, dtype=bool),
        xmin=np.float64(mask.xmin),
        ymin=np.float64(mask.ymin),
        ppu=np.float64(mask.ppu),
        name=np.str_(mask.name),
    )
    return path


def load_mask(path: Union[str, Path]) -> WalkableMask:
    """Read a mask written by :func:`save_mask`."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"no walkable mask at {path}")
    with np.load(path) as data:
        return WalkableMask(
            mask=np.asarray(data["mask"], dtype=bool),
            xmin=float(data["xmin"]),
            ymin=float(data["ymin"]),
            ppu=float(data["ppu"]),
            name=str(data["name"]),
        )

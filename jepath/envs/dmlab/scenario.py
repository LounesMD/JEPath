"""DeepMind Lab scenarios: the parameters of one generated maze, stored as a small yaml file.

A scenario names one maze of the maze generator of DeepMind Lab (its seed, size, rooms and
generator preset, which together decide the layout), the kinematics that make one action
comparable with a ViZDoom one (engine rate, engine ticks per action, look speed) and the frame
size. The maze is built by the Lua level :data:`LEVEL_NAME` in :data:`LEVEL_DIR`, shipped with
this package. Nothing here imports ``deepmind_lab``.

Example (``benchmark/dmlab/scenarios/dmu9x9_01.yaml``)::

    engine: dmlab
    name: dmu9x9_01
    maze_seed: 60029558
    maze_width: 9
    ...
"""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path
from typing import Union

import numpy as np
import yaml

from jepath.envs.masks import WalkableMask

#: Folder of the Lua level (passed to the engine as its level directory).
LEVEL_DIR = Path(__file__).resolve().parent / "levels"
#: Name of the Lua level that generates and serves the maze.
LEVEL_NAME = "nav_maze_gen"

#: Texture themes that draw every wall and floor. The engine's other themes are refused:
#: invisible walls hide the geometry, the remaining two are task-specific.
TEXTURE_SETS = ("MISHMASH", "TRON", "MINESWEEPER", "TETRIS", "GO", "PACMAN")

#: How the maze generator is called:
#:
#: * ``default``: the engine's own options, notably ``simplify=true``, which fills part of the
#:   maze with solid blocks;
#: * ``unsimplified`` (every benchmark maze): ``simplify=false`` and ``maxVariations=1``, i.e.
#:   corridors and rooms, and ONE floor / wall texture pair shared by all the rooms of a maze.
MAZE_STYLES = ("default", "unsimplified")

_ENGINE_KEY = "engine"
_ENGINE = "dmlab"


@dataclasses.dataclass(frozen=True)
class DMLabScenario:
    """One generated maze and the constants an environment is built with.

    ``maze_seed``, the six generator parameters and ``maze_style`` decide the layout: the level
    generates the maze once from ``maze_seed`` (never from the engine's per-episode seed).

    Attributes:
        name: scenario name (``dmu9x9_01``); the mask and pairs files carry it.
        maze_seed: seed of the maze generator.
        maze_width, maze_height: size in cells, odd and at least 5 (walls included).
        room_count: MAXIMUM number of rooms the generator places.
        room_min_size, room_max_size: room side in cells.
        extra_connection_probability: probability of extra openings between corridors.
        maze_style: generator preset, one of :data:`MAZE_STYLES`.
        texture_set: texture theme, one of :data:`TEXTURE_SETS`.
        fps: engine physics rate in ticks per second (one tick advances the game by 16 ms).
        frame_skip: engine ticks per action.
        look_px: look speed of a turn button, in pixels per tick (22 px x 12 ticks ~ 27.9 deg).
        obs_width, obs_height: frame size in pixels.
        cell_units: side of one maze cell in world units (DeepMind Lab's own: 100).
    """

    name: str
    maze_seed: int
    maze_width: int = 15
    maze_height: int = 15
    room_count: int = 4
    room_min_size: int = 3
    room_max_size: int = 5
    extra_connection_probability: float = 0.0
    maze_style: str = "default"
    texture_set: str = "MISHMASH"
    fps: int = 60
    frame_skip: int = 12
    look_px: int = 22
    obs_width: int = 320
    obs_height: int = 240
    cell_units: float = 100.0

    def __post_init__(self) -> None:
        def fail(message: str) -> None:
            raise ValueError(f"scenario {self.name!r}: {message}")

        for key in ("maze_width", "maze_height"):
            value = getattr(self, key)
            if value < 5 or value % 2 != 1:
                fail(f"{key}={value!r} must be odd and >= 5 (the generator needs odd sizes)")
        if self.room_count < 1:
            fail(f"room_count={self.room_count!r} must be >= 1")
        if self.room_min_size < 1:
            fail(f"room_min_size={self.room_min_size!r} must be >= 1")
        if self.room_max_size < self.room_min_size:
            fail(f"room_max_size={self.room_max_size!r} must be >= room_min_size")
        if not 0.0 <= self.extra_connection_probability <= 1.0:
            fail(
                f"extra_connection_probability={self.extra_connection_probability!r} not in [0, 1]"
            )
        if self.fps <= 0:
            fail(f"fps={self.fps!r} must be > 0")
        if self.frame_skip < 1:
            fail(f"frame_skip={self.frame_skip!r} must be >= 1")
        if self.look_px < 1:
            fail(f"look_px={self.look_px!r} must be >= 1")
        if self.texture_set not in TEXTURE_SETS:
            fail(f"texture_set={self.texture_set!r}, expected one of {TEXTURE_SETS}")
        if self.maze_style not in MAZE_STYLES:
            fail(f"maze_style={self.maze_style!r}, expected one of {MAZE_STYLES}")

    def lab_config(self) -> dict[str, str]:
        """The configuration strings the Lua level reads (every value is a string there)."""
        config = {
            "mazeSeed": str(self.maze_seed),
            "mazeWidth": str(self.maze_width),
            "mazeHeight": str(self.maze_height),
            "roomCount": str(self.room_count),
            "roomMinSize": str(self.room_min_size),
            "roomMaxSize": str(self.room_max_size),
            "extraConnectionProbability": str(self.extra_connection_probability),
            "textureSet": self.texture_set,
        }
        # The level's own default is "default": the key is sent only for another style.
        if self.maze_style != "default":
            config["mazeStyle"] = self.maze_style
        return config


_FIELD_NAMES = frozenset(field.name for field in dataclasses.fields(DMLabScenario))


def load_scenario(path: Union[str, Path]) -> DMLabScenario:
    """Read a scenario file.

    The file must carry ``engine: dmlab``; an unknown key is an error (a typo would otherwise
    silently build another maze).
    """
    path = Path(path)
    data = yaml.safe_load(path.read_text())
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a yaml mapping at the top level")
    if data.get(_ENGINE_KEY) != _ENGINE:
        raise ValueError(
            f"{path}: missing or wrong top-level '{_ENGINE_KEY}: {_ENGINE}' "
            f"(got {data.get(_ENGINE_KEY)!r})"
        )
    fields = {key: value for key, value in data.items() if key != _ENGINE_KEY}
    unknown = sorted(set(fields) - _FIELD_NAMES)
    if unknown:
        raise ValueError(f"{path}: unknown scenario key(s): {unknown}")
    return DMLabScenario(**fields)


def write_scenario(scenario: DMLabScenario, path: Union[str, Path]) -> Path:
    """Write a scenario file, ``engine`` first, then the fields in declaration order."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {_ENGINE_KEY: _ENGINE, **dataclasses.asdict(scenario)}
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    return path


# ------------------------------------------------------------------------------- maze geometry


def layout_to_free_cells(layout: str) -> np.ndarray:
    """Floor cells of the engine's ASCII maze.

    The engine draws a wall as ``*``, a floor cell as a space and a spawn cell as ``P``.

    Returns:
        ``(H, W)`` bool, True for floor and spawn cells; row 0 is the TOP line of the drawing.
    """
    rows = [line for line in layout.replace("\r", "").split("\n") if line != ""]
    if not rows:
        raise ValueError("empty maze layout")
    for i, line in enumerate(rows):
        if len(line) != len(rows[0]):
            raise ValueError(
                f"maze layout row {i + 1} has {len(line)} cells, expected {len(rows[0])}"
            )
    return np.array([[ch in (" ", "P") for ch in line] for line in rows], dtype=bool)


def cell_to_world(row: int, col: int, n_rows: int, cell: float = 100.0) -> tuple[float, float]:
    """Centre ``(x, y)`` of a 1-indexed cell (row 1 = the top line), in world units.

    ``x = (col - 1) * cell + cell / 2`` and ``y = (n_rows - row) * cell + cell / 2``: y grows
    upward, toward row 1.
    """
    return (col - 1) * cell + cell / 2.0, (n_rows - row) * cell + cell / 2.0


def world_to_cell(x: float, y: float, n_rows: int, cell: float = 100.0) -> tuple[int, int]:
    """1-indexed ``(row, col)`` of the cell holding ``(x, y)``; inverse of :func:`cell_to_world`.

    A cell is half-open ``[lo, hi)`` on each axis, so a point exactly on a shared face belongs to
    the cell above / to the right. No clamping: a point outside the maze gives indices outside
    ``[1, n_rows] x [1, n_cols]``.
    """
    return n_rows - int(math.floor(y / cell)), int(math.floor(x / cell)) + 1


def is_walkable_box(
    free: np.ndarray, x: float, y: float, half_width: float, cell: float = 100.0
) -> bool:
    """Whether the square ``[x - hw, x + hw] x [y - hw, y + hw]`` fits in the maze.

    The square must lie inside ``[0, W * cell] x [0, H * cell]`` (touching the border is inside)
    and overlap no wall cell strictly: an edge exactly on a wall face or corner passes.

    Args:
        free: ``(H, W)`` floor cells, as returned by :func:`layout_to_free_cells`.
        x, y: centre of the square, world units.
        half_width: half side of the square, world units.
        cell: side of a maze cell, world units.
    """
    n_rows, n_cols = free.shape
    x0, x1, y0, y1 = x - half_width, x + half_width, y - half_width, y + half_width
    if not all(math.isfinite(v) for v in (x0, x1, y0, y1)):
        return False
    if x0 < 0.0 or y0 < 0.0 or x1 > n_cols * cell or y1 > n_rows * cell:
        return False
    # Candidate cells widened by one so that rounding at a face cannot drop a cell; the strict
    # overlap test below decides.
    c_lo = max(int(math.floor(x0 / cell)) - 1, 0)
    c_hi = min(int(math.ceil(x1 / cell)) + 1, n_cols)
    r_lo = max(n_rows - int(math.ceil(y1 / cell)) - 1, 0)
    r_hi = min(n_rows - int(math.floor(y0 / cell)) + 1, n_rows)
    cols = np.arange(c_lo, c_hi)
    rows = np.arange(r_lo, r_hi)
    col_hit = (cols * cell < x1) & ((cols + 1) * cell > x0)
    # 0-indexed row r (from the top) spans y in [(H - 1 - r) * cell, (H - r) * cell].
    row_hit = ((n_rows - 1 - rows) * cell < y1) & ((n_rows - rows) * cell > y0)
    return bool(free[np.ix_(rows[row_hit], cols[col_hit])].all())


def build_mask(free: np.ndarray, name: str, cell: float = 100.0, ppu: float = 0.25) -> WalkableMask:
    """The walkable mask of a maze: its floor cells rasterised at ``ppu`` pixels per unit.

    The grid covers ``[0, W * cell] x [0, H * cell]`` (``xmin = ymin = 0``); a pixel is free when
    the world point of its minimum corner falls in a floor cell. The agent's body is not eroded
    from the floor (as for the PADoom masks).

    Args:
        free: ``(H, W)`` floor cells (:func:`layout_to_free_cells`).
        name: scenario name stored with the mask.
        cell: side of a maze cell, world units.
        ppu: pixels per world unit.
    """
    n_rows, n_cols = free.shape
    h = int(math.ceil(n_rows * cell * ppu))
    w = int(math.ceil(n_cols * cell * ppu))
    grid = np.zeros((h, w), dtype=bool)
    for py in range(h):
        wy = (h - 1 - py) / ppu
        for px in range(w):
            row, col = world_to_cell(px / ppu, wy, n_rows, cell)
            if 1 <= row <= n_rows and 1 <= col <= n_cols:
                grid[py, px] = free[row - 1, col - 1]
    return WalkableMask(mask=grid, xmin=0.0, ymin=0.0, ppu=ppu, name=name)


def check_mask(scenario: DMLabScenario, mask: WalkableMask) -> None:
    """Refuse a mask that cannot belong to ``scenario`` (name, window or cell grid).

    The layout itself is checked against the running engine by
    :meth:`jepath.envs.dmlab.DMLabNavEnv.check_mask`.
    """
    expected_shape = (
        int(math.ceil(scenario.maze_height * scenario.cell_units * mask.ppu)),
        int(math.ceil(scenario.maze_width * scenario.cell_units * mask.ppu)),
    )
    problems = []
    if mask.name != scenario.name:
        problems.append(f"it is named {mask.name!r}")
    if mask.xmin != 0.0 or mask.ymin != 0.0:
        problems.append(f"its window starts at ({mask.xmin}, {mask.ymin}), not (0, 0)")
    if mask.mask.shape != expected_shape:
        problems.append(f"its grid is {mask.mask.shape}, the maze needs {expected_shape}")
    if problems:
        raise ValueError(
            f"the mask does not describe scenario {scenario.name!r}: " + "; ".join(problems)
        )

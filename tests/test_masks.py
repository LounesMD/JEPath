"""Walkable masks (``jepath.envs.masks``) and the shipped PADoom map / mask assets."""

from __future__ import annotations

import hashlib
import re

import numpy as np
import pytest
import yaml

from jepath.config import REPO_ROOT
from jepath.envs.actions import NAV_BUTTONS
from jepath.envs.masks import WalkableMask, load_mask, save_mask

PADOOM = REPO_ROOT / "benchmark" / "padoom"
MAPS = [f"MAP{i:03d}" for i in range(1, 101)]


def small_mask() -> WalkableMask:
    grid = np.zeros((5, 4), dtype=bool)
    grid[1:4, 1:3] = True
    return WalkableMask(mask=grid, xmin=-8.0, ymin=-12.0, ppu=0.25, name="toy")


def test_world_to_pixel_truncates_toward_zero() -> None:
    mask = small_mask()
    assert mask.world_to_pixel(-8.0, -12.0) == (0, 4)
    assert mask.world_to_pixel(-4.0, -8.0) == (1, 3)
    # Up to one cell left of / below the grid still maps to column 0 / the last row: int()
    # truncates toward zero, as the masks and the benchmark geodesics were computed.
    assert mask.world_to_pixel(-11.9, -15.9) == (0, 4)
    assert mask.world_to_pixel(-12.1, -12.0) == (-1, 4)


def test_pixel_to_world_is_the_cell_min_corner() -> None:
    mask = small_mask()
    assert mask.pixel_to_world(0, 4) == (-8.0, -12.0)
    assert mask.pixel_to_world(2, 0) == (0.0, 4.0)
    for col in range(mask.w):
        for row in range(mask.h):
            assert mask.world_to_pixel(*mask.pixel_to_world(col, row)) == (col, row)


def test_walkable_and_contains() -> None:
    mask = small_mask()
    assert mask.is_walkable(-4.0, -8.0)
    assert not mask.is_walkable(-8.0, -12.0)
    assert not mask.is_walkable(100.0, 0.0)
    assert mask.contains(-8.0, -12.0) and not mask.contains(-12.1, -12.0)


def test_is_safe_tests_a_square_window() -> None:
    grid = np.ones((40, 40), dtype=bool)
    grid[20, 30] = False
    mask = WalkableMask(mask=grid, xmin=0.0, ymin=0.0, ppu=0.25)
    # Default radius 24 units -> ceil(24 * 0.25) + 1 = 7 cells on each side of the cell.
    assert mask.is_safe(*mask.pixel_to_world(20, 20))
    assert not mask.is_safe(*mask.pixel_to_world(23, 20))  # the blocked cell is 7 columns away
    assert mask.is_safe(*mask.pixel_to_world(22, 20))  # 8 columns away
    assert mask.is_safe(*mask.pixel_to_world(23, 20), radius=16.0)  # 5 cells
    # Cells within the window's reach of the grid border are never safe.
    assert not mask.is_safe(*mask.pixel_to_world(6, 20))
    assert mask.is_safe(*mask.pixel_to_world(7, 20))


def test_save_load_round_trip(tmp_path) -> None:
    mask = small_mask()
    path = save_mask(mask, tmp_path / "sub" / "toy.npz")
    loaded = load_mask(path)
    assert loaded.mask.dtype == bool
    assert np.array_equal(loaded.mask, mask.mask)
    assert (loaded.xmin, loaded.ymin, loaded.ppu, loaded.name) == (-8.0, -12.0, 0.25, "toy")


def test_missing_mask_raises(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        load_mask(tmp_path / "nothing.npz")


# ------------------------------------------------------------------ shipped assets


def test_manifest_covers_maps_and_masks() -> None:
    entries = {}
    for line in (PADOOM / "MANIFEST.sha256").read_text().splitlines():
        digest, rel = line.split("  ", 1)
        entries[rel] = digest
    expected = {f"maps/{m}.{ext}" for m in MAPS for ext in ("wad", "cfg")}
    expected |= {f"masks/{m}.npz" for m in MAPS}
    on_disk = {
        p.relative_to(PADOOM).as_posix()
        for sub in ("maps", "masks")
        for p in (PADOOM / sub).iterdir()
    }
    assert set(entries) == expected == on_disk
    for rel, digest in entries.items():
        assert hashlib.sha256((PADOOM / rel).read_bytes()).hexdigest() == digest, rel


@pytest.mark.parametrize("name", MAPS)
def test_shipped_mask(name: str) -> None:
    mask = load_mask(PADOOM / "masks" / f"{name}.npz")
    assert mask.name == name
    assert mask.mask.dtype == bool and mask.mask.ndim == 2
    assert mask.ppu == 0.25
    assert 285 <= mask.h <= 704 and 256 <= mask.w <= 666
    assert 39_052 <= int(mask.mask.sum()) <= 91_652


@pytest.mark.parametrize("name", MAPS)
def test_shipped_cfg(name: str) -> None:
    text = (PADOOM / "maps" / f"{name}.cfg").read_text()
    assert text.splitlines()[0] == f"doom_scenario_path = {name}.wad"
    assert re.search(r"^doom_map = MAP01$", text, re.M)
    block = re.search(r"available_buttons\s*=\s*\{([^}]*)\}", text).group(1)
    assert tuple(block.split()) == NAV_BUTTONS
    assert (PADOOM / "maps" / f"{name}.wad").read_bytes()[:4] == b"PWAD"


def test_benchmark_descriptor() -> None:
    spec = yaml.safe_load((PADOOM / "benchmark.yaml").read_text())
    assert spec["engine"] == "vizdoom"
    assert spec["splits"]["seen"] == MAPS[:50]
    assert spec["splits"]["unseen"] == MAPS[50:]
    for name in MAPS:
        assert (PADOOM / spec["maps"].format(map=name)).is_file()
        assert (PADOOM / spec["masks"].format(map=name)).is_file()
    assert set(spec["pair_sets"]) == {"seen_normal", "seen_hard", "unseen_normal", "unseen_hard"}
    for set_name, pair_set in spec["pair_sets"].items():
        assert pair_set["split"] == set_name.split("_")[0]
        assert pair_set["pairs"] == f"pairs/{set_name}/{{map}}.txt"
        assert pair_set["max_replans"] == 6 and pair_set["frame_skip"] == 4


def test_map_configs_are_plain_ascii() -> None:
    """The map configs carry no non-ASCII character and name no internal symbol."""
    for cfg in sorted((PADOOM / "maps").glob("MAP*.cfg")):
        text = cfg.read_bytes().decode("ascii")  # a non-ASCII byte raises
        assert "BUTTON_SETS" not in text, cfg.name

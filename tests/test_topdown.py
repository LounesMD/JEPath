"""The top-down (ADoom) renderer."""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from jepath.config import REPO_ROOT
from jepath.envs.masks import WalkableMask, load_mask
from jepath.envs.topdown import TopDownRenderer

RED = np.array([255, 0, 0], dtype=np.uint8)
BLUE = np.array([0, 0, 255], dtype=np.uint8)


def open_mask(h: int = 120, w: int = 160) -> WalkableMask:
    """A fully walkable 4-unit grid spanning x in [0, 4w), y in [0, 4h)."""
    return WalkableMask(mask=np.ones((h, w), dtype=bool), xmin=0.0, ymin=0.0, ppu=0.25)


def count(frame: np.ndarray, colour: np.ndarray) -> int:
    return int((frame == colour).all(-1).sum())


def test_background_is_the_stretched_mask() -> None:
    grid = np.zeros((3, 2), dtype=bool)
    grid[0, 1] = True  # north-east cell
    renderer = TopDownRenderer(WalkableMask(grid, 0.0, 0.0, 0.25), out_size=(4, 6))
    # Put the dot far outside so that only the background remains.
    frame = renderer.render(1e6, 1e6)
    assert frame.shape == (6, 4, 3) and frame.dtype == np.uint8
    expected = np.zeros((6, 4), dtype=np.uint8)
    expected[0:2, 2:4] = 255
    assert np.array_equal(frame[..., 0], expected)
    assert np.array_equal(frame[..., 1], frame[..., 2])


def test_dot_marker() -> None:
    renderer = TopDownRenderer(open_mask(), marker="dot", out_size=(320, 240))
    frame = renderer.render(320.0, 240.0)
    assert count(frame, RED) == 69  # radius 4.5 px
    rows, cols = np.nonzero((frame == RED).all(-1))
    assert (rows.mean(), cols.mean()) == (120.0, 160.0)
    assert renderer.pixel(320.0, 240.0) == (120, 160)
    # The heading does not change the dot.
    assert np.array_equal(frame, renderer.render(320.0, 240.0, 123.0))
    big = TopDownRenderer(open_mask(), marker="dot", marker_scale=2.0).render(320.0, 240.0)
    assert count(big, RED) > 3 * count(frame, RED)


def test_marker_clipped_at_the_border_and_absent_outside() -> None:
    renderer = TopDownRenderer(open_mask())
    corner = renderer.render(0.0, 0.0)
    assert 0 < count(corner, RED) < 69
    assert count(renderer.render(-100.0, 200.0), RED) == 0


def test_pixel_uses_round_half_to_even() -> None:
    renderer = TopDownRenderer(open_mask(h=1, w=2), out_size=(2, 1))
    # (x - xmin) / extent * out_w - 0.5 = 0.5 -> round() gives 0 (half to even).
    assert renderer.pixel(4.0, 2.0)[1] == 0
    assert renderer.pixel(4.0001, 2.0)[1] == 1


def test_triangle_bluetip_points_along_the_heading() -> None:
    renderer = TopDownRenderer(open_mask(), marker="triangle_bluetip")
    east = renderer.render(320.0, 240.0, 0.0)
    north = renderer.render(320.0, 240.0, 90.0)
    for frame in (east, north):
        assert count(frame, RED) > 0 and count(frame, BLUE) > 0
    blue_cols = np.nonzero((east == BLUE).all(-1))[1]
    red_cols = np.nonzero((east == RED).all(-1))[1]
    assert blue_cols.mean() > red_cols.mean()  # tip to the east (larger columns)
    blue_rows = np.nonzero((north == BLUE).all(-1))[0]
    red_rows = np.nonzero((north == RED).all(-1))[0]
    assert blue_rows.mean() < red_rows.mean()  # tip to the north (smaller rows)
    with pytest.raises(ValueError):
        renderer.render(320.0, 240.0)


def test_render_accepts_a_pose() -> None:
    renderer = TopDownRenderer(open_mask(), marker="triangle_bluetip")
    assert np.array_equal(renderer.render((100.0, 50.0, 30.0)), renderer.render(100.0, 50.0, 30.0))


def test_arguments_are_checked() -> None:
    with pytest.raises(ValueError):
        TopDownRenderer(open_mask(), marker="arrow")
    with pytest.raises(ValueError):
        TopDownRenderer(open_mask(), marker_scale=0.0)
    with pytest.raises(ValueError):
        TopDownRenderer(open_mask(), out_size=(0, 240))


def test_padoom_reference_frame() -> None:
    """MAP001 with the agent at the origin: the reference frame of the ADoom renderer."""
    mask = load_mask(REPO_ROOT / "benchmark" / "padoom" / "masks" / "MAP001.npz")
    renderer = TopDownRenderer(mask)
    assert renderer.frame_size == (240, 320)
    frame = renderer.render(0.0, 0.0, 0.0)
    assert hashlib.md5(frame.tobytes()).hexdigest() == "ed23fbb181bbbce2d1b05bd61d49f1f4"
    assert count(frame, RED) == 69

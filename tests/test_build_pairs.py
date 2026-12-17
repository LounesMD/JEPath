"""The evaluation-pair builder (scripts/build_eval_pairs.py).

Fast tests use synthetic routes and masks and the route records of tests/data/routes. Tests
marked ``engine`` roll the Hard-set baselines in ViZDoom on released pairs.
"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from jepath.data.routes import Route, route_files
from jepath.envs.masks import WalkableMask, load_mask
from jepath.planning.results import read_pairs

REPO = Path(__file__).resolve().parents[1]
PADOOM = REPO / "benchmark" / "padoom"


def load_script():
    spec = importlib.util.spec_from_file_location(
        "build_eval_pairs", REPO / "scripts" / "build_eval_pairs.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # its dataclasses look their module up
    spec.loader.exec_module(module)
    return module


bep = load_script()


def data_rows(path: Path) -> list[str]:
    return [line for line in path.read_text().splitlines() if line and not line.startswith("#")]


def walled_room() -> WalkableMask:
    """A 600 x 600 room with a wall from the west side to x = +100 at y in [-20, 20]."""
    grid = np.zeros((150, 150), dtype=bool)
    grid[5:-5, 5:-5] = True
    grid[70:80, 5:100] = False
    return WalkableMask(grid, xmin=-300.0, ymin=-300.0, ppu=0.25, name="room")


def test_numpy_stream_golden() -> None:
    """The random baseline's action stream (NumPy's Generator) is part of the Hard sets."""
    rng = np.random.default_rng([42, 0])
    assert rng.integers(0, 19, 8).tolist() == [1, 14, 12, 8, 8, 16, 1, 13]


def test_pair_row_format() -> None:
    poses = [[float(i), -2.5 * i, 10.0 * i] for i in range(16)]
    route = Route(poses, [1, 2, 10, 10] + [0] * 11)
    row = bep.pair_row(3, route, 4, 14, "episode_007.txt")
    assert row == (
        "003     +4.000   -10.000   +40.000    +14.000   -35.000  +140.000    4  14     +0.000"
        "    -0.000    +0.000    0    1,2,10,10  episode_007.txt"
    )


def test_goal_bearing_controller() -> None:
    assert bep.ACTION_OF[frozenset({"MOVE_FORWARD"})] == 10
    assert bep.goal_bearing(0.0, 0.0, 90.0, 0.0, 100.0) == pytest.approx(0.0)
    assert bep.goal_bearing(0.0, 0.0, 0.0, 0.0, 100.0) == pytest.approx(90.0)  # goal on the left
    expected = {0.0: 10, 30.0: 11, -30.0: 12, 100.0: 7, -100.0: 5, 170.0: 1, -170.0: 2}
    for bearing, action in expected.items():
        assert bep.ACTION_OF[bep.controller_buttons(bearing)] == action


def test_windows_need_a_blocked_line_and_a_detour() -> None:
    mask = walled_room()
    wall = bep.wall_distance_field(mask)
    # 14 poses going around the east end of the wall (y = -100 -> y = +100), then a straight run.
    around = [(-200.0 + 50 * i, -100.0, 0.0) for i in range(7)]
    around += [(150.0, -100.0 + 50 * i, 90.0) for i in range(1, 5)]
    around += [(150.0 - 50 * i, 100.0, 180.0) for i in range(1, 6)]
    route = Route(around, [10] * (len(around) - 1))
    windows = bep.passing_windows(route, mask, wall)
    assert windows and all(w.goal_idx - w.start_idx == 10 and w.start_idx >= 4 for w in windows)
    assert all(w.ratio >= 1.05 for w in windows)
    straight = Route([(-200.0 + 20 * i, -150.0, 0.0) for i in range(16)], [10] * 15)
    assert bep.passing_windows(straight, mask, wall) == []


def test_normal_cut_of_map001_routes(tmp_path) -> None:
    """The first 5 seen_normal routes of MAP001 give the first 4 shipped pairs, byte for byte."""
    files = route_files(REPO / "tests" / "data" / "routes" / "MAP001")
    mask = load_mask(PADOOM / "masks" / "MAP001.npz")
    cut = bep.cut_windows(files, mask, bep.PAIR_SETS["padoom"]["seen_normal"], None)
    shipped = data_rows(PADOOM / "pairs" / "seen_normal" / "MAP001.txt")
    assert cut.rows == shipped[:4]
    assert (cut.routes_read, cut.routes_total) == (5, 5)
    bep.write_cut(tmp_path, "MAP001", "seen_normal", cut)
    assert [p.idx for p in read_pairs(tmp_path / "MAP001.txt")] == [0, 1, 2, 3]


def test_most_separated_keeps_the_largest_spread_set() -> None:
    starts = np.array([[0.0, 0.0], [10.0, 0.0], [500.0, 0.0], [1000.0, 0.0], [0.0, 1000.0]])
    goals = starts + [0.0, 300.0]
    sep = bep.separation(starts, goals)
    assert np.isinf(np.diag(sep)).all()
    assert bep.most_separated(sep) == (0, 2, 3, 4)  # 1 is a near-copy of 0: the earlier one wins
    assert bep.most_separated(sep[:2, :2]) == (0,)  # no pair 160 apart: one route
    assert bep.most_separated(np.zeros((0, 0))) == ()


def test_medium_goal_is_three_quarters_of_the_route(tmp_path) -> None:
    mask = WalkableMask(np.ones((400, 400), dtype=bool), xmin=0.0, ymin=0.0, ppu=0.25)
    poses = [(20.0 + 40.0 * i, 100.0, 0.0) for i in range(30)]
    path = tmp_path / "episode_000.txt"
    bep.write_route(path, Route(poses, [10] * 29))
    long = bep.cut_routes([path], mask, bep.PAIR_SETS["procthor"]["long_horizon"])
    medium = bep.cut_routes([path], mask, bep.PAIR_SETS["procthor"]["medium_length"])
    (long_row,), (medium_row,) = long.rows, medium.rows
    assert long_row.split()[7:9] == ["4", "29"]
    assert medium_row.split()[7:9] == ["4", str(4 + math.floor(0.75 * 25 + 0.5))]  # 4 + 19


@pytest.mark.engine
@pytest.mark.parametrize("pair_idx", [0, 5])
def test_hard_certificates_of_seen_hard_map001(pair_idx: int) -> None:
    """Both baselines fail on a shipped Hard pair, with the closest approach of the tables."""
    pytest.importorskip("vizdoom")
    from jepath.envs import make_env

    folder = PADOOM / "pairs" / "seen_hard"
    pair = {p.idx: p for p in read_pairs(folder / "MAP001.txt")}[pair_idx]
    tables = {}
    for kind in ("random", "heuristic"):
        rows = [r.split("\t") for r in data_rows(folder / f"MAP001.{kind}.tsv")[1:]]
        tables[kind] = {int(r[0]): r[1:] for r in rows}
    mask = load_mask(PADOOM / "masks" / "MAP001.npz")
    with make_env(PADOOM / "maps" / "MAP001.cfg", seed=0) as env:
        random = bep.roll_random(env, pair.start, pair.goal, pair.idx)
        heuristic = bep.roll_goal_bearing(
            env, pair.start, pair.goal, mask, bep.wall_distance_field(mask)
        )
    for kind, outcome in (("random", random), ("heuristic", heuristic)):
        assert not outcome.solved and not outcome.refused
        assert [f"{outcome.min_dist:.3f}", str(outcome.min_step)] == tables[kind][pair.idx]


@pytest.mark.engine
def test_seen_normal_map001_from_scratch(tmp_path) -> None:
    """The whole recipe, routes collected in the engine: the shipped seen_normal/MAP001 rows."""
    pytest.importorskip("vizdoom")
    args = ["--benchmark", str(PADOOM), "--pairs", "seen_normal", "--maps", "MAP001", "--out",
            str(tmp_path)]  # fmt: skip
    assert bep.main(args) == 0
    assert len(route_files(tmp_path / "routes" / "normal" / "MAP001")) == 20
    shipped = PADOOM / "pairs" / "seen_normal" / "MAP001.txt"
    assert data_rows(tmp_path / "seen_normal" / "MAP001.txt") == data_rows(shipped)


def test_cli_refusals_and_benchmark_names(tmp_path) -> None:
    """A set or map that does not exist is refused up front; a name or a folder both work."""
    base = ["--benchmark", "padoom", "--out", str(tmp_path)]
    with pytest.raises(SystemExit, match="no pair set 'foo'"):
        bep.main([*base, "--pairs", "foo"])
    with pytest.raises(SystemExit, match="not maps of seen_normal"):
        bep.main([*base, "--pairs", "seen_normal", "--maps", "MAP083"])
    with pytest.raises(FileNotFoundError, match="no benchmark description"):
        bep.main(["--benchmark", "nope", "--pairs", "seen_normal", "--out", str(tmp_path)])
    with pytest.raises(SystemExit, match="no pair set"):  # a folder is accepted like a name
        bep.main(["--benchmark", str(PADOOM), "--out", str(tmp_path), "--pairs", "bar"])
    assert not any(tmp_path.iterdir())

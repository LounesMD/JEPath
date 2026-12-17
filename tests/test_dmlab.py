"""DeepMind Lab: maze geometry, scenarios, the shipped DMLab benchmark, and the adapter itself.

The helper, scenario and benchmark tests need neither DeepMind Lab nor a GPU. The tests marked
``engine`` build a maze and skip when ``deepmind_lab`` or the ``zip`` program is missing.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from jepath.envs import engine_of
from jepath.envs.actions import NAV_BUTTONS, NAV_TABLE, action_name
from jepath.envs.base import NavEnv, RestoreError
from jepath.envs.dmlab import DMLabNavEnv, load_scenario
from jepath.envs.dmlab.env import PLAYER_HALF_WIDTH, action_vector
from jepath.envs.dmlab.scenario import (
    build_mask,
    cell_to_world,
    check_mask,
    is_walkable_box,
    layout_to_free_cells,
    world_to_cell,
    write_scenario,
)
from jepath.envs.masks import load_mask
from jepath.metrics import geodesic

REPO = Path(__file__).resolve().parents[1]
BENCH = REPO / "benchmark" / "dmlab"
SPEC = yaml.safe_load((BENCH / "benchmark.yaml").read_text())
MAZES = SPEC["splits"]["seen"]

#: A 7 x 7 maze: walls around, one interior wall cell at (row 3, col 3), the spawn at (2, 2).
TOY_LAYOUT = "*******\n*P    *\n*  *  *\n*     *\n*     *\n*     *\n*******\n"


def read_rows(path: Path) -> list[list[str]]:
    return [
        line.split()
        for line in path.read_text().splitlines()
        if line.strip() and not line.startswith("#")
    ]


# ------------------------------------------------------------------------------ geometry


def test_layout_to_free_cells() -> None:
    free = layout_to_free_cells(TOY_LAYOUT)
    assert free.shape == (7, 7) and free.dtype == bool
    assert free[1, 1] and free[1, 2] and not free[2, 3] and not free[0].any()
    assert int(free.sum()) == 24
    with pytest.raises(ValueError, match="empty"):
        layout_to_free_cells("\n\n")
    with pytest.raises(ValueError, match="row 2"):
        layout_to_free_cells("***\n**\n")


def test_cell_world_round_trip() -> None:
    assert cell_to_world(1, 1, 9) == (50.0, 850.0)
    assert cell_to_world(9, 9, 9) == (850.0, 50.0)
    for row in range(1, 10):
        for col in range(1, 10):
            assert world_to_cell(*cell_to_world(row, col, 9), 9) == (row, col)
    # A point on a shared face belongs to the cell above / to the right.
    assert world_to_cell(100.0, 100.0, 9) == (8, 2)
    assert world_to_cell(-1.0, 950.0, 9) == (0, 0)


def test_is_walkable_box() -> None:
    free = layout_to_free_cells(TOY_LAYOUT)
    # Cell (2, 2) spans x in [100, 200], y in [500, 600]; its left neighbour is a wall.
    assert is_walkable_box(free, 150.0, 550.0, PLAYER_HALF_WIDTH)
    assert is_walkable_box(free, 116.0, 550.0, PLAYER_HALF_WIDTH)  # exact touch passes
    assert not is_walkable_box(free, 115.9, 550.0, PLAYER_HALF_WIDTH)
    # The interior wall cell (3, 4) spans x in [300, 400], y in [400, 500].
    assert not is_walkable_box(free, 350.0, 450.0, 0.0)
    assert is_walkable_box(free, 250.0, 450.0, 50.0)
    assert not is_walkable_box(free, 250.0, 450.0, 50.1)
    assert not is_walkable_box(free, math.nan, 450.0, 1.0)
    assert not is_walkable_box(free, -1.0, 450.0, 0.0)


def test_build_mask_rasterises_cells() -> None:
    free = layout_to_free_cells(TOY_LAYOUT)
    mask = build_mask(free, "toy")
    assert mask.mask.shape == (175, 175) and (mask.xmin, mask.ymin, mask.ppu) == (0.0, 0.0, 0.25)
    assert int(mask.mask.sum()) == 24 * 25 * 25
    for row in range(1, 8):
        for col in range(1, 8):
            x, y = cell_to_world(row, col, 7)
            assert mask.is_walkable(x, y) == bool(free[row - 1, col - 1])


# ------------------------------------------------------------------------------ actions


def test_action_vectors_follow_the_button_semantics() -> None:
    assert action_vector(NAV_TABLE[0], 22).tolist() == [0] * 7
    expected = {  # look (+ = turn right), strafe (+ = right), move (+ = forward)
        "TURN_LEFT": (-22, 0, 0),
        "TURN_RIGHT": (22, 0, 0),
        "MOVE_RIGHT": (0, 1, 0),
        "MOVE_LEFT": (0, -1, 0),
        "MOVE_BACKWARD": (0, 0, -1),
        "MOVE_FORWARD": (0, 0, 1),
    }
    for action, row in enumerate(NAV_TABLE):
        look = sum(expected[b][0] for b in action_name(action).split("+") if b in expected)
        strafe = sum(expected[b][1] for b in action_name(action).split("+") if b in expected)
        move = sum(expected[b][2] for b in action_name(action).split("+") if b in expected)
        vector = action_vector(row, 22)
        assert vector.dtype == np.intc
        assert vector.tolist() == [look, 0, strafe, move, 0, 0, 0], action
    assert len(NAV_BUTTONS) == 6 and NAV_TABLE.shape == (19, 6)


# ------------------------------------------------------------------------------ scenarios


def test_shipped_scenarios_load() -> None:
    assert len(MAZES) == 50
    for maze in MAZES:
        path = BENCH / "scenarios" / f"{maze}.yaml"
        assert engine_of(path) == "dmlab"
        scenario = load_scenario(path)
        size = 9 if maze.startswith("dmu9x9") else 11
        assert scenario.name == maze
        assert (scenario.maze_width, scenario.maze_height) == (size, size)
        assert (scenario.maze_style, scenario.texture_set) == ("unsimplified", "MISHMASH")
        assert (scenario.fps, scenario.frame_skip, scenario.look_px) == (60, 12, 22)
        assert scenario.lab_config()["mazeStyle"] == "unsimplified"


def test_scenario_validation(tmp_path: Path) -> None:
    base = load_scenario(BENCH / "scenarios" / "dmu9x9_01.yaml")
    path = write_scenario(base, tmp_path / "copy.yaml")
    assert load_scenario(path) == base
    assert path.read_text().splitlines()[0] == "engine: dmlab"
    assert "mazeStyle" not in dataclasses.replace(base, maze_style="default").lab_config()
    for bad in (
        {"maze_width": 8},
        {"maze_style": "fancy"},
        {"texture_set": "INVISIBLE_WALLS"},
        {"room_max_size": 2},
        {"frame_skip": 0},
    ):
        with pytest.raises(ValueError):
            dataclasses.replace(base, **bad)
    data = yaml.safe_load(path.read_text())
    (tmp_path / "typo.yaml").write_text(yaml.safe_dump({**data, "maze_sed": 3}))
    with pytest.raises(ValueError, match="unknown scenario key"):
        load_scenario(tmp_path / "typo.yaml")
    (tmp_path / "other.yaml").write_text(yaml.safe_dump({**data, "engine": "procthor"}))
    with pytest.raises(ValueError, match="engine: dmlab"):
        load_scenario(tmp_path / "other.yaml")
    assert engine_of(tmp_path / "other.yaml") == "procthor"


def test_masks_match_their_scenarios() -> None:
    for maze in MAZES:
        scenario = load_scenario(BENCH / "scenarios" / f"{maze}.yaml")
        mask = load_mask(BENCH / "masks" / f"{maze}.npz")
        check_mask(scenario, mask)
        # The mask is the rasterised layout: every 100-unit cell is uniformly free or wall.
        n = scenario.maze_height
        cells = mask.mask.reshape(n, 25, n, 25)
        assert (cells.all(axis=(1, 3)) == cells.any(axis=(1, 3))).all(), maze
        free = cells.all(axis=(1, 3))
        assert np.array_equal(build_mask(free, maze).mask, mask.mask)
    small = load_mask(BENCH / "masks" / "dmu9x9_01.npz")
    with pytest.raises(ValueError, match="does not describe"):
        check_mask(load_scenario(BENCH / "scenarios" / "dmu11x11_01.yaml"), small)


# ------------------------------------------------------------------------------ benchmark


def test_benchmark_descriptor() -> None:
    assert SPEC["engine"] == "dmlab"
    groups = SPEC["groups"]
    assert sorted(groups["9x9"] + groups["11x11"]) == sorted(MAZES)
    assert all(m.startswith("dmu9x9_") for m in groups["9x9"])
    for name in ("normal", "hard"):
        pair_set = SPEC["pair_sets"][name]
        assert (pair_set["split"], pair_set["max_replans"], pair_set["frame_skip"]) == (
            "seen",
            6,
            12,
        )
        for maze in MAZES:
            assert (BENCH / pair_set["pairs"].format(map=maze)).is_file()
            assert (BENCH / SPEC["masks"].format(map=maze)).is_file()
            assert (BENCH / SPEC["maps"].format(map=maze)).is_file()


@pytest.mark.parametrize("pair_set,expected", [("normal", 481), ("hard", 403)])
def test_pairs(pair_set: str, expected: int) -> None:
    total = 0
    for maze in MAZES:
        mask = load_mask(BENCH / "masks" / f"{maze}.npz")
        rows = read_rows(BENCH / "pairs" / pair_set / f"{maze}.txt")
        assert 1 <= len(rows) <= 10
        assert len({row[0] for row in rows}) == len(rows)
        for row in rows:
            assert len(row) == 15
            start, goal, origin = (
                (float(row[1]), float(row[2])),
                (float(row[4]), float(row[5])),
                (float(row[9]), float(row[10])),
            )
            for x, y in (start, goal, origin):
                assert mask.is_walkable(x, y), (maze, row[0])
            history = [int(a) for a in row[13].split(",")]
            assert len(history) == int(row[7]) - int(row[12]) >= 4
            assert int(row[8]) - int(row[7]) == 10 and all(0 <= a < 19 for a in history)
        total += len(rows)
    assert total == expected


def test_geodesics_table() -> None:
    table = json.loads((BENCH / "geodesics.json").read_text())["geodesics"]
    assert len(table) == 481 + 403
    maze, entry = "dmu9x9_01", table["normal/dmu9x9_01/0"]
    mask = load_mask(BENCH / "masks" / f"{maze}.npz")
    assert geodesic(mask, tuple(entry["start"]), tuple(entry["goal"])) == entry["geodesic"]
    assert all(math.isfinite(e["geodesic"]) and e["geodesic"] >= 150.0 for e in table.values())


def test_manifest_and_no_private_strings() -> None:
    lines = (BENCH / "MANIFEST.sha256").read_text().splitlines()
    assert len(lines) == 351
    for line in lines:
        digest, name = line.split("  ", 1)
        assert hashlib.sha256((BENCH / name).read_bytes()).hexdigest() == digest, name
    for path in BENCH.rglob("*"):
        if path.is_file() and path.suffix != ".npz":
            assert b"/home/" not in path.read_bytes(), path


# ------------------------------------------------------------------------------ engine calls

#: The layout of ``dmu9x9_01`` as the engine draws it, its default spawn cell (row 5, col 7).
DMU9X9_01_LAYOUT = (
    "*********\n*       *\n*   *** *\n*   *   *\n*   * P *\n*       *\n*** * ***\n*       *\n"
    "*********\n"
)
IDLE = (0, 0, 0, 0, 0, 0, 0)


class FakeLab:
    """A stand-in for ``deepmind_lab.Lab`` that records every call that can change the engine.

    A restart lands on the spawn written into the level's properties (the layout's ``P`` cell
    before the first write), shifted by ``landing_error``; actions do not move the player.
    """

    def __init__(self, level: str, observations: list, config: dict, renderer: str) -> None:
        self.calls: list[tuple] = [("Lab", level, tuple(observations), renderer)]
        self.config = config
        self.properties: dict[str, str] = {}
        self.landing_error = 0.0
        self.pose = (math.nan, math.nan, math.nan)

    def reset(self, seed: int) -> None:
        self.calls.append(("reset", seed))
        if "params.spawnX" in self.properties:
            x, y, yaw = (float(self.properties[f"params.spawn{k}"]) for k in ("X", "Y", "Angle"))
        else:
            x, y, yaw = 650.0, 450.0, 0.0
        self.pose = (x + self.landing_error, y, yaw)

    def step(self, action: np.ndarray, num_steps: int) -> float:
        assert action.dtype == np.intc and action.shape == (7,)
        self.calls.append(("step", tuple(int(v) for v in action), num_steps))
        return 0.0

    def write_property(self, key: str, value: str) -> None:
        self.calls.append(("write", key, value))
        self.properties[key] = value

    def observations(self) -> dict:
        x, y, yaw = self.pose
        return {
            "RGB_INTERLEAVED": np.zeros((240, 320, 3), dtype=np.uint8),
            "DEBUG.POS.TRANS": np.array([x, y, 25.125]),
            "DEBUG.POS.ROT": np.array([0.0, yaw, 0.0]),
            "DEBUG.PLAYERS.VELOCITY": np.zeros((1, 3)),
            "DEBUG.MAZE.LAYOUT": DMU9X9_01_LAYOUT,
        }

    def is_running(self) -> bool:
        return True

    def close(self) -> None:
        self.calls.append(("close",))


def _restart_calls(x: float, y: float, yaw: float) -> list[tuple]:
    return [
        ("step", IDLE, 48),
        ("write", "params.spawnX", repr(x)),
        ("write", "params.spawnY", repr(y)),
        ("write", "params.spawnAngle", repr(yaw)),
        ("reset", 1),
        ("step", IDLE, 90),
    ]


@pytest.fixture
def fake_env(monkeypatch: pytest.MonkeyPatch):
    """A :class:`DMLabNavEnv` over :class:`FakeLab` (no engine needed); yields ``(env, lab)``."""
    import jepath.envs.dmlab.env as module

    labs: list[FakeLab] = []

    def make_lab(*args: object, **kwargs: object) -> FakeLab:
        labs.append(FakeLab(*args, **kwargs))
        return labs[-1]

    monkeypatch.setattr(module, "_import_deepmind_lab", lambda: SimpleNamespace(Lab=make_lab))
    monkeypatch.setattr(module.shutil, "which", lambda name: f"/usr/bin/{name}")
    environment = DMLabNavEnv(BENCH / "scenarios" / "dmu9x9_01.yaml")
    yield environment, labs[0]
    environment.close()


def test_construction_call_sequence(fake_env: tuple) -> None:
    env, lab = fake_env
    level, observations, renderer = lab.calls[0][1:]
    assert (level, renderer) == ("nav_maze_gen", "software")
    assert observations == (
        "RGB_INTERLEAVED",
        "DEBUG.POS.TRANS",
        "DEBUG.POS.ROT",
        "DEBUG.PLAYERS.VELOCITY",
        "DEBUG.MAZE.LAYOUT",
    )
    scenario = load_scenario(BENCH / "scenarios" / "dmu9x9_01.yaml")
    assert lab.config == {
        "width": "320",
        "height": "240",
        "fps": "60",
        "levelDirectory": str(BENCH.parents[1] / "jepath" / "envs" / "dmlab" / "levels"),
        "minimalUI": "true",
        "appendCommand": "+set cg_drawCrosshair 0 +set sv_fps 60",
        "mazeSeed": str(scenario.maze_seed),
        "mazeWidth": "9",
        "mazeHeight": "9",
        "roomCount": "4",
        "roomMinSize": "3",
        "roomMaxSize": "5",
        "extraConnectionProbability": "0.0",
        "textureSet": "MISHMASH",
        "mazeStyle": "unsimplified",
    }
    # The one compile, then a restart at the first 'P' cell of the layout.
    assert lab.calls[1:] == [("reset", 1)] + _restart_calls(650.0, 450.0, 0.0)
    assert tuple(env.default_spawn) == (650.0, 450.0, 0.0)
    assert np.array_equal(env.free, layout_to_free_cells(DMU9X9_01_LAYOUT))


def test_reset_step_idle_call_sequence(fake_env: tuple) -> None:
    env, lab = fake_env
    del lab.calls[:]
    env.reset()
    env.reset(warmup=0)
    env.step(10)  # MOVE_FORWARD
    env.step(18)  # MOVE_FORWARD + MOVE_LEFT + TURN_RIGHT
    env.idle(7)
    env.idle(0)
    assert lab.calls == (
        _restart_calls(650.0, 450.0, 0.0)
        + [("step", IDLE, 16)]
        + _restart_calls(650.0, 450.0, 0.0)
        + [("step", (0, 0, 0, 1, 0, 0, 0), 12), ("step", (22, 0, -1, 1, 0, 0, 0), 12)]
        + [("step", IDLE, 7)]
    )
    for bad in (-1, 19):
        with pytest.raises(IndexError):
            env.step(bad)
    with pytest.raises(ValueError):
        env.reset(warmup=-1)


def test_restore_call_sequence(fake_env: tuple) -> None:
    env, lab = fake_env
    del lab.calls[:]
    landed = env.restore(532.0, 732.0, 363.814)
    assert lab.calls == _restart_calls(532.0, 732.0, 363.814 % 360.0)
    assert tuple(landed) == (532.0, 732.0, 363.814 % 360.0)
    # Refusals happen before any engine call: a wall cell, a box touching a wall, NaN, velocity.
    del lab.calls[:]
    for bad in ((50.0, 50.0, 0.0), (115.9, 750.0, 0.0), (math.nan, 500.0, 0.0)):
        with pytest.raises(RestoreError, match="position mismatch"):
            env.restore(*bad)
    with pytest.raises(RestoreError, match="velocity mismatch"):
        env.restore(532.0, 732.0, 0.0, 0.0, 1.0)
    assert lab.calls == []
    # A landing beyond 0.5 units is refused after the restart.
    lab.landing_error = 0.6
    with pytest.raises(RestoreError, match="position mismatch"):
        env.restore(532.0, 732.0, 0.0)
    lab.landing_error = 0.4
    env.restore(532.0, 732.0, 0.0)


def test_lab_failure_names_ld_library_path(monkeypatch: pytest.MonkeyPatch) -> None:
    import jepath.envs.dmlab.env as module

    def broken_lab(*args: object, **kwargs: object) -> None:
        raise RuntimeError("Failed to connect RL API")

    monkeypatch.setattr(module, "_import_deepmind_lab", lambda: SimpleNamespace(Lab=broken_lab))
    monkeypatch.setattr(module.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setenv("LD_LIBRARY_PATH", "/opt/conda/lib")
    with pytest.raises(RuntimeError, match="LD_LIBRARY_PATH is set"):
        DMLabNavEnv(BENCH / "scenarios" / "dmu9x9_01.yaml")
    monkeypatch.delenv("LD_LIBRARY_PATH")
    with pytest.raises(RuntimeError, match="^Failed to connect RL API$"):
        DMLabNavEnv(BENCH / "scenarios" / "dmu9x9_01.yaml")


# ------------------------------------------------------------------------------ adapter


def test_package_import_loads_no_engine() -> None:
    code = (
        "import sys, jepath.envs.dmlab, jepath.envs.dmlab.env\n"
        "bad = {'deepmind_lab', 'vizdoom', 'torch'} & set(sys.modules)\n"
        "assert not bad, bad\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True, cwd=REPO)


def test_missing_zip_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shutil, "which", lambda name: None)
    with pytest.raises(RuntimeError, match="`zip` program"):
        DMLabNavEnv(BENCH / "scenarios" / "dmu9x9_01.yaml")


def _engine_missing() -> str:
    try:
        from jepath.envs.dmlab.env import _import_deepmind_lab

        _import_deepmind_lab()
    except ImportError:
        return "deepmind_lab is not installed"
    if shutil.which("zip") is None:
        return "the zip program is not on PATH"
    return ""


@pytest.fixture(scope="module")
def env():
    reason = _engine_missing()
    if reason:
        pytest.skip(reason)
    environment = DMLabNavEnv(BENCH / "scenarios" / "dmu9x9_01.yaml")
    yield environment
    environment.close()


@pytest.mark.engine
def test_engine_builds_the_shipped_maze(env: DMLabNavEnv) -> None:
    assert isinstance(env, NavEnv)
    assert (env.engine, env.scenario, env.frame_skip, env.num_actions) == (
        "dmlab",
        "dmu9x9_01",
        12,
        19,
    )
    assert env.frame_size == (240, 320)
    assert tuple(env.default_spawn) == (650.0, 450.0, 0.0)
    env.check_mask(load_mask(BENCH / "masks" / "dmu9x9_01.npz"))
    with pytest.raises(ValueError, match="floor plan"):
        other = load_mask(BENCH / "masks" / "dmu9x9_02.npz")
        env.check_mask(dataclasses.replace(other, name="dmu9x9_01"))


@pytest.mark.engine
def test_engine_kinematics(env: DMLabNavEnv) -> None:
    env.reset()
    assert tuple(env.pose()) == (650.0, 450.0, 0.0)
    steps = []
    for _ in range(2):
        before = env.pose()
        env.step(10)  # MOVE_FORWARD
        steps.append(env.pose().x - before.x)
    assert steps[0] == pytest.approx(43.65, abs=0.1)  # from rest: the speed ramps up
    assert steps[1] == pytest.approx(61.44, abs=0.01)  # at speed
    assert env.velocity() == pytest.approx((320.0, 0.0))
    yaw = env.pose().yaw
    env.step(1)  # TURN_LEFT: counter-clockwise
    assert (env.pose().yaw - yaw) % 360.0 == pytest.approx(27.88, abs=0.01)
    frame = env.frame()
    assert frame.shape == (240, 320, 3) and frame.dtype == np.uint8
    state = env.state_row()
    assert list(state) == [
        "health",
        "armor",
        "ammo2",
        "position_x",
        "position_y",
        "position_z",
        "angle",
        "pitch",
        "roll",
    ]
    assert (state["health"], state["position_z"]) == (100, 25.125)
    assert not env.episode_finished()


@pytest.mark.engine
def test_engine_restore(env: DMLabNavEnv) -> None:
    env.reset(warmup=0)
    landed = env.restore(532.0, 732.0, 363.814)
    assert abs(landed.x - 532.0) < 1e-3 and abs(landed.y - 732.0) < 1e-3
    assert landed.yaw == 3.812255859375  # heading quantised to 360 / 65536 degree
    assert env.velocity() == (0.0, 0.0)
    before = env.pose()
    for bad in ((50.0, 50.0, 0.0), (math.nan, 500.0, 0.0)):  # a wall cell, a NaN
        with pytest.raises(RestoreError, match="position mismatch"):
            env.restore(*bad)
    with pytest.raises(RestoreError, match="velocity mismatch"):
        env.restore(532.0, 732.0, 0.0, 1.0, 0.0)
    assert env.pose() == before  # the engine call sequence itself: test_restore_call_sequence


@pytest.mark.engine
def test_engine_replays_a_pair_prelude(env: DMLabNavEnv) -> None:
    row = read_rows(BENCH / "pairs" / "normal" / "dmu9x9_01.txt")[0]
    env.reset(warmup=16)
    env.restore(float(row[9]), float(row[10]), float(row[11]))
    for action in row[13].split(","):
        env.step(int(action))
    pose = env.pose()
    error = math.hypot(pose.x - float(row[1]), pose.y - float(row[2]))
    assert error <= env.spawn_policy.tol_units

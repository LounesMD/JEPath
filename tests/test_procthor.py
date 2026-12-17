"""Tests of the ProcTHOR environment and of the ProcTHOR benchmark files.

Most tests need no AI2-THOR at all: the client runs for real against ``fake_thor_server.py``,
which speaks the engine server's protocol over the real transport with a planar model behind
it, so spawning, the handshake, requests, lazy frames, the failure model and the process-group
cleanup are all exercised. The server's request handlers are tested against a stub controller.
The semantic assertions are the navigation ones (what an action index means in every engine),
never AI2-THOR's raw signs.

The last section needs the real engine (marker ``engine``) and skips unless the AI2-THOR player
and an X display are available (docs/PROCTHOR.md): run it under ``scripts/procthor_with_xvfb.sh``
with ``JEPATH_PROCTHOR_PYTHON`` naming an interpreter that has AI2-THOR.
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import time
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from jepath.data.collect import engine_settings
from jepath.envs import engine_of, make_env
from jepath.envs.actions import NAV_BUTTONS, NAV_TABLE
from jepath.envs.base import NavEnv, RestoreError
from jepath.envs.masks import load_mask
from jepath.envs.procthor import env as thor_env
from jepath.envs.procthor import kinematics
from jepath.envs.procthor.env import ProcTHORNavEnv, ProcTHORServerError, check_display
from jepath.envs.procthor.scenario import (
    ProcTHORScenario,
    file_md5,
    load_scenario,
    write_scenario,
)
from jepath.envs.procthor.server import ThorServer

REPO = Path(__file__).resolve().parents[1]
FAKE_SERVER = Path(__file__).resolve().with_name("fake_thor_server.py")
BENCHMARK = REPO / "benchmark" / "procthor"
PAIR_SETS = ("long_horizon", "medium_length")
UPM = 80.0
#: Variables cleared before the module-scoped environments start.
CLEARED = (
    "JEPATH_PROCTHOR_SERVER_LOG",
    "JEPATH_PROCTHOR_LP_THREADS",
    "JEPATH_PROCTHOR_CONNECT_TIMEOUT",
    "JEPATH_PROCTHOR_INIT_TIMEOUT",
    "JEPATH_FAKE_THOR_HANG_OP",
    "JEPATH_FAKE_THOR_DIE_OP",
    "JEPATH_FAKE_THOR_CHILD",
    "JEPATH_FAKE_THOR_DRIFT",
    "JEPATH_FAKE_THOR_UNITY_LOGS",
    "JEPATH_FAKE_THOR_START_DELAY",
    "JEPATH_FAKE_THOR_TMP_DIR",
)

#: (forward, strafe, turn) of each action index, from the table's documented names.
COMPOSITES = [
    (0, 0, 0), (0, 0, 1), (0, 0, -1), (0, 1, 0), (0, 1, 1), (0, 1, -1), (0, -1, 0),
    (0, -1, 1), (0, -1, -1), (-1, 0, 0), (1, 0, 0), (1, 0, 1), (1, 0, -1), (1, 1, 0),
    (1, 1, 1), (1, 1, -1), (1, -1, 0), (1, -1, 1), (1, -1, -1),
]


# --------------------------------------------------------------------------------- helpers


def _doom_step(yaw: float, forward: int, strafe: int) -> tuple[float, float]:
    """World displacement of the moves of a composite at heading ``yaw`` (0.5 m = 40 units):
    forward along the heading, MOVE_RIGHT along heading - 90 degrees."""
    heading, right = math.radians(yaw), math.radians(yaw - 90.0)
    return (
        40.0 * (forward * math.cos(heading) + strafe * math.cos(right)),
        40.0 * (forward * math.sin(heading) + strafe * math.sin(right)),
    )


def _alive(pid: int) -> bool:
    """Whether process ``pid`` exists and is not a zombie."""
    try:
        with open(f"/proc/{pid}/stat") as handle:
            state = handle.read().rsplit(")", 1)[1].split()[0]
    except (FileNotFoundError, ProcessLookupError):
        return False
    return state != "Z"


def _wait_gone(pids: list[int], timeout: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout
    while any(_alive(pid) for pid in pids):
        if time.monotonic() > deadline:
            return False
        time.sleep(0.05)
    return True


def _servers_under(directory: str) -> list[int]:
    """Pids of live servers whose socket lives under ``directory``."""
    found = []
    for path in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            argv = path.read_bytes().split(b"\0")
        except OSError:
            continue
        if b"--address" in argv:
            address = argv[argv.index(b"--address") + 1].decode(errors="replace")
            pid = int(path.parent.name)
            if address.startswith(directory) and _alive(pid):
                found.append(pid)
    return found


def _since(before: dict, after: dict) -> list[str]:
    """Ops the fake served between two ``stats`` snapshots."""
    return after["ops"][len(before["ops"]) :]


# -------------------------------------------------------------------------------- fixtures


@pytest.fixture(scope="module")
def fake_engine():
    """Point the client at the fake server; yields the short directory everything lives in."""
    patch = pytest.MonkeyPatch()
    base = tempfile.mkdtemp(prefix="pth")  # short: an AF_UNIX path holds about 107 bytes
    player = Path(base) / "thor-Linux64-fake"
    player.write_text("#!/bin/sh\n")
    player.chmod(0o755)
    x11 = Path(base) / "x11"  # the client refuses a local DISPLAY without its X socket
    x11.mkdir()
    (x11 / "X99").touch()
    patch.setattr(thor_env, "X11_SOCKET_DIR", str(x11))
    patch.setenv("DISPLAY", ":99")
    patch.setenv("JEPATH_PROCTHOR_PYTHON", sys.executable)
    patch.setenv("JEPATH_PROCTHOR_SERVER", str(FAKE_SERVER))
    patch.setenv("JEPATH_PROCTHOR_PLAYER", str(player))
    patch.setenv("JEPATH_PROCTHOR_STEP_TIMEOUT", "30")
    patch.setenv("TMPDIR", base)
    for name in CLEARED:
        patch.delenv(name, raising=False)
    yield base
    patch.undo()
    shutil.rmtree(base, ignore_errors=True)


@pytest.fixture(scope="module")
def world(fake_engine):
    """A scenario file and its house (3 objects) on disk."""
    root = Path(fake_engine) / "scenarios"
    (root / "houses").mkdir(parents=True)
    house = root / "houses" / "pth_test.json"
    house.write_text(json.dumps({"objects": [{}, {}, {}], "rooms": []}))
    scenario = ProcTHORScenario(
        name="pth_test",
        split="train",
        house_index=1,
        house_json="houses/pth_test.json",
        house_md5=file_md5(house),
    )
    yaml_path = root / "pth_test.yaml"
    write_scenario(scenario, yaml_path)
    return types.SimpleNamespace(dir=root, house=house, scenario=scenario, yaml=yaml_path)


@pytest.fixture(scope="module")
def env(world):
    e = make_env(world.yaml)
    yield e
    e.close()


@pytest.fixture
def private_tmp(fake_engine, monkeypatch):
    """A fresh TMPDIR for one test, so that it can check that nothing is left in it."""
    base = tempfile.mkdtemp(prefix="pth")
    monkeypatch.setenv("TMPDIR", base)
    yield base
    shutil.rmtree(base, ignore_errors=True)


# ------------------------------------------------------------------------------- kinematics


def test_action_table_composites():
    assert kinematics.NAV_BUTTON_NAMES == NAV_BUTTONS
    got = [kinematics.row_to_composite(row.tolist(), NAV_BUTTONS) for row in NAV_TABLE]
    assert got == COMPOSITES
    with pytest.raises(ValueError, match="entries"):
        kinematics.row_to_composite([1, 0], NAV_BUTTONS)
    with pytest.raises(ValueError, match="non-binary"):
        kinematics.row_to_composite([2, 0, 0, 0, 0, 0], NAV_BUTTONS)
    with pytest.raises(ValueError, match="navigation buttons"):
        kinematics.row_to_composite([1], ["ATTACK"])


def test_primitives_of_a_composite():
    assert kinematics.primitives(0, 0, 0, 0.5, 30.0) == [("Pass", {})]
    assert kinematics.primitives(0, 0, 1, 0.5, 30.0) == [("RotateLeft", {"degrees": 30.0})]
    assert kinematics.primitives(1, 1, -1, 0.5, 30.0) == [
        ("RotateRight", {"degrees": 15.0}),
        ("MoveAhead", {"moveMagnitude": 0.5}),
        ("MoveRight", {"moveMagnitude": 0.5}),
        ("RotateRight", {"degrees": 15.0}),
    ]
    assert kinematics.primitives(-1, 0, 0, 0.5, 30.0) == [("MoveBack", {"moveMagnitude": 0.5})]
    with pytest.raises(ValueError):
        kinematics.primitives(2, 0, 0, 0.5, 30.0)


def test_units_and_angles():
    assert kinematics.wrap360(-1e-20) == 0.0 and kinematics.wrap360(360.0) == 0.0
    assert kinematics.wrap360(-30.0) == 330.0
    assert kinematics.wrap180(190.0) == -170.0 and kinematics.wrap180(-180.0) == -180.0
    assert kinematics.thor_to_world(1.0, 0.9, 2.0, 0.0, UPM) == (80.0, 160.0, 72.0, 90.0)
    rng = np.random.default_rng(0)
    for x, y, yaw in rng.uniform([-2000, -2000, 0], [2000, 2000, 360], size=(1000, 3)):
        tx, tz, rot = kinematics.world_to_thor(x, y, yaw, UPM)
        bx, by, _, byaw = kinematics.thor_to_world(tx, 0.9, tz, rot, UPM)
        assert abs(bx - x) < 1e-9 and abs(by - y) < 1e-9
        assert abs(kinematics.wrap180(byaw - yaw)) < 1e-9


def test_engine_conventions_are_the_navigation_ones():
    """AI2-THOR's moves, in world terms: forward along the heading, MOVE_RIGHT along
    heading - 90, RotateLeft counter-clockwise (the heading grows)."""
    yaw = 37.0
    tx, tz, rot = kinematics.world_to_thor(0.0, 0.0, yaw, UPM)
    for name, (fwd, strafe) in {
        "MoveAhead": (1, 0),
        "MoveBack": (-1, 0),
        "MoveRight": (0, 1),
        "MoveLeft": (0, -1),
    }.items():
        x, z, _ = kinematics.apply_primitive_2d(tx, tz, rot, name, {"moveMagnitude": 0.5})
        assert (UPM * x, UPM * z) == pytest.approx(_doom_step(yaw, fwd, strafe), abs=1e-9)
    _, _, turned = kinematics.apply_primitive_2d(tx, tz, rot, "RotateLeft", {"degrees": 30.0})
    assert kinematics.thor_to_world(0, 0, 0, turned, UPM)[3] == pytest.approx(yaw + 30.0)


def test_engine_side_modules_import_only_the_standard_library():
    """The server and the kinematics run in the AI2-THOR interpreter, which has none of this
    project's dependencies; ``ai2thor`` and numpy are imported lazily, after the handshake."""
    directory = REPO / "jepath" / "envs" / "procthor"
    code = (
        f"import sys; sys.path.insert(0, {str(directory)!r}); import server, kinematics; "
        "heavy = {'numpy', 'torch', 'yaml', 'ai2thor', 'jepath'} & set(sys.modules); "
        "print(sorted(heavy))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"
    code = (
        "import sys; import jepath.envs.procthor; "
        "print(sorted({'numpy', 'yaml', 'jepath.envs.procthor.env'} & set(sys.modules)))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        cwd=REPO,
        env=dict(os.environ, PYTHONPATH=str(REPO)),
    )
    assert out.stdout.strip() == "[]"


def test_engine_side_modules_are_python_3_10():
    python = shutil.which("python3.10")
    if python is None:
        pytest.skip("no python3.10 on PATH")
    for name in ("server.py", "kinematics.py"):
        source = REPO / "jepath" / "envs" / "procthor" / name
        subprocess.run(
            [python, "-c", f"compile(open({str(source)!r}).read(), {name!r}, 'exec')"], check=True
        )


# -------------------------------------------------------------------------------- scenarios


def _houses() -> list[str]:
    return yaml.safe_load((BENCHMARK / "benchmark.yaml").read_text())["splits"]["seen"]


def test_shipped_scenarios_load():
    names = _houses()
    assert len(names) == 50 == len(set(names))
    for name in names:
        path = BENCHMARK / "scenarios" / f"{name}.yaml"
        assert engine_of(path) == "procthor"
        scenario = load_scenario(path)
        assert scenario.name == name and scenario.split == "train"
        assert int(name.split("_")[-1]) == scenario.house_index
        constants = (
            scenario.units_per_meter, scenario.step_m, scenario.turn_deg, scenario.fov_deg,
            scenario.obs_width, scenario.obs_height, scenario.quality, scenario.frame_skip,
            scenario.mask_grid_m,
        )
        assert constants == (80.0, 0.5, 30.0, 90.0, 320, 240, "Medium", 1, 0.1)
    shipped = {p.stem for p in (BENCHMARK / "scenarios").glob("*.yaml")}
    assert shipped == set(names)


def test_scenario_validation(tmp_path):
    source = BENCHMARK / "scenarios" / "pth_train_03338.yaml"
    (tmp_path / "houses").mkdir()
    house = BENCHMARK / "scenarios" / "houses" / "pth_train_03338.json"
    shutil.copyfile(house, tmp_path / "houses" / "pth_train_03338.json")
    data = yaml.safe_load(source.read_text())
    path = tmp_path / "s.yaml"

    def attempt(**changes: Any) -> None:
        path.write_text(yaml.safe_dump({**data, **changes}, sort_keys=False))
        load_scenario(path)

    attempt()
    with pytest.raises(ValueError, match="unknown"):
        attempt(colour="red")
    with pytest.raises(ValueError, match="engine"):
        attempt(engine="dmlab")
    with pytest.raises(ValueError, match="RELATIVE"):
        attempt(house_json=str(house))
    with pytest.raises(ValueError, match="integer"):
        attempt(frame_skip=1.0)
    (tmp_path / "houses" / "pth_train_03338.json").write_text("{}")
    with pytest.raises(ValueError, match="md5"):
        attempt()


# ------------------------------------------------------------------------- benchmark files


def _data_rows(path: Path) -> list[list[str]]:
    return [r.split() for r in path.read_text().splitlines() if r.strip() and not r.startswith("#")]


def test_benchmark_descriptor_matches_the_files():
    spec = yaml.safe_load((BENCHMARK / "benchmark.yaml").read_text())
    names = spec["splits"]["seen"]
    assert spec["engine"] == "procthor" and set(spec["pair_sets"]) == set(PAIR_SETS)
    for pair_set in spec["pair_sets"].values():
        budget = (pair_set["max_replans"], pair_set["frame_skip"], pair_set["split"])
        assert budget == (12, 1, "seen")
    manifest = json.loads((BENCHMARK / "scenarios" / "house_set1.json").read_text())
    by_pos = [h["name"] for h in sorted(manifest["houses"], key=lambda h: h["pos"])]
    assert names == by_pos
    groups = spec["groups"]
    assert sorted(n for group in groups.values() for n in group) == sorted(names)
    bins = {h["name"]: h["bin"] for h in manifest["houses"]}
    for group, members in groups.items():
        assert {bins[n].replace("-", "_") for n in members} == {group.removeprefix("rooms_")}
    for name in names:
        assert (BENCHMARK / "masks" / f"{name}.npz").is_file()
        for pair_set in PAIR_SETS:
            assert (BENCHMARK / "pairs" / pair_set / f"{name}.txt").is_file()


def test_pair_sets():
    """171 routes per set, 1 to 4 per house; Medium keeps every column of Long but the goal,
    which is the route's pose after round(3/4) of the expert's actions."""
    per_house = []
    for name in _houses():
        long_rows = _data_rows(BENCHMARK / "pairs" / "long_horizon" / f"{name}.txt")
        medium_rows = _data_rows(BENCHMARK / "pairs" / "medium_length" / f"{name}.txt")
        per_house.append(len(long_rows))
        assert len(medium_rows) == len(long_rows)
        assert [int(r[0]) for r in long_rows] == list(range(len(long_rows)))
        mask = load_mask(BENCHMARK / "masks" / f"{name}.npz")
        for lr, mr in zip(long_rows, medium_rows):
            assert len(lr) == len(mr) == 15
            assert lr[:4] == mr[:4] and lr[7] == mr[7] and lr[9:] == mr[9:]
            start, goal = int(lr[7]), int(lr[8])
            assert int(mr[8]) == start + math.floor(0.75 * (goal - start) + 0.5)
            assert goal - start >= 15 and len(lr[13].split(",")) == start == 4
            for row in (lr, mr):
                for x, y in ((row[1], row[2]), (row[4], row[5])):
                    assert mask.is_walkable(float(x), float(y)), (name, row[0])
    assert sum(per_house) == 171
    assert sorted(per_house).count(4) == 36 and sorted(per_house).count(1) == 5


def test_geodesic_table():
    table = json.loads((BENCHMARK / "geodesics.json").read_text())["geodesics"]
    assert len(table) == 342
    long_lengths = [v["geodesic"] for k, v in table.items() if k.startswith("long_horizon/")]
    assert len(long_lengths) == 171 and min(long_lengths) >= 688.0
    assert all(math.isfinite(v["geodesic"]) for v in table.values())


def test_manifest_and_no_absolute_paths():
    for line in (BENCHMARK / "MANIFEST.sha256").read_text().splitlines():
        digest, rel = line.split("  ", 1)
        assert hashlib.sha256((BENCHMARK / rel).read_bytes()).hexdigest() == digest, rel
    for path in BENCHMARK.rglob("*"):
        if path.is_file() and path.suffix in {".txt", ".yaml", ".json", ".md"}:
            text = path.read_text()
            for prefix in ("/home/", "/Users/", "/tmp/", "C:\\"):
                assert prefix not in text, (path, prefix)


def test_render_check_reference():
    frame = np.load(BENCHMARK / "render_check" / "pth_train_03338_long_horizon_p000.npz")["frame"]
    assert frame.shape == (240, 320, 3) and frame.dtype == np.uint8


# --------------------------------------------------------------- preflight (no server)


def test_server_error_is_not_a_runtime_error():
    assert not issubclass(ProcTHORServerError, (RuntimeError, OSError))
    assert issubclass(RestoreError, RuntimeError)


def test_check_display(monkeypatch, tmp_path):
    x11 = tmp_path / "x11"
    x11.mkdir()
    monkeypatch.setattr(thor_env, "X11_SOCKET_DIR", str(x11))
    monkeypatch.delenv("DISPLAY", raising=False)
    with pytest.raises(ProcTHORServerError, match="not set"):
        check_display()
    monkeypatch.setenv("DISPLAY", "")
    with pytest.raises(ProcTHORServerError, match="empty"):
        check_display()
    monkeypatch.setenv("DISPLAY", ":7")
    with pytest.raises(ProcTHORServerError, match=str(x11 / "X7")):
        check_display()
    (x11 / "X7").touch()
    assert check_display() == ":7"
    monkeypatch.setenv("DISPLAY", ":7.0")
    assert check_display() == ":7.0"
    for remote in ("localhost:10.0", "otherhost:0"):
        monkeypatch.setenv("DISPLAY", remote)
        assert check_display() == remote


@pytest.mark.parametrize("display", [None, "", ":98"], ids=["unset", "empty", "no X server"])
def test_a_bad_display_refuses_before_anything_starts(world, private_tmp, monkeypatch, display):
    if display is None:
        monkeypatch.delenv("DISPLAY")
    else:
        monkeypatch.setenv("DISPLAY", display)
    with pytest.raises(ProcTHORServerError, match="DISPLAY") as err:
        make_env(world.yaml)
    assert "procthor_with_xvfb.sh" in str(err.value)
    assert os.listdir(private_tmp) == []


def test_player_python_server_and_socket_path(world, private_tmp, monkeypatch, tmp_path):
    good = dict(os.environ)
    monkeypatch.setenv("JEPATH_PROCTHOR_PLAYER", str(tmp_path / "missing"))
    with pytest.raises(ProcTHORServerError, match="JEPATH_PROCTHOR_PLAYER"):
        make_env(world.yaml)
    monkeypatch.setenv("JEPATH_PROCTHOR_PLAYER", good["JEPATH_PROCTHOR_PLAYER"])
    monkeypatch.setenv("JEPATH_PROCTHOR_PYTHON", str(tmp_path / "python"))
    with pytest.raises(ProcTHORServerError, match="JEPATH_PROCTHOR_PYTHON"):
        make_env(world.yaml)
    monkeypatch.setenv("JEPATH_PROCTHOR_PYTHON", sys.executable)
    monkeypatch.setenv("JEPATH_PROCTHOR_SERVER", str(tmp_path / "server.py"))
    with pytest.raises(ProcTHORServerError, match="no engine server script"):
        make_env(world.yaml)
    monkeypatch.setenv("JEPATH_PROCTHOR_SERVER", good["JEPATH_PROCTHOR_SERVER"])
    deep = Path(private_tmp) / ("d" * 60) / ("e" * 60)
    deep.mkdir(parents=True)
    monkeypatch.setenv("TMPDIR", str(deep))
    with pytest.raises(ProcTHORServerError, match="TMPDIR"):
        make_env(world.yaml)
    assert os.listdir(deep) == []
    with pytest.raises(ValueError, match="frame_skip"):
        ProcTHORNavEnv(world.yaml, frame_skip=0)


def test_default_player_and_interpreter(monkeypatch):
    monkeypatch.delenv("JEPATH_PROCTHOR_PLAYER", raising=False)
    assert thor_env.DEFAULT_PLAYER.name == thor_env.REFERENCE_PLAYER_BUILD
    assert thor_env.DEFAULT_PLAYER.parent.parent == Path.home() / ".ai2thor" / "releases"
    if not os.access(thor_env.DEFAULT_PLAYER, os.X_OK):
        with pytest.raises(ProcTHORServerError, match="download"):
            thor_env.resolve_player()


# ------------------------------------------------------------ the client on the fake engine


def test_construction_surface(env, world):
    assert isinstance(env, NavEnv) and env.engine == "procthor"
    assert env.scenario == "pth_test" and env.config == world.scenario
    assert (env.frame_skip, env.num_actions, env.frame_size) == (1, 19, (240, 320))
    assert env.action_table is NAV_TABLE and env.units_per_meter == 80.0
    policy = env.spawn_policy
    assert (policy.tol_units, policy.tol_deg, policy.on_miss) == (1.0, 1.0, "raise")
    # agent_y is the server's ground height, the post-init pose's own y; the spawn's camera
    # horizon (30) is not what a teleport uses (0).
    assert env.agent_y == 0.9 == env.spawn_pose["y"] and env.spawn_pose["horizon"] == 30.0
    assert env.default_spawn == (240.0, 160.0, 90.0)  # x = 3 m, z = 2 m, rot_y 0
    assert (env.n_objects, env.n_house_objects, env.ai2thor_version) == (3, 3, "fake")
    assert env.episode_finished() is False and env.velocity() == (0.0, 0.0)
    assert os.getpgid(env.server_pid) == env.server_pid  # the server leads its group
    assert ProcTHORNavEnv.spawn_policy is policy  # a property of the engine, not of a house
    settings = engine_settings(env)  # the data collector's distances on this house
    assert (settings.reach_radius, settings.min_dist, settings.plan_wall_clearance) == (
        60.0, 400.0, 40.0
    )
    assert (settings.obstacle_clearance, settings.start_heading) == (0.0, "random")
    assert (settings.step_units, settings.fps) == (40.0, 5.0)


@pytest.mark.parametrize("action", range(19))
def test_every_action_is_its_composite_in_world_terms(env, action):
    forward, strafe, turn = COMPOSITES[action]
    start = 37.0
    env.restore(240.0, 160.0, start)
    blocked = env.n_moves_blocked
    before = env.pose()
    env.step(action)
    after = env.pose()
    yaw = start + (15.0 * turn if turn and (forward or strafe) else 0.0)
    assert (after.x - before.x, after.y - before.y) == pytest.approx(
        _doom_step(yaw, forward, strafe), abs=1e-6
    )
    assert kinematics.wrap180(after.yaw - before.yaw - 30.0 * turn) == pytest.approx(0.0, abs=1e-6)
    assert env.n_moves_blocked == blocked


def test_a_blocked_primitive_moves_nothing_and_the_others_still_run(env):
    x = 5.9 * UPM  # facing east 0.1 m from the end of the scene: forward is blocked
    env.restore(x, 160.0, 0.0)
    moves, blocked = env.n_moves, env.n_moves_blocked
    env.step(10)
    assert tuple(env.pose()) == pytest.approx((x, 160.0, 0.0))
    assert (env.n_moves, env.n_moves_blocked) == (moves + 1, blocked + 1)
    env.restore(x, 160.0, 0.0)
    env.step(11)  # forward + turn left into the wall: a pure 30-degree turn
    assert tuple(env.pose()) == pytest.approx((x, 160.0, 30.0))
    env.restore(x, 160.0, 0.0)
    env.step(13)  # forward (blocked) + strafe right (free)
    assert tuple(env.pose()) == pytest.approx((x, 120.0, 0.0))
    assert env.n_moves_blocked == blocked + 3


def test_frame_skip_repeats_the_composite_and_renders_the_last_call(world):
    with make_env(world.yaml, frame_skip=3) as e:
        e.restore(100.0, 160.0, 0.0)
        before = e.request("stats")
        e.step(10)
        after = e.request("stats")
        assert tuple(e.pose()) == pytest.approx((220.0, 160.0, 0.0))
        assert after["nav_renders"][len(before["nav_renders"]) :] == [False, False, True]
        assert after["renders"] == before["renders"] + 1


def test_one_episode_sends_the_engine_calls_of_the_paper_runs(env):
    """reset = one teleport, the warm-up nothing, restore one teleport, the frame after a
    teleport one rendered Pass, an action its composite (rendered), a frame after it nothing."""
    before = env.request("stats")
    env.reset(warmup=17)
    env.idle(16)
    env.restore(240.0, 160.0, 12.5)
    first = env.frame()
    again = env.frame()
    env.step(10)
    env.frame()
    env.pose()
    after = env.request("stats")
    assert _since(before, after) == ["teleport", "teleport", "frame", "nav"]
    assert after["renders"] - before["renders"] == 2
    assert np.array_equal(first, again) and first.flags.writeable
    first[:] = 0
    assert env.frame().any()  # a copy: the caller cannot corrupt the cache


def test_reset_returns_to_the_spawn(env):
    env.restore(100.0, 100.0, 200.0)
    env.reset()
    assert tuple(env.pose()) == pytest.approx(env.default_spawn)


def test_restore(env):
    for yaw in (0.0, 12.345678, 359.999, 401.5, -30.0):
        landed = env.restore(240.0, 160.0, yaw)
        assert landed == env.pose()
        assert kinematics.wrap180(landed.yaw - yaw) == pytest.approx(0.0, abs=1e-9)
        assert 0.0 <= landed.yaw < 360.0
    env.restore(np.float32(200.0), np.float64(100.0), np.float32(10.0))
    env.restore(240.0, 160.0, 0.0)
    before = env.request("stats")
    with pytest.raises(RestoreError, match="refused the teleport") as err:
        env.restore(10000.0, 0.0, 0.0)
    assert "trace" not in str(err.value)  # the C# stack trace is cut
    assert tuple(env.pose()) == (240.0, 160.0, 0.0)
    for bad in ((240.0, 160.0, 0.0, 1.0, 0.0), (math.nan, 0.0, 0.0), (0.0, math.inf, 0.0)):
        with pytest.raises(RestoreError, match="mismatch"):
            env.restore(*bad)
    assert _since(before, env.request("stats")) == ["teleport"]  # no request for the last three


def test_a_landing_off_the_request_is_refused(world, private_tmp, monkeypatch):
    monkeypatch.setenv("JEPATH_FAKE_THOR_DRIFT", "0.01,0,0")  # 0.8 units off
    with make_env(world.yaml) as e:
        with pytest.raises(RestoreError, match="landed"):
            e.restore(240.0, 160.0, 0.0)
    monkeypatch.setenv("JEPATH_FAKE_THOR_DRIFT", "0,0,0.1")
    with make_env(world.yaml) as e:
        with pytest.raises(RestoreError, match="landed"):
            e.restore(240.0, 160.0, 0.0)


def test_step_refuses_an_unknown_action(env):
    before = env.request("stats")
    for action in (-1, 19):
        with pytest.raises(IndexError):
            env.step(action)
    with pytest.raises(ValueError):
        env.idle(-1)
    assert _since(before, env.request("stats")) == []


def test_state_row(env):
    env.restore(200.0, 100.0, 45.0)
    row = env.state_row()
    assert list(row) == [
        "health", "armor", "ammo2", "position_x", "position_y", "position_z", "angle",
        "pitch", "roll",
    ]
    assert row == {
        "health": 100, "armor": 0, "ammo2": 0, "position_x": 200.0, "position_y": 100.0,
        "position_z": 72.0, "angle": 45.0, "pitch": 0.0, "roll": 0.0,
    }
    assert all(type(row[k]) is int for k in ("health", "armor", "ammo2"))


def test_reachable_lattice(env):
    points = env.reachable(0.25)
    assert points and all(len(p) == 3 and p[1] == 0.9 for p in points)
    eps = 1e-9
    assert all(0.2 - eps <= p[0] <= 5.8 + eps and 0.2 - eps <= p[2] <= 3.8 + eps for p in points)


# --------------------------------------------------------------------- the server process


def test_the_server_gets_a_clean_private_environment(world, private_tmp, monkeypatch):
    for name in ("LD_LIBRARY_PATH", "LD_PRELOAD", "PYTHONPATH", "CUDA_VISIBLE_DEVICES"):
        monkeypatch.setenv(name, "/nonexistent")
    monkeypatch.setenv("PYTHONHOME", "/nonexistent-home")  # would break the interpreter
    monkeypatch.setenv("JEPATH_PROCTHOR_LP_THREADS", "3")
    with make_env(world.yaml) as e:
        s = e.request("stats")
        environ = s["environ"]
        for name in thor_env.SCRUBBED_ENV:
            assert name not in environ
        assert environ["LP_NUM_THREADS"] == "3" and environ["DISPLAY"] == ":99"
        private = os.path.dirname(environ["HOME"])
        assert environ["HOME"].endswith("/home") and os.path.dirname(private) == private_tmp
        assert environ["TMPDIR"] == private == s["cwd"]
        assert os.stat(private).st_mode & 0o777 == 0o700
        assert len(environ["JEPATH_PROCTHOR_AUTHKEY"]) == 32
        assert environ["JEPATH_PROCTHOR_PARENT_PID"] == str(os.getpid())
        assert s["pid"] == s["pgid"] == s["sid"] == e.server_pid != os.getpid()
    assert os.listdir(private_tmp) == []


@pytest.mark.parametrize("tmpdir", ["relative", "empty"])
def test_a_relative_or_empty_tmpdir(world, private_tmp, monkeypatch, tmpdir):
    """The server runs inside its private directory, so that directory must be absolute."""
    sub = Path(private_tmp) / "cwd"
    (sub / "t").mkdir(parents=True)
    monkeypatch.chdir(sub)
    monkeypatch.setenv("TMPDIR", "t" if tmpdir == "relative" else "")
    if tmpdir == "empty":
        monkeypatch.setattr(tempfile, "tempdir", private_tmp)  # where an empty TMPDIR lands
    with make_env(world.yaml) as e:
        private = e.request("stats")["cwd"]
        assert os.path.isabs(private) and os.path.isdir(private)
        e.step(10)
    assert os.listdir(sub / "t") == [] and _servers_under(private_tmp) == []


def test_the_servers_temporary_directories_go_with_the_client(world, private_tmp, monkeypatch):
    """AI2-THOR's pipe server makes a temporary directory that the server's exit never removes:
    under the server's own TMPDIR (the client's private directory) it goes with that."""
    monkeypatch.setenv("JEPATH_FAKE_THOR_TMP_DIR", "1")
    with make_env(world.yaml) as e:
        s = e.request("stats")
        assert os.path.dirname(s["tmp_dir"]) == s["environ"]["TMPDIR"]
    assert os.listdir(private_tmp) == []


@pytest.mark.parametrize("child", ["1", "untracked"], ids=["tracked", "untracked"])
def test_close_is_idempotent_and_leaves_nothing(world, private_tmp, monkeypatch, child):
    monkeypatch.setenv("JEPATH_FAKE_THOR_CHILD", child)
    e = make_env(world.yaml)
    server, unity = e.server_pid, e.request("stats")["child_pid"]
    assert os.getpgid(unity) == server  # the player's stand-in shares the server's group
    e.close()
    e.close()
    assert not _alive(server) and _wait_gone([unity], 5.0)
    assert os.listdir(private_tmp) == [] and _servers_under(private_tmp) == []
    with pytest.raises(ProcTHORServerError, match="closed"):
        e.step(10)
    assert len(e.pose()) == 3  # a closed environment still reads its cached pose


def test_a_garbage_collected_env_stops_its_server(world, private_tmp, monkeypatch):
    monkeypatch.setenv("JEPATH_FAKE_THOR_CHILD", "1")
    e = make_env(world.yaml)
    server, unity = e.server_pid, e.request("stats")["child_pid"]
    del e
    gc.collect()
    assert _wait_gone([server, unity], 10.0)
    assert os.listdir(private_tmp) == []


def _expect_dead_client(e: ProcTHORNavEnv, pids: list[int], private_tmp: str, first: Exception):
    """After a server failure: the group is gone, every call raises the same error at once."""
    assert isinstance(first, ProcTHORServerError) and not isinstance(first, RuntimeError)
    assert _wait_gone(pids, 5.0)
    assert os.listdir(private_tmp) == []
    calls = (
        lambda: e.step(10),
        lambda: e.restore(240.0, 160.0, 0.0),
        lambda: e.reset(),
        lambda: e.reachable(0.25),
        lambda: e.frame(),
        lambda: e.pose(),
        lambda: e.velocity(),
        lambda: e.state_row(),
    )
    t0 = time.monotonic()
    for call in calls:
        with pytest.raises(ProcTHORServerError) as err:
            call()
        assert str(err.value) == str(first)
    assert time.monotonic() - t0 < 1.0
    e.close()
    e.close()


def _first_failure(call: Any) -> Exception:
    """Run ``call``; return the exception it raised, failing if a RuntimeError handler would
    have swallowed it as a refused teleport."""
    try:
        try:
            call()
        except RuntimeError as swallowed:  # what a collector does with a refused teleport
            pytest.fail(f"a server failure surfaced as a RuntimeError: {swallowed}")
    except ProcTHORServerError as err:
        return err
    pytest.fail("no failure")


def test_a_request_timeout_kills_the_group(world, private_tmp, monkeypatch):
    monkeypatch.setenv("JEPATH_FAKE_THOR_CHILD", "1")
    monkeypatch.setenv("JEPATH_FAKE_THOR_HANG_OP", "nav")
    monkeypatch.setenv("JEPATH_PROCTHOR_STEP_TIMEOUT", "3")
    e = make_env(world.yaml)
    pids = [e.server_pid, e.request("stats")["child_pid"]]
    first = _first_failure(lambda: e.step(10))
    assert "no reply to 'nav' within 3 s" in str(first)
    assert "listening on" in str(first)  # the tail of the server log
    _expect_dead_client(e, pids, private_tmp, first)


def test_a_server_death_kills_the_group(world, private_tmp, monkeypatch):
    monkeypatch.setenv("JEPATH_FAKE_THOR_CHILD", "1")
    monkeypatch.setenv("JEPATH_FAKE_THOR_TMP_DIR", "1")
    monkeypatch.setenv("JEPATH_FAKE_THOR_DIE_OP", "teleport:2")  # the restore's
    e = make_env(world.yaml)
    pids = [e.server_pid, e.request("stats")["child_pid"]]
    first = _first_failure(lambda: e.restore(240.0, 160.0, 0.0))
    assert "connection died" in str(first) and "'teleport'" in str(first)
    _expect_dead_client(e, pids, private_tmp, first)


def test_a_hang_during_construction_leaves_nothing(world, private_tmp, monkeypatch):
    monkeypatch.setenv("JEPATH_FAKE_THOR_HANG_OP", "teleport:1")  # the constructor's reset
    monkeypatch.setenv("JEPATH_PROCTHOR_STEP_TIMEOUT", "3")
    with pytest.raises(ProcTHORServerError, match="no reply to 'teleport'"):
        make_env(world.yaml)
    assert _servers_under(private_tmp) == [] and os.listdir(private_tmp) == []


def test_an_error_reply_kills_the_server_with_its_traceback(world, private_tmp, monkeypatch):
    root = Path(private_tmp) / "bad"
    (root / "houses").mkdir(parents=True)
    house = root / "houses" / "bad.json"
    house.write_text("{ not json")
    bad = ProcTHORScenario(
        name="bad", split="train", house_index=0, house_json="houses/bad.json",
        house_md5=file_md5(house),
    )
    write_scenario(bad, root / "bad.yaml")
    with pytest.raises(ProcTHORServerError, match="the server failed 'init'") as err:
        make_env(root / "bad.yaml")
    assert "JSONDecodeError" in str(err.value) and "Traceback" in str(err.value)
    shutil.rmtree(root)
    with make_env(world.yaml) as e:
        server = e.server_pid
        with pytest.raises(ProcTHORServerError, match="unknown op 'bogus'"):
            e.request("bogus")
        assert _wait_gone([server], 5.0)
    assert _servers_under(private_tmp) == []


def test_log_tails_reach_the_error(world, private_tmp, monkeypatch):
    log = Path(private_tmp) / "run.server.log"
    monkeypatch.setenv("JEPATH_PROCTHOR_SERVER_LOG", str(log))
    monkeypatch.setenv("JEPATH_FAKE_THOR_UNITY_LOGS", "1")
    monkeypatch.setenv("JEPATH_FAKE_THOR_DIE_OP", "nav")
    e = make_env(world.yaml)
    message = str(_first_failure(lambda: e.step(10)))
    assert f"last 30 lines of {log}" in message and "listening on" in message
    for name in ("Player.log", "unity.log"):
        assert f"fake {name} line 39" in message and f"fake {name} line 10" in message
        assert f"fake {name} line 9\n" not in message + "\n"
        copy = Path(f"{log}.{name}")
        assert copy.is_file() and len(copy.read_text().splitlines()) == 40
    assert log.is_file()


def test_a_server_that_exits_before_listening(world, private_tmp, monkeypatch):
    monkeypatch.setenv("JEPATH_PROCTHOR_SERVER", str(REPO / "jepath/envs/procthor/kinematics.py"))
    t0 = time.monotonic()
    with pytest.raises(ProcTHORServerError, match=r"exited \(exit code 0\) before connecting"):
        make_env(world.yaml)
    assert time.monotonic() - t0 < 20.0 and os.listdir(private_tmp) == []


def test_a_server_that_never_listens_hits_the_connect_timeout(world, private_tmp, monkeypatch):
    monkeypatch.setenv("JEPATH_FAKE_THOR_START_DELAY", "60")
    monkeypatch.setenv("JEPATH_PROCTHOR_CONNECT_TIMEOUT", "1.5")
    with pytest.raises(ProcTHORServerError, match="could not reach the server within 1.5"):
        make_env(world.yaml)
    assert _servers_under(private_tmp) == [] and os.listdir(private_tmp) == []


def test_the_server_exits_when_its_parent_is_not_the_client(tmp_path):
    env = dict(os.environ, JEPATH_PROCTHOR_AUTHKEY="00" * 16, JEPATH_PROCTHOR_PARENT_PID="1")
    proc = subprocess.run(
        [sys.executable, str(FAKE_SERVER), "--address", str(tmp_path / "x.sock")],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0 and "already gone" in proc.stderr
    assert not (tmp_path / "x.sock").exists()


@pytest.mark.parametrize("busy", [False, True], ids=["idle server", "busy server"])
def test_killing_the_client_takes_the_server_group_down(world, private_tmp, monkeypatch, busy):
    """An idle server sees its socket close; a busy one only gets the death signal, and ends
    by killing its own group (a player its shutdown hook does not know included)."""
    monkeypatch.setenv("JEPATH_FAKE_THOR_CHILD", "untracked")
    if busy:
        monkeypatch.setenv("JEPATH_FAKE_THOR_HANG_OP", "nav")
        monkeypatch.setenv("JEPATH_PROCTHOR_STEP_TIMEOUT", "600")
    script = textwrap.dedent(
        f"""
        import time
        from jepath.envs.procthor import env as thor_env
        thor_env.X11_SOCKET_DIR = {thor_env.X11_SOCKET_DIR!r}
        e = thor_env.ProcTHORNavEnv({str(world.yaml)!r})
        print("PIDS", e.server_pid, e.request("stats")["child_pid"], flush=True)
        if {busy!r}:
            print("BUSY", flush=True)
            e.step(10)
        time.sleep(600)
        """
    )
    client = subprocess.Popen(
        [sys.executable, "-c", script],
        stdout=subprocess.PIPE,
        text=True,
        env=dict(os.environ, PYTHONPATH=str(REPO)),
    )
    try:
        line = ""
        while not line.startswith("PIDS"):
            line = client.stdout.readline()
            assert line, "the client exited before printing the pids"
        server, unity = (int(v) for v in line.split()[1:])
        if busy:
            assert client.stdout.readline().strip() == "BUSY"
            time.sleep(1.0)
        assert _alive(server) and _alive(unity) and os.getpgid(unity) == server
        client.kill()
        client.wait(timeout=10)
        assert _wait_gone([server, unity], 10.0), "the server group survived its client"
    finally:
        client.kill()
        client.wait(timeout=10)
    assert _servers_under(private_tmp) == []


# ------------------------------------------------------- server handlers, stub controller


class _Event:
    def __init__(self, action: str, pose: dict, success: bool = True, error: str = "",
                 ret: Any = None, frame: Any = None, objects: int = 0) -> None:
        self.metadata = {
            "lastAction": action,
            "lastActionSuccess": success,
            "errorMessage": error,
            "actionReturn": ret,
            "objects": [{}] * objects,
            "agent": {
                "position": {"x": pose["x"], "y": pose["y"], "z": pose["z"]},
                "rotation": {"x": 0.0, "y": pose["rot_y"], "z": 0.0},
                "cameraHorizon": pose["horizon"],
            },
        }
        self.frame = frame


class _StubController:
    """Enough of AI2-THOR's Controller: records every step, moves with the planar model."""

    def __init__(self, **kwargs: Any) -> None:
        self.init_kwargs = kwargs
        self.calls: list[tuple[str, dict]] = []
        self.size = (kwargs["width"], kwargs["height"])
        self.pose = {"x": 10.25, "y": 0.9009998, "z": 8.25, "rot_y": 0.0, "horizon": 30.0}
        self.house = (True, "")
        self.blocked: set[str] = set()
        self.refuse_teleport = False
        self.stopped = 0
        self.last_event = self._event("CreateHouse")

    def _event(self, action: str, ok: bool = True, error: str = "", ret: Any = None,
               render: bool = True) -> _Event:
        if action == "CreateHouse":
            ok, error = self.house
        frame = np.full((self.size[1], self.size[0], 3), 5, np.uint8) if render else None
        return _Event(action, self.pose, ok, error, ret, frame, objects=7)

    def step(self, action: str, **kwargs: Any) -> _Event:
        self.calls.append((action, dict(kwargs)))
        ok, error, ret = True, "", None
        if action.startswith("Move") and action in self.blocked:
            ok, error = False, "blocked"
        elif action.startswith(("Move", "Rotate")):
            x, z, rot_y = kinematics.apply_primitive_2d(
                self.pose["x"], self.pose["z"], self.pose["rot_y"], action, kwargs
            )
            self.pose.update(x=x, z=z, rot_y=rot_y)
        elif action == "Teleport":
            if self.refuse_teleport:
                ok, error = False, "InvalidOperationException: nope"
            else:
                position = kwargs["position"]
                self.pose.update(
                    x=position["x"], y=position["y"], z=position["z"],
                    rot_y=kwargs["rotation"]["y"], horizon=kwargs["horizon"],
                )
        elif action == "GetReachablePositions":
            ret = (
                [{"x": x, "y": self.pose["y"], "z": 8.0} for x in (10.0, 10.25, 10.5, 10.75)]
                if kwargs["gridSize"] >= 0.25
                else []
            )
        render = kwargs.get("renderImage", True) and action != "GetReachablePositions"
        self.last_event = self._event(action, ok, error, ret, render)
        return self.last_event

    def stop(self) -> None:
        self.stopped += 1


class _StubServer(ThorServer):
    def __init__(self) -> None:
        super().__init__()
        self.stub: Any = None
        self.house = (True, "")

    def _make_controller(self, **kwargs: Any) -> _StubController:
        self.stub = _StubController(**kwargs)
        self.stub.house = self.house
        self.stub.last_event = self.stub._event("CreateHouse")
        return self.stub

    def _ai2thor_version(self) -> str:
        return "stub"


@pytest.fixture
def thor(tmp_path, monkeypatch):
    monkeypatch.setenv("DISPLAY", ":81")
    house = tmp_path / "house.json"
    house.write_text(json.dumps({"objects": [{}, {}, {}, {}], "rooms": []}))
    request = {
        "op": "init", "house_json": str(house), "player": "/p/thor", "width": 320,
        "height": 240, "fov": 90.0, "quality": "Medium",
    }
    return _StubServer(), request, house


def test_server_init_builds_the_controller_of_the_paper_runs(thor):
    server, request, house = thor
    reply = server.handle(request)
    kwargs = server.stub.init_kwargs
    assert kwargs.pop("scene") == json.loads(house.read_text())
    assert kwargs == dict(
        local_executable_path="/p/thor", width=320, height=240, fieldOfView=90.0,
        gridSize=0.25, snapToGrid=False, rotateStepDegrees=30, renderDepthImage=False,
        renderInstanceSegmentation=False, quality="Medium", server_timeout=900,
        server_start_timeout=1200, x_display=":81",
    )
    assert server.stub.calls == [
        ("GetReachablePositions", {"gridSize": 0.25, "raise_for_failure": True})
    ]
    assert reply["ground_y"] == reply["spawn_pose"]["y"] == pytest.approx(0.9009998)
    counts = (reply["n_objects"], reply["n_house_objects"], reply["ai2thor_version"])
    assert counts == (7, 4, "stub")
    with pytest.raises(RuntimeError, match="after init"):
        server.handle(request)


def test_server_init_requires_the_house_to_be_built(thor):
    server, request, _ = thor
    server.house = (False, "room 3 has no floor")
    with pytest.raises(RuntimeError, match=r"CreateHouse did not succeed.*room 3 has no floor"):
        server.handle(request)


def test_server_ops_before_init_and_shutdown(thor):
    server, request, _ = thor
    with pytest.raises(RuntimeError, match="before init"):
        server.handle({"op": "nav"})
    with pytest.raises(ValueError, match="unknown op"):
        server.handle({"op": "launch"})
    server.shutdown()
    server.handle(request)
    stub = server.stub
    server.shutdown()
    server.shutdown()
    assert stub.stopped == 1


@pytest.mark.parametrize("render", [True, False])
def test_server_nav_calls(thor, render):
    server, request, _ = thor
    server.handle(request)
    server.stub.calls.clear()
    server.stub.blocked = {"MoveAhead"}
    nav = dict(op="nav", forward=1, strafe=1, turn=1, step_m=0.5, turn_deg=30.0, render=render)
    reply = server.handle(nav)
    assert server.stub.calls == [
        ("RotateLeft", {"degrees": 15.0, "renderImage": False}),
        ("MoveAhead", {"moveMagnitude": 0.5, "renderImage": False}),
        ("MoveRight", {"moveMagnitude": 0.5, "renderImage": False}),
        ("RotateLeft", {"degrees": 15.0, "renderImage": render}),
    ]
    assert reply["moves_ok"] == [False, True]
    assert ("frame" in reply) is render
    idle = server.handle({**nav, "forward": 0, "strafe": 0, "turn": 0, "render": True})
    assert server.stub.calls[-1] == ("Pass", {"renderImage": True}) and idle["moves_ok"] == []


def test_server_teleport_is_a_plain_teleport(thor):
    server, request, _ = thor
    server.handle(request)
    server.stub.calls.clear()
    reply = server.handle(dict(op="teleport", x=1.0, y=0.9, z=2.0, rot_y=123.456))
    assert server.stub.calls == [
        (
            "Teleport",
            dict(
                position=dict(x=1.0, y=0.9, z=2.0), rotation=dict(x=0, y=123.456, z=0),
                horizon=0.0, standing=True, renderImage=False,
            ),
        )
    ]
    assert reply["accepted"] is True and reply["thor_error"] is None and "frame" not in reply
    server.stub.refuse_teleport = True
    refused = server.handle(dict(op="teleport", x=1.0, y=0.9, z=2.0, rot_y=0.0))
    assert refused["accepted"] is False and "nope" in refused["thor_error"]


def test_server_reachable_frame_and_builtin_replies(thor):
    server, request, _ = thor
    replies = [server.handle(request)]
    server.stub.calls.clear()
    replies.append(server.handle({"op": "reachable", "grid": 0.25}))
    assert replies[-1]["points"][0] == [10.0, 0.9009998, 8.0]
    with pytest.raises(RuntimeError, match="returned no point"):
        server.handle({"op": "reachable", "grid": 0.1})
    replies.append(server.handle({"op": "frame"}))
    assert server.stub.calls[-1] == ("Pass", {"renderImage": True})
    assert replies[-1]["shape"] == [240, 320, 3] and len(replies[-1]["frame"]) == 240 * 320 * 3
    nav = dict(op="nav", forward=1, strafe=0, turn=1, step_m=0.5, turn_deg=30.0, render=True)
    replies.append(server.handle(nav))
    replies.append(server.handle(dict(op="teleport", x=1.0, y=0.9, z=2.0, rot_y=3.0)))

    def builtin(obj: Any) -> bool:
        if type(obj).__module__ != "builtins":
            return False
        if isinstance(obj, dict):
            return all(builtin(k) and builtin(v) for k, v in obj.items())
        if isinstance(obj, (list, tuple)):
            return all(builtin(v) for v in obj)
        return True

    assert all(builtin(reply) for reply in replies)  # the wire never carries numpy objects


#: A stand-in ``ai2thor`` package for the real ``server.py``: a Controller moving with the planar
#: model, recording what the server process saw in ``$JEPATH_STUB_THOR_RECORD``.
_STUB_AI2THOR = {
    "__init__.py": "__version__ = '5.0.0'\n",
    "controller.py": textwrap.dedent(
        """
        import json, os, sys
        import numpy as np
        import kinematics

        class _Event:
            def __init__(self, action, ok, pose, ret, render):
                self.metadata = {
                    "lastAction": action, "lastActionSuccess": ok, "errorMessage": "",
                    "actionReturn": ret, "objects": [{}] * 5,
                    "agent": {
                        "position": {"x": pose[0], "y": 0.9, "z": pose[1]},
                        "rotation": {"x": 0.0, "y": pose[2], "z": 0.0},
                        "cameraHorizon": pose[3],
                    },
                }
                self.frame = np.full((240, 320, 3), 7, np.uint8) if render else None

        class Controller:
            def __init__(self, **kwargs):
                self.pose = [3.0, 2.0, 0.0, 30.0]
                self.calls = []
                self.record = {
                    "kwargs": {k: v for k, v in kwargs.items() if k != "scene"},
                    "jepath_imported": any(m.split(".")[0] == "jepath" for m in sys.modules),
                    "procthor_dir_on_path": any(
                        os.path.isfile(os.path.join(p or ".", "env.py")) for p in sys.path
                    ),
                    "cwd": os.getcwd(),
                }
                self.last_event = _Event("CreateHouse", True, self.pose, None, True)

            def step(self, action, **kwargs):
                self.calls.append([action, kwargs])
                ret = None
                if action == "Teleport":
                    p = kwargs["position"]
                    self.pose = [p["x"], p["z"], kwargs["rotation"]["y"], kwargs["horizon"]]
                elif action.startswith(("Move", "Rotate")):
                    x, z, r = kinematics.apply_primitive_2d(*self.pose[:3], action, kwargs)
                    self.pose[:3] = [x, z, r]
                elif action == "GetReachablePositions":
                    ret = [{"x": 3.0, "y": 0.9, "z": 2.0}, {"x": 3.25, "y": 0.9, "z": 2.0}]
                render = kwargs.get("renderImage", True) and action != "GetReachablePositions"
                self.last_event = _Event(action, True, self.pose, ret, render)
                return self.last_event

            def stop(self):
                with open(os.environ["JEPATH_STUB_THOR_RECORD"], "w") as handle:
                    json.dump({**self.record, "calls": self.calls}, handle)
        """
    ),
}


def test_the_real_server_script_runs_by_path(world, private_tmp, monkeypatch, tmp_path):
    """``server.py`` as the client starts it (by file path, scrubbed environment), in front of a
    stand-in ``ai2thor``: the start-up path, the lazy imports and every handler of the wire."""
    package = tmp_path / "site" / "ai2thor"
    package.mkdir(parents=True)
    for name, text in _STUB_AI2THOR.items():
        (package / name).write_text(text)
    python = tmp_path / "python"  # PYTHONPATH is scrubbed: the interpreter wrapper sets it
    python.write_text(
        f"#!/bin/sh\nPYTHONPATH={package.parent} exec {sys.executable} \"$@\"\n"
    )
    python.chmod(0o755)
    record = tmp_path / "record.json"
    monkeypatch.setenv("JEPATH_PROCTHOR_PYTHON", str(python))
    monkeypatch.delenv("JEPATH_PROCTHOR_SERVER")
    monkeypatch.setenv("JEPATH_STUB_THOR_RECORD", str(record))
    with make_env(world.yaml) as e:
        assert (e.ai2thor_version, e.n_objects, e.agent_y) == ("5.0.0", 5, 0.9)
        assert tuple(e.restore(240.0, 160.0, 90.0)) == (240.0, 160.0, 90.0)
        frame = e.frame()
        e.step(14)  # forward + strafe right + turn left
        assert frame.shape == (240, 320, 3) and (frame == 7).all()
        dx, dy = _doom_step(105.0, 1, 1)  # the moves run after the first 15-degree half turn
        assert tuple(e.pose()) == pytest.approx((240.0 + dx, 160.0 + dy, 120.0))
        assert e.reachable(0.1) == [[3.0, 0.9, 2.0], [3.25, 0.9, 2.0]]
    seen = json.loads(record.read_text())
    assert not seen["jepath_imported"] and not seen["procthor_dir_on_path"]
    assert seen["kwargs"]["x_display"] == ":99" and seen["kwargs"]["quality"] == "Medium"
    assert [c[0] for c in seen["calls"]] == [
        "GetReachablePositions", "Teleport", "Teleport", "Pass", "RotateLeft", "MoveAhead",
        "MoveRight", "RotateLeft", "GetReachablePositions",
    ]
    renders = [c[1].get("renderImage") for c in seen["calls"][3:8]]
    assert renders == [True, False, False, False, True]
    assert os.listdir(private_tmp) == []


# -------------------------------------------------------------------------- the real engine


#: The process environment and X socket directory before any fixture of this module patched them.
_REAL_ENVIRON = dict(os.environ)
_REAL_X11_SOCKET_DIR = thor_env.X11_SOCKET_DIR


@pytest.fixture
def real_engine(monkeypatch):
    """Undo, for one test, what the fake-engine fixtures changed; skip without AI2-THOR."""
    monkeypatch.setattr(thor_env, "X11_SOCKET_DIR", _REAL_X11_SOCKET_DIR)
    for name in {*os.environ, *_REAL_ENVIRON}:
        prefixes = ("JEPATH_PROCTHOR_", "JEPATH_FAKE_THOR_")
        if name.startswith(prefixes) or name in ("DISPLAY", "TMPDIR"):
            if name in _REAL_ENVIRON:
                monkeypatch.setenv(name, _REAL_ENVIRON[name])
            else:
                monkeypatch.delenv(name, raising=False)
    try:
        check_display()
        thor_env.resolve_player()
    except ProcTHORServerError as err:
        pytest.skip(f"AI2-THOR is not available here: {str(err).splitlines()[0]}")
    python = os.environ.get("JEPATH_PROCTHOR_PYTHON") or sys.executable
    probe = subprocess.run([python, "-c", "import ai2thor"], capture_output=True)
    if probe.returncode != 0:
        pytest.skip(f"{python} cannot import ai2thor (set JEPATH_PROCTHOR_PYTHON)")


@pytest.mark.engine
def test_the_paper_prelude_lands_on_the_start_and_renders_the_reference_frame(real_engine):
    """Pair 0 of pth_train_03338 (long horizon), as the planner starts it: the recorded approach
    lands on the start row within the rows' 3-decimal rounding, and the start view matches the
    frame of the renderer the training data were made with (Mesa llvmpipe, docs/PROCTHOR.md)."""
    rows = _data_rows(BENCHMARK / "pairs" / "long_horizon" / "pth_train_03338.txt")
    row = rows[0]
    spawn = tuple(float(v) for v in row[9:12])
    start = tuple(float(v) for v in row[1:4])
    with make_env(BENCHMARK / "scenarios" / "pth_train_03338.yaml") as e:
        e.reset(warmup=0)
        e.restore(*spawn)
        for action in row[13].split(","):
            e.step(int(action))
        pose = e.pose()
        frame = e.frame()
        assert math.hypot(pose.x - start[0], pose.y - start[1]) < 1e-3
        assert abs(kinematics.wrap180(pose.yaw - start[2])) < 1e-3
        reference = np.load(BENCHMARK / "render_check" / "pth_train_03338_long_horizon_p000.npz")
        diff = np.abs(frame.astype(np.int16) - reference["frame"].astype(np.int16))
        # The software renderer does not give the same frame twice: over 13 runs of this
        # sequence on the reference renderer, three distinct start frames came out, 0, 3.70 and
        # 3.76 % of their pixels off the reference by one grey level.
        assert int(diff.max()) <= 1 and float((diff.max(axis=-1) > 0).mean()) <= 0.05
        assert e.n_moves_blocked == 0

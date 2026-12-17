"""Action table, scenario dispatch and the ViZDoom adapter.

The engine tests need ViZDoom (``pip install "jepath[vizdoom]"``) and skip without it. The pose
and frame references were recorded with ViZDoom 1.2.4 on x86-64 Linux; frame hashes are only
asserted on that platform.
"""

from __future__ import annotations

import hashlib
import math
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import jepath.envs
from jepath.config import REPO_ROOT
from jepath.envs import engine_of, make_env
from jepath.envs.actions import NAV_BUTTONS, NAV_TABLE, action_name, build_action_table
from jepath.envs.base import NavEnv, RestoreError

MAPS_DIR = REPO_ROOT / "benchmark" / "padoom" / "maps"
NAV_LISTING = (
    "IDLE TURN_LEFT TURN_RIGHT MOVE_RIGHT MOVE_RIGHT+TURN_LEFT MOVE_RIGHT+TURN_RIGHT MOVE_LEFT "
    "MOVE_LEFT+TURN_LEFT MOVE_LEFT+TURN_RIGHT MOVE_BACKWARD MOVE_FORWARD MOVE_FORWARD+TURN_LEFT "
    "MOVE_FORWARD+TURN_RIGHT MOVE_FORWARD+MOVE_RIGHT MOVE_FORWARD+MOVE_RIGHT+TURN_LEFT "
    "MOVE_FORWARD+MOVE_RIGHT+TURN_RIGHT MOVE_FORWARD+MOVE_LEFT MOVE_FORWARD+MOVE_LEFT+TURN_LEFT "
    "MOVE_FORWARD+MOVE_LEFT+TURN_RIGHT"
).split()

#: Reference sequence on MAP001: engine seed 0, restore (44, -100, 248.076) after the warm-up,
#: then 40 actions drawn by ``np.random.default_rng(0).integers(0, 19, size=40)``.
REFERENCE_POSE_SHA1 = "bba865b41087e403453f528f52974e7de0638dee"
REFERENCE_FRAMES_MD5 = {
    (0.0, 16): "f0229324bc2e3248830f4558c1ccdc1c",
    (0.25, 16): "4663bf9a86ee7c21f5bfc68356f4e9c9",
    (0.25, 17): "60271a487a5caeb4c7fcbf5ac7d8cde4",
}
REFERENCE_PLATFORM = platform.system() == "Linux" and platform.machine() == "x86_64"


# ------------------------------------------------------------------ actions (no engine)


def test_nav_table() -> None:
    assert NAV_TABLE.shape == (19, 6) and NAV_TABLE.dtype == np.int64
    assert [action_name(a) for a in range(19)] == NAV_LISTING
    assert not NAV_TABLE.flags.writeable
    assert np.array_equal(build_action_table(NAV_BUTTONS), NAV_TABLE)


def test_action_table_rules() -> None:
    # MOVE_BACKWARD is only pressed alone; the idle action is action 0.
    backward = NAV_BUTTONS.index("MOVE_BACKWARD")
    assert all(row[backward] == 0 or row.sum() == 1 for row in NAV_TABLE)
    assert NAV_TABLE[0].sum() == 0
    turns = build_action_table(["MOVE_FORWARD", "TURN_LEFT", "TURN_RIGHT"])
    assert turns.tolist() == [[0, 0, 0], [0, 0, 1], [0, 1, 0], [1, 0, 0], [1, 0, 1], [1, 1, 0]]
    # The button order permutes the rows: the index of an action depends on it.
    other = build_action_table(NAV_BUTTONS[::-1])
    assert other.shape == (19, 6) and not np.array_equal(other[:, ::-1], NAV_TABLE)


# ------------------------------------------------------------------ dispatch (no engine)


def test_engine_of(tmp_path) -> None:
    assert engine_of(MAPS_DIR / "MAP001.cfg") == "vizdoom"
    scenario = tmp_path / "maze.yaml"
    scenario.write_text("engine: dmlab\nmaze_seed: 3\n")
    assert engine_of(scenario) == "dmlab"
    scenario.write_text("engine: unknown\n")
    with pytest.raises(ValueError):
        engine_of(scenario)
    with pytest.raises(ValueError):
        engine_of(tmp_path / "map.wad")
    with pytest.raises(FileNotFoundError):
        engine_of(tmp_path / "missing.cfg")


def test_importing_envs_loads_no_simulator() -> None:
    code = "import sys, jepath.envs, jepath.envs.topdown; print('vizdoom' in sys.modules)"
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        env={"PYTHONPATH": str(REPO_ROOT), "PYTHONDONTWRITEBYTECODE": "1"},
    )
    assert out.stdout.strip() == "False"


# ------------------------------------------------------------------ the ViZDoom adapter

engine = pytest.mark.engine


@pytest.fixture(scope="module")
def vizdoom_module():
    return pytest.importorskip("vizdoom")


def reference_run(view_bob: float, warmup: int) -> tuple[np.ndarray, np.ndarray]:
    """Poses ``(41, 5)`` float64 ``(x, y, yaw, vx, vy)`` and frames ``(41, 240, 320, 3)``."""
    with make_env(MAPS_DIR / "MAP001.cfg", seed=0, view_bob=view_bob) as env:
        env.reset(warmup=warmup)
        env.restore(44.0, -100.0, 248.076)
        poses, frames = [(*env.pose(), *env.velocity())], [env.frame()]
        for action in np.random.default_rng(0).integers(0, 19, size=40):
            env.step(int(action))
            poses.append((*env.pose(), *env.velocity()))
            frames.append(env.frame())
    return np.array(poses, dtype=np.float64), np.stack(frames)


@engine
@pytest.mark.parametrize("view_bob, warmup", sorted(REFERENCE_FRAMES_MD5))
def test_reference_sequence(vizdoom_module, view_bob: float, warmup: int) -> None:
    poses, frames = reference_run(view_bob, warmup)
    assert hashlib.sha1(poses.tobytes()).hexdigest() == REFERENCE_POSE_SHA1
    assert frames.shape == (41, 240, 320, 3) and frames.dtype == np.uint8
    if not REFERENCE_PLATFORM or vizdoom_module.__version__ != "1.2.4":
        pytest.skip("frame references were recorded with ViZDoom 1.2.4 on x86-64 Linux")
    assert hashlib.md5(frames.tobytes()).hexdigest() == REFERENCE_FRAMES_MD5[(view_bob, warmup)]


@engine
def test_adapter_surface(vizdoom_module) -> None:
    with make_env(MAPS_DIR / "MAP001.cfg", seed=3) as env:
        assert isinstance(env, NavEnv)
        assert (env.engine, env.scenario, env.seed) == ("vizdoom", "MAP001", 3)
        assert env.num_actions == 19 and env.frame_skip == 4 and env.frame_size == (240, 320)
        assert env.buttons == NAV_BUTTONS and np.array_equal(env.action_table, NAV_TABLE)
        assert env.episodes_started == 0
        env.reset()
        env.reset(warmup=0)
        assert env.episodes_started == 2
        assert env.pose()[:2] == (-184.0, 256.0)  # the map's player start
        assert env.velocity() == (0.0, 0.0)
        row = env.state_row()
        assert list(row) == [
            "health", "armor", "ammo2", "position_x", "position_y", "position_z",
            "angle", "pitch", "roll",
        ]  # fmt: skip
        assert (row["health"], row["armor"], row["ammo2"]) == (100, 0, 50)
        assert all(isinstance(row[k], int) for k in ("health", "armor", "ammo2"))
        frame = env.frame()
        assert frame.shape == (240, 320, 3) and frame.dtype == np.uint8
        assert not env.episode_finished()
        with pytest.raises(IndexError):
            env.step(19)
        with pytest.raises(ValueError):
            env.reset(warmup=-1)


@engine
def test_restore(vizdoom_module) -> None:
    with make_env(MAPS_DIR / "MAP001.cfg", seed=0) as env:
        env.reset()
        # Positions truncate to 1/65536 of a unit, headings to 360/65536 of a degree.
        landed = env.restore(64.715, -292.924, 248.071)
        assert landed == (64.71499633789062, -292.9239959716797, 248.06579595619482)
        assert env.restore(10.0, 20.0, 90.0).yaw == 90.00000002095476
        # A representable velocity is restored as asked; 0.1 is not representable.
        env.restore(64.715, -292.924, 248.071, 5.0, 0.0)
        assert env.velocity() == (5.0, 0.0)
        with pytest.raises(RestoreError, match="velocity mismatch"):
            env.restore(64.715, -292.924, 248.071, 0.1, 0.0)
        # Restoring an engine read of a moving state is exact.
        env.reset()
        env.restore(44.0, -100.0, 248.076)
        for action in (10, 10, 11, 12, 13):
            env.step(action)
        pose, velocity = env.pose(), env.velocity()
        assert env.restore(*pose, *velocity) == pose and env.velocity() == velocity
        with pytest.raises(ValueError):
            env.restore(math.nan, 0.0, 0.0)


@engine
def test_dead_input_window(vizdoom_module) -> None:
    """After a new episode the engine ignores input for 7 tics."""
    with make_env(MAPS_DIR / "MAP001.cfg", seed=0, frame_skip=1) as env:
        env.reset(warmup=0)
        start = env.pose()
        moved = []
        for _ in range(9):
            env.step(10)  # MOVE_FORWARD for one tic
            moved.append(round(math.hypot(env.pose().x - start.x, env.pose().y - start.y), 3))
    assert moved == [0.0] * 7 + [1.562, 4.541]


@engine
def test_turn_accelerates_while_held(vizdoom_module) -> None:
    """Holding a turn button turns slowly for 5 tics, then fast; a restore keeps that history."""
    with make_env(MAPS_DIR / "MAP001.cfg", seed=0) as env:
        env.reset()
        previous = env.restore(*env.pose())
        turned = []
        for _ in range(4):
            env.step(1)  # TURN_LEFT: counter-clockwise, the heading grows
            yaw = env.pose().yaw
            turned.append(round((yaw - previous.yaw) % 360.0, 3))
            previous = env.pose()
        assert turned == [7.031, 22.852, 28.125, 28.125]
        # A restore sets pose and velocity but not the turn history: the next turn is fast.
        env.restore(*env.pose())
        env.step(1)
        assert round((env.pose().yaw - previous.yaw) % 360.0, 3) == 28.125


@engine
@pytest.mark.parametrize(
    "name, steps, heights",
    [
        ("MAP001", [14.23, 31.3, 42.81, 50.57], [0.0] * 6),
        # MAP075's floor is at -8: a restore drops the body from height 0 and it lands 5 tics
        # later; an airborne body has no thrust, so the first action barely moves.
        ("MAP075", [0.06, 8.92, 27.72, 40.39], [0.0, 0.0, -1.0, -3.0, -6.0, -8.0]),
    ],
)
def test_restore_height(vizdoom_module, name, steps, heights) -> None:
    with make_env(MAPS_DIR / f"{name}.cfg", seed=0) as env:
        env.reset()
        start = env.pose()
        env.restore(*start)
        z = [env.state_row()["position_z"]]
        for _ in range(5):
            env.idle(1)
            z.append(env.state_row()["position_z"])
        assert z == heights
        env.reset()
        previous = env.restore(*start)
        moved = []
        for _ in range(4):
            env.step(10)
            pose = env.pose()
            moved.append(round(math.hypot(pose.x - previous.x, pose.y - previous.y), 2))
            previous = pose
        assert moved == steps


@engine
def test_wrong_button_order_is_refused(vizdoom_module, tmp_path) -> None:
    (tmp_path / "MAP001.wad").symlink_to(MAPS_DIR / "MAP001.wad")
    text = (MAPS_DIR / "MAP001.cfg").read_text()
    text = text.replace("TURN_RIGHT\n\t\tTURN_LEFT", "TURN_LEFT\n\t\tTURN_RIGHT")
    cfg = tmp_path / "swapped.cfg"
    cfg.write_text(text)
    # Same 0/1 table, but actions 1 and 2 would turn the other way.
    assert np.array_equal(build_action_table(NAV_BUTTONS[:4] + NAV_BUTTONS[:3:-1]), NAV_TABLE)
    with pytest.raises(ValueError, match="navigation table"):
        make_env(cfg)


@engine
@pytest.mark.parametrize("view_bob", [0.0, 0.25])
def test_working_directory_is_left_alone(vizdoom_module, tmp_path, monkeypatch, view_bob) -> None:
    """The engine configuration is private: the working directory is neither read nor written."""
    cwd = tmp_path / "cwd"
    (cwd / "_vizdoom").mkdir(parents=True)
    monkeypatch.chdir(cwd)
    # An engine configuration in the working directory that asks for the other view bob, and the
    # start-up script ViZDoom's own default configuration would execute (it writes a log file).
    ini = cwd / "_vizdoom.ini"
    ini.write_text(f"[Doom.ConsoleVariables]\nmovebob={0.25 - view_bob:g}\n")
    log = tmp_path / "autoexec.log"
    autoexec = cwd / "_vizdoom" / "autoexec.cfg"
    autoexec.write_text(f"logfile {log}\necho autoexec\n")
    before = ini.read_bytes(), autoexec.read_bytes()
    poses, frames = reference_run(view_bob, 16)
    assert hashlib.sha1(poses.tobytes()).hexdigest() == REFERENCE_POSE_SHA1
    assert sorted(p.name for p in cwd.iterdir()) == ["_vizdoom", "_vizdoom.ini"]
    assert [p.name for p in (cwd / "_vizdoom").iterdir()] == ["autoexec.cfg"]
    assert (ini.read_bytes(), autoexec.read_bytes()) == before
    assert not log.exists()
    if REFERENCE_PLATFORM and vizdoom_module.__version__ == "1.2.4":
        assert hashlib.md5(frames.tobytes()).hexdigest() == REFERENCE_FRAMES_MD5[(view_bob, 16)]


@engine
def test_working_directory_stays_empty(vizdoom_module, tmp_path, monkeypatch) -> None:
    """Building and closing an engine creates nothing in the working directory."""
    monkeypatch.chdir(tmp_path)
    with make_env(MAPS_DIR / "MAP001.cfg", seed=0) as env:
        env.reset()
    assert list(tmp_path.iterdir()) == []


def test_engine_config_names_no_working_directory() -> None:
    """The packaged engine configuration lists no search path or script under the working dir."""
    lines = (Path(jepath.envs.__file__).with_name("vizdoom_default.ini")).read_text().splitlines()
    paths = [line[len("Path=") :] for line in lines if line.startswith("Path=")]
    assert paths and not [p for p in paths if p == "." or p.startswith("./")]
    # The engine defaults are otherwise untouched: the view bob is set by the adapter.
    assert "movebob=0.25" in lines and "stillbob=0" in lines

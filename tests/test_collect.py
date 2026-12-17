"""The data collector (jepath/data/collect.py), route records and the dataset scripts.

Fast tests drive the collector through a small 2-D stand-in environment. Tests marked ``engine``
run ViZDoom on a released map; ``data`` tests use the tiny real sample in tests/data.
"""

from __future__ import annotations

import importlib.util
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from jepath.data.collect import (
    TABLE_COLUMNS,
    TRAINING,
    ExploreController,
    Recipe,
    collect,
    engine_settings,
    greedy_action,
    motion_primitives,
    sample_goal,
    sample_start,
    topdown_poses,
    turn_in_place,
    write_table,
)
from jepath.data.routes import Route, pose_line, read_route, route_files, write_route
from jepath.envs.actions import NAV_BUTTONS, NAV_TABLE
from jepath.envs.base import Pose, RestoreError
from jepath.envs.masks import WalkableMask
from jepath.envs.pathfinding import wall_distance_field

REPO = Path(__file__).resolve().parents[1]
SAMPLE = REPO / "tests" / "data" / "padoom_sample"
MAP001 = REPO / "benchmark" / "padoom" / "maps" / "MAP001.cfg"


def room_mask() -> WalkableMask:
    """A 600 x 600 room (ppu 0.25) with a wall across half of it."""
    grid = np.zeros((150, 150), dtype=bool)
    grid[5:-5, 5:-5] = True
    grid[70:80, 5:100] = False
    return WalkableMask(grid, xmin=-300.0, ymin=-300.0, ppu=0.25, name="room")


class FakeEnv:
    """A 2-D stand-in for an engine: 60 units per move, 28 degrees per turn, walls stop a move."""

    engine = "vizdoom"
    scenario = "room"
    frame_skip = 4
    frame_size = (4, 4)
    action_table = NAV_TABLE
    num_actions = len(NAV_TABLE)

    def __init__(self, mask: WalkableMask) -> None:
        self.mask = mask
        self._pose = (0.0, -200.0, 0.0)
        self.steps = 0

    def reset(self, warmup=None) -> None:
        self._pose = (0.0, -200.0, 0.0)

    def restore(self, x, y, yaw, vx=0.0, vy=0.0) -> Pose:
        if not self.mask.is_walkable(x, y):
            raise RestoreError("inside a wall")
        self._pose = (float(x), float(y), float(yaw) % 360.0)
        return self.pose()

    def step(self, action: int) -> None:
        self.steps += 1
        pressed = {b for b, on in zip(NAV_BUTTONS, NAV_TABLE[action]) if on}
        x, y, yaw = self._pose
        yaw = (yaw + 28.0 * (("TURN_LEFT" in pressed) - ("TURN_RIGHT" in pressed))) % 360.0
        forward = ("MOVE_FORWARD" in pressed) - ("MOVE_BACKWARD" in pressed)
        left = ("MOVE_LEFT" in pressed) - ("MOVE_RIGHT" in pressed)
        if forward or left:
            angle = math.radians(yaw) + math.atan2(left, forward)
            nx, ny = x + 60.0 * math.cos(angle), y + 60.0 * math.sin(angle)
            if self.mask.is_walkable(nx, ny):
                x, y = nx, ny
        self._pose = (x, y, yaw)

    def idle(self, substeps: int) -> None:
        pass

    def pose(self) -> Pose:
        return Pose(*self._pose)

    def velocity(self):
        return (0.0, 0.0)

    def state_row(self) -> dict:
        x, y, yaw = self._pose
        return {"health": 100, "armor": 0, "ammo2": 50, "position_x": x, "position_y": y,
                "position_z": 0.0, "angle": yaw, "pitch": 0.0, "roll": 0.0}  # fmt: skip

    def frame(self) -> np.ndarray:
        return np.full((4, 4, 3), self.steps % 256, dtype=np.uint8)

    def episode_finished(self) -> bool:
        return False

    def close(self) -> None:
        pass


def take(iterator, n):
    return [episode for _, episode in zip(range(n), iterator)]


# ---------------------------------------------------------------------------------- routes


def test_route_record_round_trip(tmp_path) -> None:
    poses = [[44.0, -100.0, 248.076], [44.0, -100.0, 255.1031], [45.9684, -114.0, 0.0]]
    route = Route(poses, [2, 10])
    path = write_route(tmp_path / "episode_000.txt", route, header="route episode_000")
    lines = path.read_text().splitlines()
    assert lines[0] == "# route episode_000"
    assert lines[1] == "spawn  (   +44.000,   -100.000)   heading=+248.076"
    assert lines[3] == "cp 2   (   +45.968,   -114.000)   heading=+0.000"
    assert lines[-2:] == ["# action  1: 2", "# action  2: 10"]
    back = read_route(path)
    assert back.name == "episode_000"
    np.testing.assert_array_equal(back.actions, [2, 10])
    np.testing.assert_array_equal(back.poses[:, 0], [44.0, 44.0, 45.968])
    assert pose_line("cp100", 1.0, -2.0, 3.0) == "cp100  (    +1.000,     -2.000)   heading=+3.000"


def test_route_needs_one_pose_more_than_actions() -> None:
    with pytest.raises(ValueError, match="one pose more"):
        Route(np.zeros((3, 3)), [1, 2, 3])


def test_route_fixtures_read() -> None:
    files = route_files(REPO / "tests" / "data" / "routes" / "MAP001")
    assert [f.name for f in files] == [f"episode_{i:03d}.txt" for i in range(5)]
    route = read_route(files[0])
    assert len(route.poses) == len(route.actions) + 1
    np.testing.assert_array_equal(route.poses[0], [44.0, -100.0, 248.076])


# ---------------------------------------------------------------------------------- kinematics


def test_motion_primitives_of_the_navigation_table() -> None:
    primitives = motion_primitives()
    assert len(primitives) == 19
    by_action = {p.action: (p.move_offset, p.turn) for p in primitives}
    assert by_action[0] == (None, 0)  # idle
    assert by_action[1] == (None, 1)  # turn left
    assert by_action[2] == (None, -1)  # turn right
    assert by_action[3] == (-90.0, 0)  # strafe right
    assert by_action[6] == (90.0, 0)  # strafe left
    assert by_action[9] == (180.0, 0)  # backward
    assert by_action[10] == (0.0, 0)  # forward
    assert by_action[17] == (45.0, 1)  # forward + strafe left + turn left
    assert turn_in_place(primitives, 1).action == 1
    assert turn_in_place(primitives, 0).action == 0


def test_greedy_action_turns_toward_a_target_behind() -> None:
    primitives = motion_primitives()
    assert greedy_action(primitives, 0.0, 14.0).action == 10  # straight ahead: forward
    assert greedy_action(primitives, 10.0, 14.0).action == 10  # within the deadband
    assert greedy_action(primitives, 30.0, 14.0).action == 17  # forward + left, turning left
    assert greedy_action(primitives, 170.0, 14.0).action == 1  # behind: turn left in place
    assert greedy_action(primitives, -170.0, 14.0).action == 2


def test_choice_of_one_advances_the_generator() -> None:
    """The exploration controller draws even from a one-move band: the stream depends on it."""
    a, b = np.random.default_rng(0), np.random.default_rng(0)
    a.choice(1, p=[1.0])
    assert a.random() != b.random()


def test_explore_controller_is_deterministic() -> None:
    mask = room_mask()
    wall = wall_distance_field(mask)
    runs = []
    for _ in range(2):
        rng = np.random.default_rng(3)
        counts = np.zeros(19, dtype=np.int64)
        controller = ExploreController(rng, counts, 14.0, mask, wall, 66.64)
        controller.reset()
        choices = []
        for k in range(40):
            p = controller.choose(motion_primitives(), 0.0, -200.0, 10.0 * k, 45.0)
            counts[p.action] += 1
            choices.append(p.action)
        runs.append(choices)
    assert runs[0] == runs[1]
    assert 0 in runs[0]  # idle bursts happen


def test_start_and_goal_sampling() -> None:
    mask = room_mask()
    rows, cols = np.where(mask.mask)
    cell_x = mask.xmin + cols / mask.ppu
    cell_y = mask.ymin + (mask.h - 1 - rows) / mask.ppu
    rng = np.random.default_rng(0)
    x, y = sample_start(rng, mask, rows, cols)
    assert mask.is_safe(x, y)
    assert (x - mask.xmin) % 4 == 0 and (y - mask.ymin) % 4 == 0  # a cell corner
    gx, gy = sample_goal(rng, mask, cell_x, cell_y, x, y, 300.0)
    assert math.hypot(gx - x, gy - y) >= 300.0 and mask.is_safe(gx, gy)
    # No cell that far: every cell is a candidate.
    gx, gy = sample_goal(rng, mask, cell_x, cell_y, x, y, 1e6)
    assert mask.is_walkable(gx, gy)


# ---------------------------------------------------------------------------------- collect


def test_collect_on_a_stand_in_engine() -> None:
    mask = room_mask()
    recipe = Recipe(explore=True, min_dist=300.0, plan_wall_clearance=45.0)
    first = take(collect(FakeEnv(mask), mask, recipe, seed=5), 4)
    again = take(collect(FakeEnv(mask), mask, recipe, seed=5), 4)
    for a, b in zip(first, again):
        np.testing.assert_array_equal(a.route.poses, b.route.poses)
        np.testing.assert_array_equal(a.route.actions, b.route.actions)
    for index, episode in enumerate(first):
        assert episode.index == index
        actions, poses = episode.route.actions, episode.route.poses
        assert len(episode.rows) == len(episode.frames) == len(actions) > 0
        assert np.array_equal(poses[0], np.round(poses[0], 3))
        assert math.hypot(*(poses[-1, :2] - episode.goal)) <= 100.0
        rows = pd.DataFrame(episode.rows)
        table_xy = rows[["position_x", "position_y"]].to_numpy()
        np.testing.assert_array_equal(table_xy[1:], poses[1:-1, :2])
    routes = Recipe(explore=False, min_dist=300.0)
    greedy = take(collect(FakeEnv(mask), mask, routes, 5, record=False), 2)
    assert greedy[0].rows is None and greedy[0].frames is None


def test_collect_refuses_a_too_small_min_dist_and_stops_at_max_attempts() -> None:
    mask = room_mask()
    with pytest.raises(ValueError, match="reach radius"):
        next(collect(FakeEnv(mask), mask, Recipe(explore=True, min_dist=50.0), 0))
    with pytest.raises(RuntimeError, match="after 0 attempts"):
        next(collect(FakeEnv(mask), mask, Recipe(explore=True, min_dist=300.0), 0, max_attempts=0))


def test_engine_settings_of_vizdoom() -> None:
    settings = engine_settings(FakeEnv(room_mask()))
    assert settings.step_units == 16.66 * 4
    assert settings.lookahead == 0.9 * 16.66 * 4  # 59.976
    assert settings.fps == 35.0 / 4
    assert (settings.reach_radius, settings.min_dist) == (100.0, 1000.0)
    assert settings.obstacle_clearance == 16.0


def test_table_schema_and_topdown_alignment(tmp_path) -> None:
    rows = [FakeEnv(room_mask()).state_row() for _ in range(3)]
    path = write_table(tmp_path / "episode.parquet", rows, [10, 1, 0])
    table = pd.read_parquet(path)
    assert tuple(table.columns) == TABLE_COLUMNS
    assert table.frame_id.tolist() == [0, 1, 2] and table.action.tolist() == [10, 1, 0]
    assert str(table.health.dtype) == "int64" and str(table.position_x.dtype) == "float64"
    assert (table.reward == 0.0).all()
    poses = topdown_poses(np.arange(9.0).reshape(3, 3), [9.0, 10.0, 11.0])
    np.testing.assert_array_equal(poses, [[3, 4, 5], [6, 7, 8], [9, 10, 11]])


# ---------------------------------------------------------------------------------- scripts


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.mark.data
def test_render_adoom_reproduces_the_sample(tmp_path) -> None:
    """The top-down videos of the sample are rebuilt byte for byte from its tables and routes."""
    root = tmp_path / "sample"
    for folder in ("perspective_train", "perspective_test", "routes"):
        (root / folder).mkdir(parents=True)
        for path in (SAMPLE / folder).iterdir():
            (root / folder / path.name).write_bytes(path.read_bytes())
    render_adoom = load_script("render_adoom")
    masks = REPO / "benchmark" / "padoom" / "masks"
    assert render_adoom.main(["--root", str(root), "--masks", str(masks)]) == 0
    videos = sorted(SAMPLE.glob("bev_*/*.mp4"))
    assert len(videos) == 12
    for video in videos:
        rebuilt = root / video.parent.name / video.name
        assert rebuilt.read_bytes() == video.read_bytes(), video.name
        table = video.with_suffix(".parquet")
        assert rebuilt.with_suffix(".parquet").read_bytes() == table.read_bytes()


@pytest.mark.engine
def test_first_training_episode_of_map001() -> None:
    """The first PDoom training episode of MAP001 (seed 42), as in the released dataset."""
    pytest.importorskip("vizdoom")
    from jepath.envs import make_env
    from jepath.envs.masks import load_mask

    mask = load_mask(REPO / "benchmark" / "padoom" / "masks" / "MAP001.npz")
    with make_env(MAP001, seed=42, view_bob=0.0) as env:
        first, second = take(collect(env, mask, TRAINING, 42), 2)
    assert first.route.actions.tolist() == [
        15, 5, 12, 10, 13, 3, 13, 15, 12, 0, 0, 8, 8, 18, 8, 1, 8, 1, 8, 1, 7, 17, 11, 4, 2, 4, 2,
        4, 2, 4, 0, 0, 2, 2, 4, 2, 4, 0, 0, 0, 0, 0, 0, 2, 4, 2, 4, 2, 4, 2, 4, 2, 4, 2,
    ]  # fmt: skip
    assert first.route.poses[0].tolist() == [1164.0, 96.0, 300.123]
    np.testing.assert_allclose(first.route.poses[-1], [94.63, -465.896, 252.658], atol=5e-4)
    assert len(second.route.actions) == 45
    np.testing.assert_allclose(second.route.poses[-1], [-111.619, -368.616, 263.243], atol=5e-4)


@pytest.mark.engine
def test_collect_dataset_layout(tmp_path) -> None:
    pytest.importorskip("vizdoom")
    command = [sys.executable, "scripts/collect_dataset.py", "--scenario", str(MAP001), "--root",
               str(tmp_path), "--train", "2", "--test", "1"]  # fmt: skip
    subprocess.run(command, cwd=REPO, check=True, capture_output=True)
    stems = {split: sorted(p.stem for p in (tmp_path / f"perspective_{split}").glob("*.mp4"))
             for split in ("train", "test")}  # fmt: skip
    # Episodes 0, 1, 2 have 54, 45, 65 actions: none is dropped.
    assert stems == {"train": ["MAP001_episode_00000", "MAP001_episode_00001"],
                     "test": ["MAP001_episode_00002"]}  # fmt: skip
    for split, names in stems.items():
        for stem in names:
            table = tmp_path / f"perspective_{split}" / f"{stem}.parquet"
            twin = tmp_path / f"bev_{split}" / f"{stem}.parquet"
            assert table.read_bytes() == twin.read_bytes()
            assert (tmp_path / f"bev_{split}" / f"{stem}.mp4").is_file()
            route = read_route(tmp_path / "routes" / f"{stem}.txt")
            assert len(route.actions) == len(pd.read_parquet(table))
    # The downstream tools read the collected folder as a dataset.
    from jepath.data.dataloader import EpisodeIndex

    assert load_script("compute_stats").main(["--root", str(tmp_path), "--workers", "2"]) == 0
    assert (tmp_path / "stats.json").is_file()
    index = EpisodeIndex.load(tmp_path / "bev_train")
    assert index.stems == stems["train"] and index.lengths.tolist() == [54, 45]

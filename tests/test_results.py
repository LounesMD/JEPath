"""Pairs files, run directories, the geodesic table and the scorer (``scripts/score.py``)."""

from __future__ import annotations

import csv
import importlib.util
import json
import logging
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from jepath.planning.results import (
    EPISODES_FILE,
    Episode,
    load_geodesics,
    open_run,
    pairs_sha256,
    read_geodesic_table,
    read_pairs,
    read_run,
    write_geodesic_table,
)

REPO = Path(__file__).resolve().parents[1]

# pair_idx column deliberately not 0..n-1 (a subset of a pair set keeps its ids)
PAIRS = "\n".join(
    [
        "# (start, goal) eval pairs: 2 pairs",
        "# columns: pair_idx  start_x start_y start_heading  goal_x goal_y goal_heading  "
        "start_idx goal_idx  spawn_x spawn_y spawn_heading  spawn_idx  history_actions  src",
        "003    +10.000   +20.000   +90.000    +60.000   +20.000    +0.000    4  14    "
        "+0.000    +0.000  +365.000    0  1,2,10,10  episode_001.txt",
        "",
        "007    +10.000   -20.000  +180.000    +10.000   +30.000   +45.500    5  15   "
        "+12.500   -20.000    +0.000    0          -  episode_002.txt",
        "",
    ]
)


def write_pairs(path: Path, text: str = PAIRS) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def make_episode(map_name: str, pair_idx: int, xs, goal=(60.0, 20.0), start=(10.0, 20.0)):
    xs = np.asarray(xs, dtype=np.float64)
    positions = np.stack([xs, np.full_like(xs, start[1])], axis=1)
    return Episode(
        map=map_name,
        pair_idx=pair_idx,
        start=(start[0], start[1], 90.0),
        goal=goal,
        geodesic=50.0,
        positions=positions,
        headings=np.zeros(len(xs)),
        actions=np.zeros(len(xs) - 1, dtype=np.int64),
    )


def meta(seed: int, **extra) -> dict:
    base = {
        "method": "toy",
        "benchmark": "toybench",
        "view": "pdoom",
        "pair_set": "seen_normal",
        "pairs_sha256": "0" * 64,
        "seed": seed,
        "seed_kind": "planner",
        "budget": 3,
    }
    base.update(extra)
    return base


# ------------------------------------------------------------------------------------ pairs files


def test_read_pairs_parses_the_fifteen_columns(tmp_path: Path) -> None:
    first, second = read_pairs(write_pairs(tmp_path / "MAP001.txt"))
    assert first.idx == 3 and second.idx == 7
    assert first.start == (10.0, 20.0, 90.0) and first.goal == (60.0, 20.0, 0.0)
    assert first.history == (1, 2, 10, 10) and second.history == ()
    assert first.spawn == (0.0, 0.0, 5.0)  # origin heading reduced mod 360
    assert (first.start_idx, first.goal_idx, first.source) == (4, 14, "episode_001.txt")
    assert second.goal == (10.0, 30.0, 45.5)


def test_read_pairs_short_rows_and_errors(tmp_path: Path) -> None:
    (pair,) = read_pairs(write_pairs(tmp_path / "a.txt", "5 1 2 3 4 5 6\n"))
    assert pair.idx == 5 and pair.spawn is None and pair.history == ()
    with pytest.raises(ValueError, match="at least 7"):
        read_pairs(write_pairs(tmp_path / "b.txt", "5 1 2 3 4 5\n"))
    with pytest.raises(ValueError, match="twice"):
        read_pairs(write_pairs(tmp_path / "c.txt", "5 1 2 3 4 5 6\n5 1 2 3 4 5 6\n"))
    with pytest.raises(ValueError, match="non-numeric"):
        read_pairs(write_pairs(tmp_path / "d.txt", "5 1 2 x 4 5 6\n"))


def test_pairs_sha256_ignores_comments_but_not_data(tmp_path: Path) -> None:
    path = write_pairs(tmp_path / "set" / "MAP001.txt")
    reference = pairs_sha256(path)
    directory = pairs_sha256(path.parent)
    write_pairs(path, PAIRS.replace("# (start, goal) eval pairs: 2 pairs", "# edited header"))
    assert pairs_sha256(path) == reference and pairs_sha256(path.parent) == directory
    write_pairs(path, PAIRS.replace("+60.000   +20.000", "+60.001   +20.000"))
    assert pairs_sha256(path) != reference and pairs_sha256(path.parent) != directory
    with pytest.raises(FileNotFoundError):
        pairs_sha256(tmp_path / "empty_dir_does_not_exist")


# ---------------------------------------------------------------------------------- run directory


def test_episode_json_round_trip_is_bit_exact() -> None:
    rng = np.random.default_rng(0)
    positions = (rng.normal(size=(61, 2)) * 1000).astype(np.float32)
    episode = Episode(
        map="MAP001",
        pair_idx=4,
        start=(positions[0, 0] + 1e-4, positions[0, 1], 30.0),
        goal=(1.5, -2.25),
        geodesic=math.nan,
        positions=positions,
        headings=(rng.uniform(0, 360, 61)).astype(np.float32),
        actions=rng.integers(0, 19, 60),
    )
    back = Episode.from_json(episode.to_json())
    assert np.array_equal(back.positions, positions) and back.positions.dtype == np.float32
    assert np.array_equal(back.headings, episode.headings)
    assert np.array_equal(back.actions, episode.actions) and back.actions.dtype == np.int64
    assert math.isnan(back.geodesic) and '"geodesic":null' in episode.to_json()
    assert back.start_error == episode.start_error == pytest.approx(1e-4, abs=1e-5)


def test_episode_validation() -> None:
    with pytest.raises(ValueError, match="actions"):
        Episode("M", 0, (0, 0, 0), (1, 1), 1.0, np.zeros((3, 2)), np.zeros(3), np.zeros(3, int))
    with pytest.raises(ValueError, match="non-finite"):
        bad = np.zeros((2, 2))
        bad[1, 0] = math.inf
        Episode("M", 0, (0, 0, 0), (1, 1), 1.0, bad, np.zeros(2), np.zeros(1, int))
    with pytest.raises(ValueError, match="integers"):
        Episode("M", 0, (0, 0, 0), (1, 1), 1.0, np.zeros((2, 2)), np.zeros(2), np.zeros(1))


def test_run_directory_resume_and_refusals(tmp_path: Path, caplog) -> None:
    run_dir = tmp_path / "run"
    with open_run(run_dir, meta(42)) as run:
        run.append(make_episode("MAP001", 3, [10.0, 30.0, 50.0, 60.0]))
        assert ("MAP001", 3) in run
        with pytest.raises(ValueError, match="already"):
            run.append(make_episode("MAP001", 3, [10.0, 30.0, 50.0, 60.0]))
    with pytest.raises(ValueError, match="seed"):
        open_run(run_dir, meta(43))
    with pytest.raises(ValueError, match="lacks"):
        open_run(tmp_path / "other", {"method": "toy"})

    # An interrupted write leaves a partial last line: ignored with a warning, re-run on resume.
    episodes_file = run_dir / EPISODES_FILE
    partial = make_episode("MAP001", 7, [10.0, 10.0, 10.0, 10.0]).to_json()[:50]
    with open(episodes_file, "a") as file:
        file.write(partial)
    with caplog.at_level(logging.WARNING):
        _, episodes = read_run(run_dir)
    assert [e.key for e in episodes] == [("MAP001", 3)] and "incomplete" in caplog.text
    with open_run(run_dir, meta(42)) as run:
        assert run.done == {("MAP001", 3)} and ("MAP001", 7) not in run
        run.append(make_episode("MAP001", 7, [10.0, 10.0, 10.0, 10.0]))
    _, episodes = read_run(run_dir)
    assert [e.key for e in episodes] == [("MAP001", 3), ("MAP001", 7)]

    with open(episodes_file, "a") as file:  # merging two shards that share a key is an error
        file.write(make_episode("MAP001", 7, [10.0, 10.0, 10.0, 10.0]).to_json() + "\n")
    with pytest.raises(ValueError, match="twice"):
        read_run(run_dir)
    with pytest.raises(FileNotFoundError):
        read_run(tmp_path / "nothing")


# --------------------------------------------------------------------------------- geodesic table


def test_geodesic_table_round_trip(tmp_path: Path) -> None:
    entries = {
        "seen_hard/MAP001/0": {
            "start": [-50.043, -254.065],
            "goal": [199.111, -406.93],
            "geodesic": 331.0613059535158,
            "mask_sha1": "46e30a2214838893",
        },
        "seen_hard/MAP001/7": {
            "start": [0.1, 0.2],
            "goal": [0.3, 0.4],
            "geodesic": math.nan,
            "mask_sha1": "46e30a2214838893",
        },
        "unseen_hard/MAP051/0": {
            "start": [1.0, 2.0],
            "goal": [3.0, 4.0],
            "geodesic": 1 / 3,
            "mask_sha1": "x",
        },
    }
    path = tmp_path / "geodesics.json"
    write_geodesic_table(path, entries)
    assert "null" in path.read_text() and "NaN" not in path.read_text()
    back = read_geodesic_table(path)
    assert back["seen_hard/MAP001/0"] == entries["seen_hard/MAP001/0"]
    assert back["unseen_hard/MAP051/0"]["geodesic"] == 1 / 3
    assert math.isnan(back["seen_hard/MAP001/7"]["geodesic"])
    lengths = load_geodesics(tmp_path, "seen_hard")
    assert set(lengths) == {("MAP001", 0), ("MAP001", 7)}
    assert lengths[("MAP001", 0)] == 331.0613059535158
    with pytest.raises(KeyError):
        load_geodesics(tmp_path, "seen_normal")


# ------------------------------------------------------------------------------------- the scorer


@pytest.fixture(scope="module")
def score_cli():
    spec = importlib.util.spec_from_file_location("score_cli", REPO / "scripts" / "score.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve their annotations through sys.modules
    spec.loader.exec_module(module)
    yield module
    del sys.modules[spec.name]


def toy_benchmark(root: Path) -> str:
    """A benchmark with one map and two pairs (ids 3 and 7); returns its pairs fingerprint."""
    pairs_dir = root / "toybench" / "pairs" / "seen_normal"
    write_pairs(pairs_dir / "MAP001.txt")
    entries = {
        f"seen_normal/MAP001/{pair.idx}": {
            "start": list(pair.start[:2]),
            "goal": list(pair.goal[:2]),
            "geodesic": 50.0,
            "mask_sha1": "toy",
        }
        for pair in read_pairs(pairs_dir / "MAP001.txt")
    }
    write_geodesic_table(root / "toybench" / "geodesics.json", entries)
    return pairs_sha256(pairs_dir)


def toy_runs(root: Path, digest: str, n_runs: int = 3) -> list[Path]:
    """Runs of the toy method: pair 3 is reached at pose 3 (20 units from the goal, charged path
    30 < geodesic 50: SPL 1), pair 7 never (10 units off the goal line, 40 away): SR = SPL = 50."""
    run_dirs = []
    for i in range(n_runs):
        run_dir = root / "runs" / f"seed{i}"
        with open_run(run_dir, meta(40 + i, pairs_sha256=digest)) as run:
            run.append(make_episode("MAP001", 3, [10.0, 20.0, 30.0, 40.0]))
            run.append(
                make_episode(
                    "MAP001", 7, [10.0, 10.0, 10.0, 10.0], goal=(10.0, 30.0), start=(10.0, -20.0)
                )
            )
        run_dirs.append(run_dir)
    return run_dirs


def test_score_prints_the_cell(tmp_path: Path, score_cli, capsys) -> None:
    digest = toy_benchmark(tmp_path / "bench")
    runs = toy_runs(tmp_path, digest)
    code = score_cli.main(
        [*map(str, runs), "--benchmark-root", str(tmp_path / "bench"), "--out", str(tmp_path / "s")]
    )
    out = capsys.readouterr().out
    assert code == 0
    rows = (tmp_path / "s" / "per_pair.csv").read_text().splitlines()
    assert rows[0].startswith("method,view,benchmark,pair_set,seed,map,pair_idx,n_actions")
    assert len(rows) == 1 + 6
    assert "toy" in out and "seen_normal" in out and "planner seeds 40 41 42" in out


def test_score_values_and_ddof(tmp_path: Path, score_cli, capsys) -> None:
    """Three unequal runs: per-pair values, the cell, and the sample vs population std."""
    digest = toy_benchmark(tmp_path / "bench")
    away = dict(goal=(10.0, 30.0), start=(10.0, -20.0))  # pair 7: never within 25 of its goal
    paths = {  # pair 3 per run: reached at pose 3 after 30 units / after 70 units / never
        40: [10.0, 20.0, 30.0, 40.0],
        41: [10.0, -10.0, 10.0, 40.0],
        42: [10.0, 10.0, 10.0, 10.0],
    }
    runs = []
    for seed, xs in paths.items():
        with open_run(tmp_path / "runs" / f"seed{seed}", meta(seed, pairs_sha256=digest)) as run:
            run.append(make_episode("MAP001", 3, xs))
            run.append(make_episode("MAP001", 7, [10.0] * 4, **away))
        runs.append(str(run.run_dir))
    root = ["--benchmark-root", str(tmp_path / "bench")]
    assert score_cli.main([*runs, *root, "--out", str(tmp_path / "s")]) == 0
    out = capsys.readouterr().out
    sr_runs, spl_runs = [50.0, 50.0, 0.0], [50.0, 50.0 * 50.0 / 70.0, 0.0]
    sr = f"{np.mean(sr_runs):.1f} +- {np.std(sr_runs, ddof=1):.1f}"
    spl = f"{np.mean(spl_runs):.1f} +- {np.std(spl_runs, ddof=1):.1f}"
    assert sr == "33.3 +- 28.9" and spl in out and sr in out and "50.0/35.7" in out
    rows = list(csv.DictReader(open(tmp_path / "s" / "per_pair.csv")))
    by_key = {(r["seed"], r["pair_idx"]): r for r in rows}
    assert by_key[("41", "3")]["spl"] == repr(50.0 / 70.0)
    assert by_key[("41", "3")]["path_len"] == "70.0" and by_key[("41", "3")]["first_reach"] == "3"
    assert by_key[("42", "3")]["path_len"] == "0.0" and by_key[("42", "3")]["success"] == "0"
    assert by_key[("40", "7")]["min_dist"] == "50.0" and by_key[("40", "7")]["first_reach"] == "-1"
    (summary,) = csv.DictReader(open(tmp_path / "s" / "summary.csv"))
    assert float(summary["sr_std"]) == pytest.approx(np.std(sr_runs, ddof=1), abs=1e-12)

    assert score_cli.main([*runs, *root, "--ddof", "0"]) == 0
    out = capsys.readouterr().out
    assert f"33.3 +- {np.std(sr_runs):.1f}" in out and "23.6" in out and "ddof=0" in out
    assert score_cli.main([runs[0], *root]) == 0  # one run: the mean alone
    assert "50.0/50.0" in capsys.readouterr().out


def test_score_refuses_mixed_checkpoints_and_bad_geodesics(
    tmp_path: Path, score_cli, capsys
) -> None:
    digest = toy_benchmark(tmp_path / "bench")
    root = ["--benchmark-root", str(tmp_path / "bench")]
    away = dict(goal=(10.0, 30.0), start=(10.0, -20.0))

    def run(name: str, seed: int, *, geodesic: float = 50.0, first_x: float = 10.0, **extra):
        with open_run(tmp_path / name, meta(seed, pairs_sha256=digest, **extra)) as writer:
            episode = make_episode("MAP001", 3, [first_x, 20.0, 30.0, 40.0])
            episode.geodesic = geodesic
            writer.append(episode)
            writer.append(make_episode("MAP001", 7, [10.0] * 4, **away))
        return str(tmp_path / name)

    a = run("a", 42, checkpoint={"file": "a.pt", "sha256": "1"})
    b = run("b", 43, checkpoint={"file": "a.pt", "sha256": "2"})
    assert score_cli.main([a, b, *root]) == 1
    assert "different checkpoints" in capsys.readouterr().err
    # Training seeds: one checkpoint per run is expected.
    c = run("c", 42, seed_kind="training", checkpoint={"file": "s42.pt", "sha256": "1"})
    d = run("d", 43, seed_kind="training", checkpoint={"file": "s43.pt", "sha256": "2"})
    assert score_cli.main([c, d, *root]) == 0
    capsys.readouterr()

    assert score_cli.main([run("e", 42, geodesic=49.0), *root]) == 1
    assert "geodesic 49.0 != 50.0" in capsys.readouterr().err
    assert score_cli.main([run("f", 42, first_x=12.0), *root]) == 1
    assert "starts 2.000 units" in capsys.readouterr().err

    table = tmp_path / "bench" / "toybench" / "geodesics.json"
    entries = read_geodesic_table(table)
    del entries["seen_normal/MAP001/7"]
    write_geodesic_table(table, entries)
    assert score_cli.main([a, *root]) == 1
    assert "no geodesic for this pair" in capsys.readouterr().err

    with pytest.raises(SystemExit, match="cannot read"):
        score_cli.main([str(tmp_path / "not_a_run"), *root])


def test_score_refuses_incomplete_or_foreign_runs(tmp_path: Path, score_cli, capsys) -> None:
    digest = toy_benchmark(tmp_path / "bench")
    runs = toy_runs(tmp_path, digest)
    root = ["--benchmark-root", str(tmp_path / "bench")]

    # Drop one episode line of one run: refused (naming the key) unless --allow-missing.
    episodes_file = runs[1] / EPISODES_FILE
    lines = episodes_file.read_text().splitlines(keepends=True)
    episodes_file.write_text(lines[0])
    assert score_cli.main([*map(str, runs), *root]) == 1
    assert "MAP001/7" in capsys.readouterr().err
    assert score_cli.main([*map(str, runs), *root, "--allow-missing"]) == 0
    assert "1/2" in capsys.readouterr().out
    episodes_file.write_text("".join(lines))

    # Same seed twice, or a directory twice.
    with pytest.raises(SystemExit):
        score_cli.main([str(runs[0]), str(runs[0]), *root])
    run_json = runs[2] / "run.json"
    original = run_json.read_text()
    run_json.write_text(original.replace('"seed": 42', '"seed": 41'))
    assert score_cli.main([*map(str, runs), *root]) == 1
    assert "share seed 41" in capsys.readouterr().err
    run_json.write_text(original)

    # Runs made on another version of the pairs file.
    other = json.loads(original)
    other["pairs_sha256"] = "f" * 64
    run_json.write_text(json.dumps(other))
    assert score_cli.main([*map(str, runs), *root]) == 1
    assert "pairs_sha256" in capsys.readouterr().err
    run_json.write_text(original)

    # An episode whose goal is not the pairs file's (e.g. a run of another pair set).
    with open_run(tmp_path / "foreign", meta(50, pairs_sha256=digest)) as run:
        run.append(make_episode("MAP001", 3, [10.0, 20.0, 30.0, 40.0], goal=(60.0, 21.0)))
        run.append(make_episode("MAP001", 7, [10.0] * 4, goal=(10.0, 30.0), start=(10.0, -20.0)))
    assert score_cli.main([str(tmp_path / "foreign"), *root]) == 1
    assert "goal" in capsys.readouterr().err


def test_score_flags_short_episodes(tmp_path: Path, score_cli, capsys) -> None:
    digest = toy_benchmark(tmp_path / "bench")
    with open_run(tmp_path / "short", meta(42, pairs_sha256=digest)) as run:
        run.append(make_episode("MAP001", 3, [10.0, 20.0, 40.0]))  # 2 of 3 actions
        run.append(make_episode("MAP001", 7, [10.0] * 4, goal=(10.0, 30.0), start=(10.0, -20.0)))
    root = ["--benchmark-root", str(tmp_path / "bench")]
    assert score_cli.main([str(tmp_path / "short"), *root]) == 1
    assert "cut short" in capsys.readouterr().err
    assert score_cli.main([str(tmp_path / "short"), *root, "--allow-missing"]) == 0


def test_score_refuses_runs_of_different_settings_and_stale_tables(
    tmp_path: Path, score_cli, capsys
) -> None:
    """Replicates share one protocol (the engine seed may be each run's own seed), and every
    geodesic table entry must describe its pair."""
    digest = toy_benchmark(tmp_path / "bench")
    root = ["--benchmark-root", str(tmp_path / "bench")]

    def run(name: str, seed: int, protocol: dict) -> str:
        with open_run(tmp_path / name, meta(seed, pairs_sha256=digest, protocol=protocol)) as w:
            w.append(make_episode("MAP001", 3, [10.0, 20.0, 30.0, 40.0]))
            w.append(make_episode("MAP001", 7, [10.0] * 4, goal=(10.0, 30.0), start=(10.0, -20.0)))
        return str(tmp_path / name)

    plain = {"engine": {"name": "vizdoom", "seed": 42}, "options": {"black_frames": False}}
    a = run("a", 42, plain)
    b = run("b", 43, {**plain, "engine": {"name": "vizdoom", "seed": 43}})
    assert score_cli.main([a, b, *root]) == 0  # the engine seed follows the planner seed
    capsys.readouterr()
    c = run("c", 44, {"engine": {"name": "vizdoom", "seed": 44}, "options": {"black_frames": True}})
    assert score_cli.main([a, c, *root]) == 1
    assert "different settings (['options'])" in capsys.readouterr().err

    table = tmp_path / "bench" / "toybench" / "geodesics.json"
    entries = read_geodesic_table(table)
    entries["seen_normal/MAP001/7"]["goal"] = [0.0, 0.0]  # another pair's entry
    write_geodesic_table(table, entries)
    assert score_cli.main([a, *root]) == 1
    assert "describe other pairs (MAP001/7)" in capsys.readouterr().err

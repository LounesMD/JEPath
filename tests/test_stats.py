"""Dataset statistics and the pose <-> state codec."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from conftest import write_episode
from jepath.data.dataloader import EpisodeIndex, holdout_split
from jepath.data.spec import DataSpec
from jepath.data.stats import (
    compute_ego_motion,
    compute_pose_minmax,
    compute_pose_zscore,
    compute_stats,
    load_stats,
    minmax_affine,
    pose_to_state,
    round_significant,
    save_stats,
    training_stats,
)


def index_of(rows: list[np.ndarray]) -> EpisodeIndex:
    """An in-memory index of episodes given as ``(n, 3)`` raw pose rows."""
    lengths = np.array([len(r) for r in rows], dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    return EpisodeIndex(
        directory=Path("synthetic"),
        stems=[f"MAP001_episode_{i:05d}" for i in range(len(rows))],
        lengths=lengths,
        offsets=offsets,
        action=np.zeros(int(offsets[-1]), dtype=np.int16),
        pose=np.concatenate(rows).astype(np.float64),
    )


def test_minmax_and_degenerate_axis():
    index = index_of([np.array([[0.0, 5.0, 0.0], [-3.0, 7.0, 0.0]]), np.array([[4.0, 6.0, 0.0]])])
    assert compute_pose_minmax(index) == {"min": [-3.0, 5.0], "max": [4.0, 7.0]}
    flat = index_of([np.array([[0.0, 5.0, 0.0], [3.0, 5.0, 0.0]])])
    with pytest.raises(ValueError, match="degenerate"):
        compute_pose_minmax(flat)


def test_ego_motion_wraps_the_heading_and_works_in_the_body_frame():
    # Facing +y (90 deg), a step of +10 in y is +10 forward; 350 -> 10 deg is +20 deg, not -340.
    rows = np.array([[0.0, 0.0, 90.0], [0.0, 10.0, 350.0], [0.0, 10.0, 10.0]])
    stats = compute_ego_motion(index_of([rows]))
    assert stats["count"] == 2
    deltas = np.array([[10.0, 0.0, math.radians(-100.0)], [0.0, 0.0, math.radians(20.0)]])
    assert np.allclose(stats["mean"], deltas.mean(0))
    assert np.allclose(stats["std"], np.maximum(deltas.std(0), 1e-6), rtol=1e-12, atol=0)


def test_ego_motion_floor_and_substitution():
    # Pure forward motion along the heading: dy_body never moves and takes the dx scale.
    rows = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [30.0, 0.0, 0.0], [31.0, 0.0, 0.0]])
    stats = compute_ego_motion(index_of([rows]))
    assert stats["std"][1] == 1e-6
    sx = round_significant(float(np.std([10.0, 20.0, 1.0])))
    assert stats["sigma"] == [sx, sx]
    assert round_significant(21.119589036709982) == 21.12
    with pytest.raises(ValueError):
        compute_ego_motion(index_of([rows[:1]]))


def test_pose_zscore_uses_the_aligned_rows():
    rows = np.array([[1.0, 2.0, 0.0], [3.0, 4.0, 90.0], [5.0, 8.0, 180.0]])
    stats = compute_pose_zscore(index_of([rows]))
    # Frames 0, 1, 2 take rows 1, 2, 2: raw row 0 never enters, the last row twice.
    aligned = torch.tensor(rows[[1, 2, 2]], dtype=torch.float32)
    yaw = torch.deg2rad(aligned[:, 2])
    features = torch.stack([aligned[:, 0], aligned[:, 1], torch.sin(yaw), torch.cos(yaw)], -1)
    assert stats["mean"] == features.mean(0).tolist()
    assert stats["std"] == features.std(0).clamp_min(1e-6).tolist()
    assert stats["ddof"] == 1 and stats["episodes"] == "all"
    assert compute_pose_zscore(index_of([rows]), [0])["episodes"] == 1


def test_stats_json_round_trip_keeps_float32_values(tmp_path):
    stats = {"schema_version": 1, "pose_zscore": {"mean": [float(np.float32(46.894573))]}}
    path = save_stats(stats, tmp_path / "stats.json")
    back = load_stats(path)
    assert np.float32(back["pose_zscore"]["mean"][0]) == np.float32(46.894573)
    (tmp_path / "old.json").write_text(json.dumps({"min": [0, 0], "max": [1, 1]}))
    with pytest.raises(ValueError, match="schema"):
        load_stats(tmp_path / "old.json")


def test_pose_state_codec():
    stats = {"pose_minmax": {"min": [-1440.0, -1599.996109008789],
                             "max": [1512.0, 1535.9974517822266]}}
    (ox, oy), (sx, sy) = minmax_affine(stats)
    assert (ox, oy) == (36.0, -31.99932861328125) and (sx, sy) == (1476.0, 1567.9967803955078)
    poses = torch.tensor([[[620.0, 1.5, 300.0], [-1440.0, 1535.99, 0.0]]], dtype=torch.float32)
    states = pose_to_state(poses, stats)
    assert states.shape == (1, 2, 4) and states.dtype == torch.float32
    assert torch.equal(states[..., 0], (poses[..., 0] - ox) / sx)
    assert float(states[0, 1, 0]) == -1.0
    yaw = torch.deg2rad(poses[..., 2])
    assert torch.equal(states[..., 2], torch.sin(yaw))
    assert torch.equal(states[..., 3], torch.cos(yaw))


def test_compute_stats_on_toy_folder_and_holdout_zscore(tmp_path):
    train = tmp_path / "perspective_train"
    for i in range(6):
        write_episode(train, f"MAP001_episode_{i:05d}", 11 + i)
    stats = compute_stats(train, action_dim=19, workers=2)
    assert stats["num_episodes"] == 6 and stats["num_frames"] == sum(11 + i for i in range(6))
    save_stats(stats, tmp_path / "stats.json")
    cfg = {"root": str(tmp_path), "train_dir": "perspective_train", "stats_file": "stats.json",
           "action_dim": 19}
    assert training_stats(cfg, DataSpec("random_window", 10)) == stats
    holdout_rule = {"source": "train_holdout", "fraction": 0.5, "seed": 1}
    holdout = DataSpec("sliding_windows", 4, val=holdout_rule)
    held = training_stats(cfg, holdout)
    index = EpisodeIndex.load(train)
    expected = compute_pose_zscore(index, holdout_split(6, 0.5, 1)[0])
    assert held["pose_zscore"] == expected and held["pose_minmax"] == stats["pose_minmax"]
    with pytest.raises(ValueError, match="actions"):
        training_stats(dict(cfg, action_dim=18), DataSpec("random_window", 10))


def test_sample_stats_file_is_up_to_date(sample_root):
    assert compute_stats(sample_root / "perspective_train", action_dim=19, workers=4) == load_stats(
        sample_root / "stats.json"
    )


@pytest.mark.data
def test_full_padoom_statistics(padoom_root):
    stats = compute_stats(padoom_root / "perspective_train", action_dim=19)
    assert stats["pose_minmax"] == {"min": [-1440.0, -1599.996109008789],
                                    "max": [1512.0, 1535.9974517822266]}
    assert stats["ego_motion"]["sigma"] == [21.12, 23.33]
    assert stats["pose_zscore"]["mean"][0] == 46.89457321166992


def test_compute_stats_script(tmp_path):
    import importlib.util

    for split, count in (("train", 3), ("test", 1)):
        for i in range(count):
            write_episode(tmp_path / f"perspective_{split}", f"MAP001_episode_{i:05d}", 12 + i)
    path = Path(__file__).resolve().parents[1] / "scripts" / "compute_stats.py"
    spec = importlib.util.spec_from_file_location("compute_stats", path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    assert script.main(["--root", str(tmp_path), "--workers", "2", "--write-index"]) == 0
    stats = load_stats(tmp_path / "stats.json")
    assert stats["num_episodes"] == 3 and stats["action_dim"] == 19
    for split in ("train", "test"):
        assert (tmp_path / f"perspective_{split}" / "index.npz").exists()

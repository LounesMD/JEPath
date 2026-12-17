"""The dataloader on toy episodes and on the shipped PADoom sample."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import torch

from conftest import toy_level, write_episode
from jepath.data.dataloader import (
    INDEX_FILE,
    EpisodeDataset,
    EpisodeIndex,
    TransitionSampler,
    build_dataloader,
    build_dataset,
    holdout_split,
    sliding_windows,
)
from jepath.data.spec import DataSpec
from jepath.data.transforms import area_downsample


def frame_indices(frames: torch.Tensor) -> list[int]:
    """Index (modulo 12) of each decoded toy frame, read from its grey level."""
    levels = [float(f.float().mean()) for f in frames]
    return [min(range(12), key=lambda t: abs(toy_level(t) - level)) for level in levels]


# ---------------------------------------------------------------------- index and alignment
def test_alignment_rule_and_end_clamp(toy_split):
    directory = toy_split({"MAP001_episode_00000": 12})
    dataset = EpisodeDataset(directory, clip_len=12)
    clip = dataset.get_clip(0, 0)
    # Default toy actions: action[i] = i, pose x = 100 + i. Frame t takes row min(t + 1, 11).
    rows = np.minimum(np.arange(12) + 1, 11)
    assert clip["actions"].tolist() == rows.tolist()
    assert clip["poses"].dtype == torch.float32
    assert clip["poses"][:, 0].tolist() == (100.0 + rows).tolist()
    assert torch.equal(clip["poses"][-1], clip["poses"][-2])  # the end clamp
    assert frame_indices(clip["frames"]) == list(range(12))
    assert int(clip["episode"]) == 0 and int(clip["start"]) == 0


def test_index_is_cached_outside_the_dataset(toy_split):
    directory = toy_split({"MAP001_episode_00001": 11, "MAP001_episode_00000": 13})
    (directory / "notes.txt").write_text("ignored")
    index = EpisodeIndex.load(directory)
    assert index.stems == ["MAP001_episode_00000", "MAP001_episode_00001"]
    assert index.lengths.tolist() == [13, 11] and index.offsets.tolist() == [0, 13, 24]
    assert sorted(os.listdir(directory)) == sorted(
        [f"MAP001_episode_0000{i}.{ext}" for i in (0, 1) for ext in ("mp4", "parquet")]
        + ["notes.txt"]
    )
    assert EpisodeIndex.cache_path(directory).exists()
    # A new episode makes the cached index stale: it is rebuilt.
    write_episode(directory, "MAP002_episode_00000", 10)
    assert EpisodeIndex.load(directory).num_episodes == 3
    # An index.npz inside the folder is preferred.
    saved = EpisodeIndex.load(directory).save(directory / INDEX_FILE)
    assert EpisodeIndex.read(saved, directory).stems == EpisodeIndex.load(directory).stems


def test_unpaired_files_and_out_of_table_actions_raise(toy_split, tmp_path):
    directory = toy_split({"MAP001_episode_00000": 12})
    (directory / "MAP001_episode_00009.mp4").write_bytes(b"")
    with pytest.raises(FileNotFoundError):
        EpisodeIndex.load(directory)
    other = tmp_path / "actions"
    write_episode(other, "MAP001_episode_00000", 12, actions=[0] * 11 + [19])
    with pytest.raises(ValueError, match="outside the 19-action table"):
        EpisodeDataset(other, action_dim=19)


def test_rows_must_match_frames(tmp_path):
    write_episode(tmp_path, "MAP001_episode_00000", 12, num_rows=13)
    dataset = EpisodeDataset(tmp_path, clip_len=10)
    with pytest.raises(ValueError, match="12 frames but its parquet 13 rows"):
        dataset.get_clip(0, 0)
    with pytest.raises(ValueError, match="frames but its parquet"):
        dataset.build_frame_cache(workers=1)


def test_episode_by_stem_with_or_without_suffix(toy_split):
    directory = toy_split({"MAP001_episode_00000": 12, "MAP001_episode_00001": 14})
    dataset = EpisodeDataset(
        directory, regime="windows", clip_len=4,
        windows=[("MAP001_episode_00001.mp4", 3), ("MAP001_episode_00000", 8), (1, 10)],
    )
    assert len(dataset) == 3
    assert [int(dataset[i]["start"]) for i in range(3)] == [3, 8, 10]
    assert [int(dataset[i]["episode"]) for i in range(3)] == [1, 0, 1]
    with pytest.raises(IndexError):
        EpisodeDataset(directory, regime="windows", clip_len=4, windows=[(0, 9)])
    with pytest.raises(KeyError):
        dataset.get_clip("MAP009_episode_00000", 0)


# ---------------------------------------------------------------------- random windows
def test_random_window_range_and_pinned_seed(toy_split):
    directory = toy_split({"MAP001_episode_00000": 10, "MAP001_episode_00001": 13})
    pinned = EpisodeDataset(directory, clip_len=10, window_seed=7)
    assert int(pinned[0]["start"]) == 0  # n == clip_len
    expected = int(torch.randint(0, 3, (1,), generator=torch.Generator().manual_seed(8)))
    assert int(pinned[1]["start"]) == expected  # seed + item index
    assert all(0 <= int(EpisodeDataset(directory, clip_len=10)[1]["start"]) <= 2 for _ in range(20))


def test_short_episodes_error_or_drop_and_seed_offsets(toy_split):
    directory = toy_split(
        {"MAP001_episode_00000": 9, "MAP001_episode_00001": 14, "MAP001_episode_00002": 16}
    )
    with pytest.raises(ValueError, match="shorter than 10"):
        EpisodeDataset(directory, clip_len=10)
    dataset = EpisodeDataset(directory, clip_len=10, short="drop", window_seed=0)
    assert dataset.episodes == [1, 2]
    # Item i of the dataset AFTER dropping uses seed window_seed + i.
    start = int(torch.randint(0, 6, (1,), generator=torch.Generator().manual_seed(1)))
    assert int(dataset[1]["start"]) == start and int(dataset[1]["episode"]) == 2
    subset = EpisodeDataset(directory, clip_len=10, episodes=[2, 1], window_seed=0)
    assert int(subset[0]["episode"]) == 2


def test_workers_draw_new_windows_each_epoch_and_reseeding_replays(toy_split):
    directory = toy_split({f"MAP001_episode_0000{i}": 30 for i in range(4)})
    dataset = EpisodeDataset(directory, clip_len=10)

    def epochs(loader, count):
        out = []
        for _ in range(count):
            starts = {}
            for batch in loader:
                starts.update(zip(batch["episode"].tolist(), batch["start"].tolist()))
            out.append([starts[e] for e in range(4)])
        return out

    torch.manual_seed(0)
    loader = build_dataloader(dataset, batch_size=2, num_workers=2, pin_memory=False)
    first = epochs(loader, 3)
    assert len({tuple(e) for e in first}) > 1
    torch.manual_seed(0)
    loader = build_dataloader(dataset, batch_size=2, num_workers=2, pin_memory=False)
    assert epochs(loader, 3) == first


# ---------------------------------------------------------------------- sliding windows
def test_sliding_windows_enumeration_and_fixed_order(toy_split):
    directory = toy_split({"MAP001_episode_00000": 5, "MAP001_episode_00001": 3,
                           "MAP001_episode_00002": 6})
    lengths = np.array([5, 3, 6])
    windows = sliding_windows(lengths, [2, 0, 1], 4)
    assert windows.tolist() == [[2, 0], [2, 1], [2, 2], [0, 0], [0, 1]]
    dataset = EpisodeDataset(directory, regime="sliding_windows", clip_len=4, short="drop",
                             order_seed=3)
    assert len(dataset) == 5
    order = np.random.RandomState(3).permutation(5)
    expected = sliding_windows(lengths, [0, 2], 4)[order]
    got = [(int(dataset[i]["episode"]), int(dataset[i]["start"])) for i in range(5)]
    assert got == [tuple(w) for w in expected.tolist()]
    # One RandomState shared by two datasets gives consecutive draws of one stream.
    stream = np.random.RandomState(3)
    EpisodeDataset(directory, regime="sliding_windows", clip_len=4, short="drop", order_seed=stream)
    second = EpisodeDataset(directory, regime="sliding_windows", clip_len=4, short="drop",
                            order_seed=stream)
    reference = np.random.RandomState(3)
    reference.permutation(5)
    assert second.order.tolist() == reference.permutation(5).tolist()


def test_holdout_split():
    train, val = holdout_split(29250, 0.05, 42)
    assert (len(train), len(val)) == (27787, 1463)
    assert train[:5] == [4542, 16783, 2846, 19978, 3522]
    assert sorted(train + val) == list(range(29250))
    assert holdout_split(29250, 0.05, 42) == (train, val)
    # The training share is the decimal 1 - fraction: int(0.1 * n), not int((1 - 0.9) * n).
    assert len(holdout_split(29250, 0.9, 0)[0]) == int(0.1 * 29250)
    with pytest.raises(ValueError):
        holdout_split(10, 1.0, 0)


def toy_root(toy_split) -> dict:
    """A dataset root with 4 training and 3 test toy episodes, as a ``dataset`` config block."""
    train = toy_split({f"MAP001_episode_0000{i}": n for i, n in enumerate([6, 5, 7, 3])})
    toy_split({f"MAP001_episode_0001{i}": n for i, n in enumerate([5, 6, 4])}, "perspective_test")
    return {"root": str(train.parent), "train_dir": "perspective_train",
            "test_dir": "perspective_test", "action_dim": 19}


def test_validation_window_order_is_the_second_draw(toy_split):
    cfg = toy_root(toy_split)
    spec = DataSpec("sliding_windows", 4, order_seed=5, val={"source": "test", "first_episodes": 2})
    train, val = build_dataset(cfg, spec, "train"), build_dataset(cfg, spec, "val")
    stream = np.random.RandomState(5)
    assert train.order.tolist() == stream.permutation(3 + 2 + 4).tolist()
    assert val.episodes == [0, 1] and len(val) == 2 + 3
    assert val.order.tolist() == stream.permutation(5).tolist()
    # Train-holdout validation: the same rule over the held-out episodes of the training folder.
    rule = {"source": "train_holdout", "fraction": 0.5, "seed": 1}
    spec = DataSpec("sliding_windows", 4, order_seed=5, val=rule)
    train, val = build_dataset(cfg, spec, "train"), build_dataset(cfg, spec, "val")
    train_eps, val_eps = holdout_split(4, 0.5, 1)
    assert train.episodes == [e for e in train_eps if e != 3]  # episode 3 has 3 frames
    assert val.episodes == [e for e in val_eps if e != 3]
    stream = np.random.RandomState(5)
    assert train.order.tolist() == stream.permutation(len(train)).tolist()
    assert val.order.tolist() == stream.permutation(len(val)).tolist()
    assert train.directory == val.directory
    # A misspelled key of the rule is refused, not ignored.
    with pytest.raises(KeyError, match="first_episode"):
        build_dataset(cfg, DataSpec("sliding_windows", 4, val={"first_episode": 2}), "val")
    with pytest.raises(ValueError, match="validation source"):
        build_dataset(cfg, DataSpec("sliding_windows", 4, val={"source": "train"}), "val")


def test_inconsistent_index_file_is_refused(toy_split):
    directory = toy_split({"MAP001_episode_00000": 12, "MAP001_episode_00001": 13})
    index = EpisodeIndex.load(directory)
    np.savez(directory / INDEX_FILE, version=np.int64(1), stems=np.array(index.stems),
             lengths=index.lengths, action=index.action[:-1], pose=index.pose)
    with pytest.raises(ValueError, match="not a consistent episode index"):
        EpisodeIndex.load(directory)


def test_dataloader_order(toy_split):
    directory = toy_split({f"MAP001_episode_0000{i}": 12 for i in range(5)})
    ordered = EpisodeDataset(directory, regime="sliding_windows", clip_len=10, order_seed=0)
    loader = build_dataloader(ordered, batch_size=4, pin_memory=False)
    assert not loader.drop_last and isinstance(loader.sampler, torch.utils.data.SequentialSampler)
    assert loader.worker_init_fn is None and loader.generator is None
    loader = build_dataloader(ordered, batch_size=4, sampler=range(6, 15), drop_last=True,
                              pin_memory=False)
    assert [len(b["start"]) for b in loader] == [4, 4]
    val = EpisodeDataset(directory, clip_len=10, window_seed=0)
    batch = next(iter(build_dataloader(val, batch_size=5, pin_memory=False)))
    assert batch["frames"].shape == (5, 10, 3, 240, 320)
    assert batch["actions"].dtype == torch.int64 and batch["poses"].shape == (5, 10, 3)


# ---------------------------------------------------------------------- frame cache, sampler
def test_frame_cache_drops_the_last_frame(toy_split, tmp_path):
    directory = toy_split({"MAP001_episode_00000": 12, "MAP001_episode_00001": 13})
    dataset = EpisodeDataset(directory, clip_len=10)
    cache = dataset.build_frame_cache(cache_path=tmp_path / "cache" / "toy", workers=2)
    assert cache.ep_start.tolist() == [0, 11, 23] and cache.frames.shape == (23, 48, 64, 3)
    # Record t of an episode: frame t, pose and action of row t + 1 (never the end clamp).
    assert cache.actions[:11].tolist() == list(range(1, 12))
    assert cache.poses[11:, 0].tolist() == [100.0 + i for i in range(1, 13)]
    clip = EpisodeDataset(directory, clip_len=12).get_clip(1, 0)
    small = area_downsample(clip["frames"]).permute(0, 2, 3, 1)
    assert torch.equal(cache.frames[11:], small)
    assert sorted(os.listdir(tmp_path / "cache")) == ["toy.frames.npy", "toy.meta.npz"]
    again = dataset.build_frame_cache(cache_path=tmp_path / "cache" / "toy", workers=2)
    assert torch.equal(again.frames, cache.frames)
    # Another episode list does not reuse the file.
    other = EpisodeDataset(directory, clip_len=10, episodes=[1])
    assert len(other.build_frame_cache(cache_path=tmp_path / "cache" / "toy", workers=2)) == 12


def test_transition_sampler_stream(toy_split):
    directory = toy_split({"MAP001_episode_00000": 12, "MAP001_episode_00001": 25})
    cache = EpisodeDataset(directory, clip_len=10).build_frame_cache(workers=2)
    sampler = TransitionSampler(cache, window=10, seed=5)
    # Windows of 10 records inside one episode: 2 in the first (11 records), 15 in the second.
    assert sampler.window_starts.tolist() == [0, 1] + list(range(11, 26))
    batch = sampler.sample(64)
    rng = np.random.default_rng(5)
    w = sampler.window_starts[rng.integers(0, 17, size=64)]
    offset = rng.integers(1, 10, size=64)
    t = w + 9 - offset
    assert batch["t"].tolist() == t.tolist() and batch["goal_offset"].tolist() == offset.tolist()
    assert torch.equal(batch["next_frames"], cache.frames[torch.from_numpy(t + 1)])
    assert (batch["goal_pose"] == cache.poses[w + 9]).all()
    assert (batch["episode"] == np.where(t < 11, 0, 1)).all()
    assert batch["action"].dtype == np.int64


# ---------------------------------------------------------------------- the shipped sample
SAMPLE_CFG = {"root": None, "train_dir": "perspective_train", "test_dir": "perspective_test",
              "action_dim": 19, "stats_file": "stats.json"}


@pytest.mark.parametrize(
    "spec, size",
    [
        (DataSpec("random_window", 10, "imagenet_center_crop", (224, 308),
                  val={"source": "test", "window_seed": 0}), (10, 3, 224, 308)),
        (DataSpec("sliding_windows", 4, "unit_resize_crop", (224, 224), order_seed=0,
                  val={"source": "test", "first_episodes": 3}), (4, 3, 224, 224)),
        (DataSpec("sliding_windows", 4, "unit_resize_crop", (224, 224), order_seed=0,
                  val={"source": "train_holdout", "fraction": 0.25, "seed": 42}), (4, 3, 224, 224)),
    ],
)
def test_build_dataset_on_the_sample(sample_root, spec, size):
    cfg = dict(SAMPLE_CFG, root=str(sample_root))
    train = build_dataset(cfg, spec, "train")
    val = build_dataset(cfg, spec, "val")
    item = val[0]
    assert tuple(item["frames"].shape) == size and item["frames"].dtype == torch.float32
    if spec.regime == "random_window":
        assert len(train) == 8 and len(val) == 4
        high = max(1, int(val.index.lengths[1]) - 10)  # pinned validation windows: seed 0 + 1
        expected = int(torch.randint(0, high, (1,), generator=torch.Generator().manual_seed(1)))
        assert int(val[1]["start"]) == expected
    elif spec.val["source"] == "test":
        assert set(val.episodes) == {0, 1, 2}
    else:
        assert sorted(train.episodes + val.episodes) == list(range(8)) and len(val.episodes) == 2


def test_frame_cache_on_the_sample(sample_root):
    spec = DataSpec("transitions", 10, "area_downsample", (48, 64))
    cache = build_dataset(dict(SAMPLE_CFG, root=str(sample_root)), spec, "train", workers=4)
    assert len(cache) == 147 - 8 and cache.frames.shape[1:] == (48, 64, 3)
    batch = TransitionSampler(cache, window=10, seed=0).sample(8)
    assert batch["frames"].shape == (8, 48, 64, 3)


@pytest.mark.data
def test_full_padoom_counts(padoom_root: Path):
    train = EpisodeIndex.load(padoom_root / "perspective_train")
    test = EpisodeIndex.load(padoom_root / "perspective_test")
    assert (train.num_episodes, train.num_frames) == (29250, 1508169)
    assert (test.num_episodes, test.num_frames) == (3650, 189441)
    assert len(sliding_windows(train.lengths, range(train.num_episodes), 4)) == 1420419


@pytest.mark.parametrize("name, view", [("pdoom", "perspective"), ("adoom", "bev")])
def test_dataset_configs(name, view, sample_root):
    from omegaconf import OmegaConf

    from jepath.config import load_yaml

    cfg = load_yaml("data", name)
    assert cfg.view == view and cfg.train_dir == f"{view}_train" and cfg.action_dim == 19
    assert OmegaConf.is_missing(cfg, "root")
    cfg.root = str(sample_root)
    spec = DataSpec("random_window", 10, "imagenet_center_crop", (224, 308))
    dataset = build_dataset(OmegaConf.to_container(cfg), spec, "train")
    assert len(dataset) == 8 and dataset.directory.name == f"{view}_train"

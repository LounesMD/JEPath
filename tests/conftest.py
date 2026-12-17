"""Shared test helpers: where the sample data are, how to skip, how to write a toy episode.

* ``SAMPLE_ROOT`` / ``sample_root``: ``tests/data/padoom_sample``, a few real PADoom episodes in
  the dataset layout (``perspective_{train,test}``, ``bev_{train,test}``, ``stats.json``, and the
  route records ``routes/``), plus its odometry clip list ``odometry_clips.csv``, small enough to
  ship. The README's training and odometry commands run on it.
* ``padoom_root``: the full PADoom dataset, from the environment variable ``JEPATH_PADOOM``; tests
  that need it are marked ``data`` and skip without it. Tests marked ``gpu`` skip without CUDA.
* ``write_episode`` / ``toy_split``: synthetic episodes whose frame ``t`` is a flat grey of level
  :func:`toy_level` ``(t)``, so a decoded frame tells its index despite video compression
  (decoded levels are within 2 of the written ones).

Index files built during a test session go to a temporary ``$JEPATH_CACHE``.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Callable, Optional, Sequence, Union

import numpy as np
import pytest
import torch
from omegaconf import DictConfig, OmegaConf

from jepath.config import load_yaml


def load_config(method: Union[str, Path], overrides: Sequence[str] = ()) -> DictConfig:
    """Configuration of a method with command-line ``key=value`` overrides applied."""
    cfg = load_yaml("methods", method)
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(list(overrides)))
    return cfg


SAMPLE_ROOT = Path(__file__).resolve().parent / "data" / "padoom_sample"
PADOOM_ENV = "JEPATH_PADOOM"


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Tests marked ``gpu`` are skipped on a machine without a CUDA device."""
    if torch.cuda.is_available():
        return
    skip = pytest.mark.skip(reason="needs a CUDA device")
    for item in items:
        if "gpu" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(scope="session", autouse=True)
def _private_index_cache(tmp_path_factory: pytest.TempPathFactory):
    """Keep the index files built by the tests out of the user's cache."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("JEPATH_CACHE", str(tmp_path_factory.mktemp("jepath_cache")))
        yield


@pytest.fixture(scope="session")
def sample_root() -> Path:
    """Root of the shipped PADoom sample."""
    if not (SAMPLE_ROOT / "perspective_train").is_dir():
        pytest.skip("the PADoom sample (tests/data/padoom_sample) is missing")
    return SAMPLE_ROOT


@pytest.fixture(scope="session")
def padoom_root() -> Path:
    """Root of the full PADoom dataset (``$JEPATH_PADOOM``)."""
    root = os.environ.get(PADOOM_ENV)
    if not root or not (Path(root) / "perspective_train").is_dir():
        pytest.skip(f"set {PADOOM_ENV} to the PADoom dataset folder to run this test")
    return Path(root)


def toy_level(t: int) -> int:
    """Grey level of frame ``t`` of a toy episode (cycles every 12 frames)."""
    return 10 + 20 * (t % 12)


def write_episode(
    directory: Path,
    stem: str,
    num_frames: int,
    *,
    actions: Optional[Sequence[int]] = None,
    poses: Optional[np.ndarray] = None,
    num_rows: Optional[int] = None,
    size: tuple[int, int] = (240, 320),
) -> None:
    """Write ``<stem>.mp4`` (``num_frames`` flat grey frames) and ``<stem>.parquet``.

    Defaults: ``actions[i] = i % 19``; pose of row ``i`` = ``(100 + i, -50 - 2 i, 15 i mod 360)``.
    ``num_rows`` (default ``num_frames``) lets a test write a parquet that disagrees with its video.
    """
    # pyarrow after torch: loaded first, it can leave torchcodec's FFmpeg libraries unloadable.
    import pyarrow as pa
    import pyarrow.parquet as pq
    from torchcodec.encoders import VideoEncoder

    directory.mkdir(parents=True, exist_ok=True)
    frames = torch.stack(
        [torch.full((3, *size), toy_level(t), dtype=torch.uint8) for t in range(num_frames)]
    )
    VideoEncoder(frames, frame_rate=8.75).to_file(directory / f"{stem}.mp4", codec="h264")
    rows = num_frames if num_rows is None else num_rows
    if actions is None:
        actions = [i % 19 for i in range(rows)]
    if poses is None:
        i = np.arange(rows, dtype=np.float64)
        poses = np.stack([100.0 + i, -50.0 - 2.0 * i, (15.0 * i) % 360.0], axis=1)
    table = pa.table(
        {
            "frame_id": np.arange(rows, dtype=np.int64),
            "action": np.asarray(actions, dtype=np.int64),
            "position_x": poses[:, 0],
            "position_y": poses[:, 1],
            "angle": poses[:, 2],
        }
    )
    pq.write_table(table, directory / f"{stem}.parquet")


@pytest.fixture
def toy_split(tmp_path: Path) -> Callable[..., Path]:
    """Factory: ``toy_split({"MAP001_episode_00000": 14, ...})`` -> a folder of toy episodes."""

    def make(lengths: dict[str, int], name: str = "perspective_train") -> Path:
        directory = tmp_path / name
        for stem, n in lengths.items():
            write_episode(directory, stem, n)
        return directory

    return make

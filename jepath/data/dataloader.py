# The sliding-window enumeration and its one-time seeded permutation reproduce the
# `TrajSlicerDataset` of DINO-WM (https://github.com/gaoyuezhou/dino_wm, datasets/traj_dset.py),
# MIT licence, Copyright (c) 2025 gaoyuezhou. `holdout_split` reproduces `split_traj_datasets` of
# the same file, applied to whole episodes as in Temporal Straightening (MIT licence,
# https://github.com/agentic-learning-ai-lab/temporal-straightening). Changes: windows are
# enumerated with numpy, the permutation is drawn from an explicit `numpy.random.RandomState`
# instead of the global stream, and the split returns episode indices.
"""The dataloader of every method: one reader of the episodes, one alignment rule, four regimes.

On disk a split is a folder of episodes, ``<root>/<view>_<split>/<stem>.mp4`` plus the same-stem
``<stem>.parquet``. Parquet row ``i`` holds the action executed at step ``i`` and the pose read
BEFORE it; mp4 frame ``i`` is the screen AFTER it. Hence, for frame ``t``:

* the pose OF frame ``t`` and the action executed FROM frame ``t`` are parquet row ``t + 1``;
* the last frame has neither: it is given the last row (the pose of the previous frame and the
  action that produced it). This end clamp is a property of the paper's data pipeline; it lives
  in :meth:`EpisodeIndex.aligned_rows` and nowhere else.

Sampling regimes:

* ``random_window`` (JEPath, JEPA-WM): one window of ``clip_len`` frames per episode, drawn
  afresh at every visit (or pinned with ``window_seed``);
* ``sliding_windows`` (DINO-WM, TS, NWM, RAE-NWM): every window of every episode, optionally
  in one fixed permuted order that every epoch replays;
* ``windows``: an explicit list of ``(episode, start)`` (odometry clip lists, tests);
* ``transitions`` (GCIQL, GCBC): a :class:`FrameCache` of downsampled frames held in memory
  and a :class:`TransitionSampler` drawing goal-conditioned transitions from it.

A clip is a dict: ``frames`` ``(T, 3, 240, 320)`` uint8 (or the frame transform's output),
``actions`` ``(T,)`` int64, ``poses`` ``(T, 3)`` float32 ``(x, y, yaw)`` in world units and
degrees counter-clockwise from +x (the parquet doubles rounded to float32), ``episode`` (index
into the split's sorted stems) and ``start`` (first frame).
"""

from __future__ import annotations

import bisect
import hashlib
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence, Union

import numpy as np
import torch
from einops import rearrange
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from jepath.data.spec import DataSpec
from jepath.data.transforms import area_downsample, make_frame_transform

log = logging.getLogger(__name__)
#: Frames downsampled at a time when the policies' frame cache is built.
_DOWNSAMPLE_CHUNK = 32

#: Parquet columns read by the index: the action index and the pose ``(x, y, yaw in degrees)``.
ACTION_COLUMN = "action"
POSE_COLUMNS = ("position_x", "position_y", "angle")
#: Index file name inside a split folder (written only on request, see ``compute_stats.py``).
INDEX_FILE = "index.npz"
INDEX_VERSION = 1

EpisodeRef = Union[int, str]
SampleFn = Callable[[dict[str, Any]], dict[str, Any]]


def cache_dir() -> Path:
    """Folder for index files built on the fly: ``$JEPATH_CACHE``, else ``~/.cache/jepath``."""
    return Path(os.environ.get("JEPATH_CACHE") or Path.home() / ".cache" / "jepath")


def _private_tmp(path: Path) -> Path:
    """A temporary name beside ``path``, unique to this process, with the same suffix."""
    return path.with_name(f"{path.stem}.{os.getpid()}.tmp{path.suffix}")


def list_episodes(directory: Union[str, Path]) -> list[str]:
    """Sorted stems of a split folder. Every ``.mp4`` needs its ``.parquet`` and vice versa;
    other files are ignored."""
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(f"no episode folder {directory}")
    videos, tables = set(), set()
    for name in os.listdir(directory):
        stem, ext = os.path.splitext(name)
        if ext == ".mp4":
            videos.add(stem)
        elif ext == ".parquet":
            tables.add(stem)
    unpaired = sorted(videos ^ tables)
    if unpaired:
        raise FileNotFoundError(
            f"{directory}: {len(unpaired)} episodes have an .mp4 without a .parquet or the "
            f"reverse (first: {unpaired[:3]})"
        )
    if not videos:
        raise FileNotFoundError(f"{directory} holds no episode (<stem>.mp4 + <stem>.parquet)")
    return sorted(videos)


def _read_table(path: Path) -> tuple[np.ndarray, np.ndarray]:
    # Imported after torch on purpose: a pyarrow loaded first can bring an older C++ runtime
    # that leaves torchcodec's FFmpeg libraries unloadable.
    import pyarrow.parquet as pq

    table = pq.read_table(path, columns=[ACTION_COLUMN, *POSE_COLUMNS])
    if table.num_rows == 0:
        raise ValueError(f"{path} has no rows")
    action = table.column(ACTION_COLUMN).to_numpy().astype(np.int64)
    pose = np.stack([table.column(c).to_numpy().astype(np.float64) for c in POSE_COLUMNS], 1)
    return action, pose


@dataclass(frozen=True)
class EpisodeIndex:
    """Actions and poses of every episode of a split folder, as RAW parquet rows.

    Attributes:
        directory: the split folder.
        stems: sorted episode stems; an episode is identified by its position in this list.
        lengths: ``(E,)`` int64 number of frames (= parquet rows) per episode.
        offsets: ``(E + 1,)`` int64 first row of each episode in the concatenated arrays.
        action: ``(R,)`` int16 raw ``action`` column.
        pose: ``(R, 3)`` float64 raw ``(position_x, position_y, angle)``.
    """

    directory: Path
    stems: list[str]
    lengths: np.ndarray
    offsets: np.ndarray
    action: np.ndarray
    pose: np.ndarray

    @property
    def num_episodes(self) -> int:
        return len(self.stems)

    @property
    def num_frames(self) -> int:
        return int(self.offsets[-1])

    # ------------------------------------------------------------------ alignment
    def aligned_rows(self, episode: int, frames: np.ndarray) -> np.ndarray:
        """Row of the pose OF, and the action FROM, each of ``frames`` (the one alignment rule).

        Frame ``t`` maps to parquet row ``min(t + 1, n - 1)``: the last frame takes the last row.
        """
        n = int(self.lengths[episode])
        return self.offsets[episode] + np.minimum(np.asarray(frames, dtype=np.int64) + 1, n - 1)

    def aligned(self, episode: int, frames: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``(actions int64, poses float32)`` of ``frames`` of ``episode``."""
        rows = self.aligned_rows(episode, frames)
        return self.action[rows].astype(np.int64), self.pose[rows].astype(np.float32)

    def episode_id(self, episode: EpisodeRef) -> int:
        """Position of an episode given its index or its stem (with or without ``.mp4``)."""
        if isinstance(episode, (int, np.integer)):
            if not 0 <= int(episode) < self.num_episodes:
                raise IndexError(f"episode {episode} out of range [0, {self.num_episodes})")
            return int(episode)
        stem = str(episode)
        stem = stem[: -len(".mp4")] if stem.endswith(".mp4") else stem
        position = bisect.bisect_left(self.stems, stem)
        if position == self.num_episodes or self.stems[position] != stem:
            raise KeyError(f"no episode {stem!r} in {self.directory}")
        return position

    def check_actions(self, action_dim: int) -> None:
        """Raise when an action index falls outside ``[0, action_dim)``."""
        bad = np.flatnonzero((self.action < 0) | (self.action >= action_dim))
        if bad.size:
            episode = int(np.searchsorted(self.offsets, bad[0], side="right") - 1)
            raise ValueError(
                f"{self.directory}: episode {self.stems[episode]} holds action "
                f"{int(self.action[bad[0]])}, outside the {action_dim}-action table"
            )

    # ------------------------------------------------------------------ building and caching
    @classmethod
    def build(
        cls, directory: Union[str, Path], stems: Optional[Sequence[str]] = None, workers: int = 32
    ) -> "EpisodeIndex":
        """Read the action and pose columns of every parquet of a split folder."""
        directory = Path(directory)
        stems = list(stems) if stems is not None else list_episodes(directory)
        log.info("indexing %d episodes of %s", len(stems), directory)
        with ThreadPoolExecutor(max(1, workers)) as pool:
            tables = list(pool.map(_read_table, [directory / f"{s}.parquet" for s in stems]))
        lengths = np.array([len(a) for a, _ in tables], dtype=np.int64)
        offsets = np.zeros(len(stems) + 1, dtype=np.int64)
        np.cumsum(lengths, out=offsets[1:])
        action = np.concatenate([a for a, _ in tables])
        if action.min() < np.iinfo(np.int16).min or action.max() > np.iinfo(np.int16).max:
            raise ValueError(f"{directory}: action indices do not fit in int16")
        return cls(
            directory=directory,
            stems=stems,
            lengths=lengths,
            offsets=offsets,
            action=action.astype(np.int16),
            pose=np.concatenate([p for _, p in tables]),
        )

    def save(self, path: Union[str, Path]) -> Path:
        """Write the index to ``path`` (an ``.npz`` file), atomically: several processes (the
        ranks of a data-parallel run) may build the same index at once."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = _private_tmp(path)
        np.savez(
            tmp,
            version=np.int64(INDEX_VERSION),
            stems=np.array(self.stems),
            lengths=self.lengths,
            action=self.action,
            pose=self.pose,
        )
        tmp.replace(path)
        return path

    @classmethod
    def read(cls, path: Union[str, Path], directory: Union[str, Path]) -> "EpisodeIndex":
        """Read an index file written by :meth:`save` for the split folder ``directory``."""
        with np.load(path) as data:
            if int(data["version"]) != INDEX_VERSION:
                raise ValueError(f"{path}: index version {int(data['version'])} != {INDEX_VERSION}")
            lengths = data["lengths"].astype(np.int64)
            offsets = np.zeros(len(lengths) + 1, dtype=np.int64)
            np.cumsum(lengths, out=offsets[1:])
            stems, action, pose = [str(s) for s in data["stems"]], data["action"], data["pose"]
        rows = int(offsets[-1])
        if (
            len(stems) != len(lengths)
            or action.shape != (rows,)
            or pose.shape != (rows, len(POSE_COLUMNS))
            or (lengths < 1).any()
        ):
            raise ValueError(f"{path} is not a consistent episode index; delete it to rebuild it")
        return cls(
            directory=Path(directory),
            stems=stems,
            lengths=lengths,
            offsets=offsets,
            action=action,
            pose=pose,
        )

    @staticmethod
    def cache_path(directory: Union[str, Path]) -> Path:
        """Where :meth:`load` keeps the index of a folder that has no ``index.npz``."""
        directory = Path(directory).resolve()
        key = hashlib.sha1(str(directory).encode()).hexdigest()[:16]
        return cache_dir() / "index" / f"{directory.name}-{key}.npz"

    @classmethod
    def load(cls, directory: Union[str, Path], workers: int = 32) -> "EpisodeIndex":
        """Index of a split folder: ``<folder>/index.npz`` if present, else the user cache, else
        built from the parquets and written to the user cache (never into the dataset).

        A cached index is used only if its stems are exactly the folder's; the row count of
        each episode is checked against its video when the video is first decoded.
        """
        directory = Path(directory)
        stems = list_episodes(directory)
        for candidate in (directory / INDEX_FILE, cls.cache_path(directory)):
            if candidate.exists():
                index = cls.read(candidate, directory)
                if index.stems == stems:
                    return index
                log.warning("%s does not match the episodes of %s; ignored", candidate, directory)
        index = cls.build(directory, stems, workers)
        index.save(cls.cache_path(directory))
        return index


def holdout_split(num_episodes: int, fraction: float, seed: int) -> tuple[list[int], list[int]]:
    """Episode-level train / validation split of one folder (the TS recipe).

    ``torch.randperm(num_episodes)`` from a generator seeded with ``seed``; the first
    ``int((1 - fraction) * num_episodes)`` entries train, the rest validate. Both lists keep the
    permutation order, which fixes the window enumeration and the statistics' summation order.
    """
    if not 0.0 < float(fraction) < 1.0:
        raise ValueError(f"the validation fraction must lie in (0, 1), got {fraction}")
    perm = torch.randperm(num_episodes, generator=torch.Generator().manual_seed(int(seed)))
    # The recipe writes the TRAINING share (int(0.95 * n)); 1 - fraction is rounded back to that
    # decimal, since the subtraction can leave a last-bit error (1 - 0.9 != 0.1).
    n_train = int(round(1.0 - float(fraction), 12) * num_episodes)
    order = perm.tolist()
    return order[:n_train], order[n_train:]


def sliding_windows(lengths: np.ndarray, episodes: Sequence[int], clip_len: int) -> np.ndarray:
    """``(n, 2)`` int64 ``(episode, start)`` of every window of ``clip_len`` frames, episodes in
    the given order, starts increasing. Episodes shorter than ``clip_len`` have none."""
    episodes = np.asarray(episodes, dtype=np.int64)
    counts = np.maximum(lengths[episodes] - clip_len + 1, 0)
    owner = np.repeat(episodes, counts)
    first = np.repeat(np.cumsum(counts) - counts, counts)
    return np.stack([owner, np.arange(len(owner), dtype=np.int64) - first], axis=1)


class EpisodeDataset(Dataset):
    """Clips of the episodes of one split folder.

    Args:
        directory: split folder (``<root>/<view>_<split>``).
        regime: ``"random_window"``, ``"sliding_windows"`` or ``"windows"`` (see the module).
        clip_len: frames per clip.
        frame_transform: applied to the uint8 frames of every clip (``None``: raw frames).
        window_seed: ``random_window`` only. ``None`` draws each window from the global torch
            RNG of the process (of the dataloader worker), so an episode gets a new window at
            every visit; an int pins item ``i`` to ``torch.Generator().manual_seed(seed + i)``.
        order_seed: ``sliding_windows`` only. Windows are visited in the permutation
            ``RandomState(order_seed).permutation(n_windows)``; a ``RandomState`` object is
            drawn from instead (two datasets sharing one reproduce consecutive draws of one
            stream). ``None`` keeps the enumeration order.
        episodes: subset AND order of the episodes (indices into the sorted stems).
        windows: ``regime="windows"`` only: ``(episode, start)`` pairs, the episode as an
            index or a stem.
        short: an episode shorter than ``clip_len`` raises (``"error"``) or is skipped
            (``"drop"``).
        seek_mode: torchcodec seek mode.
        action_dim: raise if an action of the folder falls outside ``[0, action_dim)``.
        sample_fn: applied to every item in the worker, after the frame transform; a method uses
            it to add inputs that must be computed on the CPU.
        index: a pre-loaded :class:`EpisodeIndex` of ``directory``.
    """

    def __init__(
        self,
        directory: Union[str, Path],
        *,
        regime: str = "random_window",
        clip_len: int = 10,
        frame_transform: Optional[Callable[[Tensor], Tensor]] = None,
        window_seed: Optional[int] = None,
        order_seed: Union[int, np.random.RandomState, None] = None,
        episodes: Optional[Sequence[int]] = None,
        windows: Optional[Sequence[tuple[EpisodeRef, int]]] = None,
        short: str = "error",
        seek_mode: str = "approximate",
        action_dim: Optional[int] = None,
        sample_fn: Optional[SampleFn] = None,
        index: Optional[EpisodeIndex] = None,
    ) -> None:
        if regime not in ("random_window", "sliding_windows", "windows"):
            raise ValueError(f"unknown regime {regime!r}")
        if (windows is not None) != (regime == "windows"):
            raise ValueError("an explicit `windows` list goes with regime='windows', and only it")
        if window_seed is not None and regime != "random_window":
            raise ValueError("window_seed applies to regime='random_window' only")
        if order_seed is not None and regime != "sliding_windows":
            raise ValueError("order_seed applies to regime='sliding_windows' only")
        if short not in ("error", "drop"):
            raise ValueError(f"short must be 'error' or 'drop', got {short!r}")
        if clip_len < 1:
            raise ValueError(f"clip_len must be positive, got {clip_len}")
        self.directory = Path(directory)
        self.index = index if index is not None else EpisodeIndex.load(self.directory)
        if action_dim is not None:
            self.index.check_actions(action_dim)
        self.regime = regime
        self.clip_len = int(clip_len)
        self.frame_transform = frame_transform
        self.window_seed = window_seed
        self.seek_mode = seek_mode
        self.sample_fn = sample_fn
        self._checked: set[int] = set()

        if regime == "windows":
            pairs = [(self.index.episode_id(e), int(s)) for e, s in windows]
            for e, s in pairs:
                self._check_window(e, s, self.clip_len)
            self.windows = np.array(pairs, dtype=np.int64).reshape(-1, 2)
            self.episodes = sorted({e for e, _ in pairs})
            self.order = None
            return

        selected = list(range(self.index.num_episodes)) if episodes is None else list(episodes)
        too_short = [e for e in selected if self.index.lengths[e] < self.clip_len]
        if too_short:
            stems = [self.index.stems[e] for e in too_short[:3]]
            if short == "error":
                raise ValueError(
                    f"{len(too_short)} episodes of {self.directory} are shorter than "
                    f"{self.clip_len} frames (first: {stems}); pass short='drop' to skip them"
                )
            log.warning("skipping %d episodes shorter than %d frames (first: %s)",
                        len(too_short), self.clip_len, stems)
            dropped = set(too_short)
            selected = [e for e in selected if e not in dropped]
        self.episodes = selected
        self.windows = None
        self.order = None
        if regime == "sliding_windows":
            self.windows = sliding_windows(self.index.lengths, self.episodes, self.clip_len)
            if order_seed is not None:
                rng = (
                    order_seed
                    if isinstance(order_seed, np.random.RandomState)
                    else np.random.RandomState(int(order_seed))
                )
                self.order = rng.permutation(len(self.windows))

    # ------------------------------------------------------------------ dataset protocol
    @property
    def stems(self) -> list[str]:
        """Sorted stems of the folder; ``clip["episode"]`` indexes this list."""
        return self.index.stems

    def __len__(self) -> int:
        if self.regime == "random_window":
            return len(self.episodes)
        return len(self.windows)

    def __getitem__(self, i: int) -> dict[str, Any]:
        if self.regime == "random_window":
            episode = self.episodes[i]
            # Starts in [0, n - clip_len): the paper's rule, under which the last frame of an
            # episode (whose pose is end-clamped) never enters a clip unless n == clip_len.
            high = max(1, int(self.index.lengths[episode]) - self.clip_len)
            generator = None
            if self.window_seed is not None:
                generator = torch.Generator().manual_seed(int(self.window_seed) + int(i))
            start = int(torch.randint(0, high, (1,), generator=generator))
        else:
            j = int(self.order[i]) if self.order is not None else i
            episode, start = (int(v) for v in self.windows[j])
        clip = self.get_clip(episode, start)
        return self.sample_fn(clip) if self.sample_fn is not None else clip

    # ------------------------------------------------------------------ reading
    def _check_window(self, episode: int, start: int, length: int) -> None:
        n = int(self.index.lengths[episode])
        if start < 0 or start + length > n:
            raise IndexError(
                f"frames {start}..{start + length - 1} are outside episode "
                f"{self.index.stems[episode]} ({n} frames)"
            )

    def decode(self, episode: int, frames: Sequence[int]) -> Tensor:
        """``(T, 3, H, W)`` uint8 frames of an episode; checks the video length once."""
        from torchcodec.decoders import VideoDecoder

        path = self.directory / f"{self.index.stems[episode]}.mp4"
        decoder = VideoDecoder(
            str(path), device="cpu", num_ffmpeg_threads=1, seek_mode=self.seek_mode
        )
        if episode not in self._checked:
            n = int(self.index.lengths[episode])
            if decoder.metadata.num_frames != n:
                raise ValueError(
                    f"{path} has {decoder.metadata.num_frames} frames but its parquet {n} rows "
                    "(as read into the episode index; a stale index.npz or cached index is "
                    "rebuilt once deleted)"
                )
            self._checked.add(episode)
        return decoder.get_frames_at(indices=[int(f) for f in frames]).data

    def get_clip(self, episode: EpisodeRef, start: int) -> dict[str, Any]:
        """Frames ``start .. start + clip_len - 1`` of an episode with their actions and poses."""
        episode = self.index.episode_id(episode)
        self._check_window(episode, start, self.clip_len)
        frame_ids = np.arange(start, start + self.clip_len)
        frames = self.decode(episode, frame_ids)
        if self.frame_transform is not None:
            frames = self.frame_transform(frames)
        actions, poses = self.index.aligned(episode, frame_ids)
        return {
            "frames": frames,
            "actions": torch.from_numpy(actions),
            "poses": torch.from_numpy(poses),
            "episode": torch.tensor(episode, dtype=torch.int64),
            "start": torch.tensor(start, dtype=torch.int64),
        }

    def build_frame_cache(
        self,
        size: tuple[int, int] = (48, 64),
        cache_path: Union[str, Path, None] = None,
        device: Union[str, torch.device] = "cpu",
        workers: int = 32,
    ) -> "FrameCache":
        """Downsample every frame but the last of each episode into a :class:`FrameCache`.

        Episodes are taken in this dataset's order (``episodes``). ``cache_path`` (a file
        prefix) keeps the result on disk: ``<prefix>.frames.npy`` and ``<prefix>.meta.npz``,
        reused when they describe the same episodes and size.
        """
        size = (int(size[0]), int(size[1]))
        stems = [self.index.stems[e] for e in self.episodes]
        records = self.index.lengths[self.episodes] - 1
        ep_start = np.zeros(len(stems) + 1, dtype=np.int64)
        np.cumsum(records, out=ep_start[1:])
        frames = _load_cached_frames(cache_path, stems, ep_start, size)
        if frames is None:
            frames = np.empty((int(ep_start[-1]), *size, 3), dtype=np.uint8)

            def fill(k: int) -> None:
                episode, m, start = self.episodes[k], int(records[k]), int(ep_start[k])
                video = self.decode(episode, range(m))
                # By chunks: the downsample widens to int32, and a whole episode per thread
                # would take ~8 GB of host memory with 32 threads (the result is the same).
                for i in range(0, m, _DOWNSAMPLE_CHUNK):
                    small = area_downsample(video[i : i + _DOWNSAMPLE_CHUNK], size)
                    frames[start + i : start + i + len(small)] = rearrange(
                        small, "t c h w -> t h w c"
                    )

            log.info("decoding %d frames of %d episodes", ep_start[-1], len(stems))
            with ThreadPoolExecutor(max(1, workers)) as pool:
                list(pool.map(fill, range(len(stems))))
            if cache_path is not None:
                _save_cached_frames(cache_path, frames, stems, ep_start)
        actions, poses = zip(*(self.index.aligned(e, np.arange(m)) for e, m in
                               zip(self.episodes, records)))
        return FrameCache(
            frames=torch.from_numpy(frames).to(device),
            poses=np.concatenate(poses),
            actions=np.concatenate(actions),
            ep_start=ep_start,
            stems=stems,
        )


def _cache_files(prefix: Union[str, Path]) -> tuple[Path, Path]:
    prefix = Path(prefix)
    return (
        prefix.with_name(prefix.name + ".frames.npy"),
        prefix.with_name(prefix.name + ".meta.npz"),
    )


def _load_cached_frames(
    prefix: Union[str, Path, None], stems: list[str], ep_start: np.ndarray, size: tuple[int, int]
) -> Optional[np.ndarray]:
    if prefix is None:
        return None
    frames_file, meta_file = _cache_files(prefix)
    if not (frames_file.exists() and meta_file.exists()):
        return None
    with np.load(meta_file) as meta:
        same = (
            [str(s) for s in meta["stems"]] == stems
            and np.array_equal(meta["ep_start"], ep_start)
            and tuple(int(v) for v in meta["size"]) == size
        )
    if not same:
        log.warning("%s describes other episodes; rebuilding the frame cache", meta_file)
        return None
    return np.load(frames_file)


def _save_cached_frames(
    prefix: Union[str, Path], frames: np.ndarray, stems: list[str], ep_start: np.ndarray
) -> None:
    frames_file, meta_file = _cache_files(prefix)
    frames_file.parent.mkdir(parents=True, exist_ok=True)
    # Written under temporary names and renamed, frames first: an interrupted write leaves no
    # meta file, and a cache without one is rebuilt.
    meta_file.unlink(missing_ok=True)
    tmp_frames, tmp_meta = _private_tmp(frames_file), _private_tmp(meta_file)
    np.save(tmp_frames, frames)
    tmp_frames.replace(frames_file)
    np.savez(tmp_meta, stems=np.array(stems), ep_start=ep_start, size=np.array(frames.shape[1:3]))
    tmp_meta.replace(meta_file)


@dataclass
class FrameCache:
    """Every frame but the last of each episode, downsampled, with its aligned pose and action.

    Record ``r`` of episode ``e`` (``ep_start[e] <= r < ep_start[e + 1]``) is frame
    ``r - ep_start[e]`` of the episode; an episode of ``n`` frames holds ``n - 1`` records.

    Attributes:
        frames: ``(R, h, w, 3)`` uint8 on the CPU or a CUDA device.
        poses: ``(R, 3)`` float32 ``(x, y, yaw_deg)`` of each record's frame.
        actions: ``(R,)`` int64 action executed from each record's frame.
        ep_start: ``(E + 1,)`` int64 first record of each episode.
        stems: episode stems, in record order.
    """

    frames: Tensor
    poses: np.ndarray
    actions: np.ndarray
    ep_start: np.ndarray
    stems: list[str]

    def __len__(self) -> int:
        return int(self.ep_start[-1])


class TransitionSampler:
    """Goal-conditioned transitions drawn from a :class:`FrameCache` (the policies' regime).

    A window of ``window`` consecutive records of one episode is drawn uniformly, its last record
    is the goal ``g`` and the state is ``t = g - j`` with ``j`` uniform in ``[1, window - 1]``.
    Random numbers come from ``numpy.random.default_rng(seed)``, two draws per batch (windows,
    then offsets), so a seed fixes the whole stream.
    """

    def __init__(self, cache: FrameCache, window: int = 10, seed: int = 0) -> None:
        if window < 2:
            raise ValueError(f"window must be at least 2, got {window}")
        self.cache = cache
        self.window = int(window)
        self.rng = np.random.default_rng(seed)
        lengths = np.diff(cache.ep_start)
        self.episode_of = np.repeat(np.arange(len(lengths)), lengths)
        last = cache.ep_start[self.episode_of + 1] - 1
        records = np.arange(len(cache))
        self.window_starts = records[records + self.window - 1 <= last]
        if len(self.window_starts) == 0:
            raise ValueError(f"no episode of the cache holds a window of {self.window} records")

    def sample(self, batch_size: int) -> dict[str, Any]:
        """One batch.

        Returns:
            ``frames``, ``next_frames``: ``(B, h, w, 3)`` uint8 on the cache's device (records
            ``t`` and ``t + 1``); ``pose``, ``next_pose``, ``goal_pose``: ``(B, 3)`` float32;
            ``action``: ``(B,)`` int64 executed from ``t``; ``goal_offset``: ``(B,)`` ``g - t``;
            ``episode``, ``t``: ``(B,)`` int64. Everything but the frames is numpy.
        """
        w = self.window_starts[self.rng.integers(0, len(self.window_starts), size=batch_size)]
        offset = self.rng.integers(1, self.window, size=batch_size)
        goal = w + self.window - 1
        t = goal - offset
        index = torch.from_numpy(t).to(self.cache.frames.device)
        return {
            "frames": self.cache.frames[index],
            "next_frames": self.cache.frames[index + 1],
            "pose": self.cache.poses[t],
            "next_pose": self.cache.poses[t + 1],
            "goal_pose": self.cache.poses[goal],
            "action": self.cache.actions[t],
            "goal_offset": offset,
            "episode": self.episode_of[t],
            "t": t,
        }


# ---------------------------------------------------------------------- building from configs
#: Keys of ``DataSpec.val`` per validation source: the test folder (optionally its first
#: episodes only), or episodes held out of the training folder.
VAL_KEYS = {
    "test": {"source", "window_seed", "first_episodes"},
    "train_holdout": {"source", "window_seed", "fraction", "seed"},
}


def build_dataset(
    dataset_cfg: Mapping[str, Any],
    spec: DataSpec,
    split: str,
    *,
    sample_fn: Optional[SampleFn] = None,
    device: Union[str, torch.device] = "cpu",
    workers: int = 32,
    cache_path: Union[str, Path, None] = None,
) -> Union[EpisodeDataset, FrameCache]:
    """The training (``split="train"``) or validation (``"val"``) data of a method.

    Args:
        dataset_cfg: the ``dataset`` block (``root``, ``train_dir``, ``test_dir``,
            ``action_dim``).
        spec: the method's :class:`DataSpec`.
        split: ``"train"`` or ``"val"``; the validation data follow ``spec.val``.
        sample_fn: see :class:`EpisodeDataset`.
        device, workers, cache_path: ``transitions`` only, see
            :meth:`EpisodeDataset.build_frame_cache`.
    """
    if split not in ("train", "val"):
        raise ValueError(f"split must be 'train' or 'val', got {split!r}")
    root = Path(str(dataset_cfg["root"]))
    train_dir = root / str(dataset_cfg["train_dir"])
    test_dir = root / str(dataset_cfg["test_dir"])
    action_dim = int(dataset_cfg["action_dim"])
    val = dict(spec.val or {})
    source = val.get("source", "test")
    if source not in VAL_KEYS:
        raise ValueError(f"unknown validation source {source!r}; expected one of {list(VAL_KEYS)}")
    unknown = set(val) - VAL_KEYS[source]
    if unknown:
        raise KeyError(f"unknown keys {sorted(unknown)} in the {source!r} validation rule")
    directory = test_dir if split == "val" and source == "test" else train_dir
    index = EpisodeIndex.load(directory)

    episodes: Optional[list[int]] = None
    if source == "train_holdout":
        train_eps, val_eps = holdout_split(index.num_episodes, val["fraction"], val["seed"])
        episodes = train_eps if split == "train" else val_eps
    elif split == "val" and "first_episodes" in val:
        episodes = list(range(min(int(val["first_episodes"]), index.num_episodes)))

    common = dict(
        frame_transform=make_frame_transform(spec.frame_transform, spec.frame_size),
        episodes=episodes,
        action_dim=action_dim,
        sample_fn=sample_fn,
        index=index,
    )
    if spec.regime == "transitions":
        if spec.frame_transform not in (None, "area_downsample"):
            raise ValueError("the transitions regime caches area-downsampled frames only")
        dataset = EpisodeDataset(directory, clip_len=spec.clip_len, short="drop", **common)
        size = tuple(spec.frame_size) if spec.frame_size is not None else (48, 64)
        return dataset.build_frame_cache(size, cache_path, device, workers)
    if spec.regime == "random_window":
        window_seed = val.get("window_seed") if split == "val" else None
        return EpisodeDataset(
            directory, clip_len=spec.clip_len, window_seed=window_seed, **common
        )
    order: Union[np.random.RandomState, None] = None
    if spec.order_seed is not None:
        order = np.random.RandomState(spec.order_seed)
        if split == "val":
            # The validation order is the second permutation of the stream the training
            # windows were permuted with: draw the training one first.
            train_index = index if directory == train_dir else EpisodeIndex.load(train_dir)
            train_eps = (
                holdout_split(train_index.num_episodes, val["fraction"], val["seed"])[0]
                if source == "train_holdout"
                else range(train_index.num_episodes)
            )
            order.permutation(len(sliding_windows(train_index.lengths, train_eps, spec.clip_len)))
    # Sliding windows are decoded with seek_mode="exact", random windows with "approximate": the
    # modes of the loaders each family was trained with (they returned the same frames wherever
    # both were compared).
    return EpisodeDataset(
        directory,
        regime="sliding_windows",
        clip_len=spec.clip_len,
        order_seed=order,
        short="drop",
        seek_mode="exact",
        **common,
    )


def build_dataloader(
    dataset: EpisodeDataset,
    *,
    batch_size: int,
    num_workers: int = 0,
    sampler: Optional[Iterable[int]] = None,
    drop_last: bool = False,
    pin_memory: bool = True,
) -> DataLoader:
    """Batches of a dataset (``torch.utils.data.DataLoader``), in order or in ``sampler``'s order.

    No generator and no ``worker_init_fn`` are installed: the training framework's worker seeding
    applies (Lightning's under ``seed_everything(seed, workers=True)``, as in the paper's runs).
    """
    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory and torch.cuda.is_available(),
        drop_last=drop_last,
        persistent_workers=num_workers > 0,
        prefetch_factor=2 if num_workers > 0 else None,
    )

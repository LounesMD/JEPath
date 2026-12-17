"""Evaluation pairs and per-episode results: what the runners read and write, what the scorer reads.

Three small file formats live here, with their readers and writers (numpy and the standard
library only).

**Pairs file** (``benchmark/<name>/pairs/<pair set>/<map>.txt``). One ``(start, goal)`` pair per
row, whitespace separated; ``#`` lines are comments::

    pair_idx  start_x start_y start_heading  goal_x goal_y goal_heading  start_idx goal_idx
        spawn_x spawn_y spawn_heading  spawn_idx  history_actions  src

``spawn`` is the origin of the recorded route the pair was cut from and ``history_actions`` the
comma-joined actions that lead from it to the start pose (``-`` when there is none): an episode
restores the origin, replays them, and so reaches the start pose with real motion history.
``pair_idx`` is the key of a pair inside its file; it is never renumbered.

**Run directory**, one per evaluated (method, checkpoint, pair set, seed)::

    <run_dir>/run.json        what was run (see RUN_KEYS)
    <run_dir>/episodes.jsonl  one JSON object per episode, appended as episodes finish

An episode is keyed by ``(map, pair_idx)`` and holds the poses the agent occupied:
``positions[0]`` is the pose planning starts from and ``positions[k]`` the pose after the
``k``-th executed action. Positions are stored as float32. A run is resumable: reopening it
reports the keys already done. Shards of one run (same ``run.json``) merge by concatenating
their ``episodes.jsonl``.

**Geodesic table** (``benchmark/<name>/geodesics.json``): the shortest-path length of every pair
(the ``l`` of SPL), with the fingerprint of the mask it was computed on.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union

import numpy as np

from jepath.envs.masks import WalkableMask

log = logging.getLogger(__name__)

#: Version of the run-directory format.
SCHEMA = 1
RUN_FILE = "run.json"
EPISODES_FILE = "episodes.jsonl"
GEODESICS_FILE = "geodesics.json"

#: Keys every ``run.json`` carries. ``view`` is the observation, named after the dataset recorded
#: in it (``pdoom`` first-person, ``adoom`` top-down, ``dmlab``, ``procthor``);
#: ``pairs_sha256`` is :func:`pairs_sha256` of the pair-set DIRECTORY
#: (``benchmark/<name>/pairs/<pair set>``), whichever of its maps the run covers;
#: ``seed_kind`` says what ``seed`` is, and therefore what varies between the runs of a table
#: cell (planner seeds of one checkpoint, or training seeds); ``budget`` is the number of actions
#: per episode. Free-form extras (``checkpoint``, ``protocol``, ...) are allowed.
RUN_KEYS = (
    "method",
    "benchmark",
    "view",
    "pair_set",
    "pairs_sha256",
    "seed",
    "seed_kind",
    "budget",
)
SEED_KINDS = ("planner", "training")

PathLike = Union[str, Path]
Key = tuple[str, int]


# ----------------------------------------------------------------------------------- pairs files


@dataclass(frozen=True)
class Pair:
    """One evaluation pair: a start pose, a goal pose and the recorded approach to the start.

    Poses are ``(x, y, heading)``: world units and degrees counter-clockwise from +x.

    Attributes:
        idx: ``pair_idx``, the first column of the row (not the row number).
        start: pose the agent starts planning from.
        goal: goal pose; only its ``(x, y)`` is scored.
        history: actions that lead from ``spawn`` to ``start`` (empty when not recorded).
        spawn: origin of the recorded route, ``None`` when the row has no context columns.
        start_idx, goal_idx: steps of ``start`` and ``goal`` along the recorded route.
        source: name of the recorded route the pair was cut from.
    """

    idx: int
    start: tuple[float, float, float]
    goal: tuple[float, float, float]
    history: tuple[int, ...] = ()
    spawn: Optional[tuple[float, float, float]] = None
    start_idx: Optional[int] = None
    goal_idx: Optional[int] = None
    source: str = ""


def _data_rows(path: Path) -> list[tuple[int, list[str]]]:
    """``(line number, fields)`` of every data row of a pairs file."""
    rows = []
    for number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if line and not line.startswith("#"):
            rows.append((number, line.split()))
    return rows


def read_pairs(path: PathLike) -> list[Pair]:
    """Read a pairs file.

    Rows need the seven pose columns; the context columns (spawn pose, history actions) are read
    when the row has all fifteen.

    Raises:
        ValueError: on a row with fewer than 7 fields, a non-numeric field, or a ``pair_idx``
            that appears twice.
    """
    path = Path(path)
    pairs: list[Pair] = []
    seen: set[int] = set()
    for number, f in _data_rows(path):
        if len(f) < 7:
            raise ValueError(f"{path}:{number}: a pair row needs at least 7 fields, got {len(f)}")
        context = len(f) >= 15
        try:
            pair = Pair(
                idx=int(f[0]),
                start=(float(f[1]), float(f[2]), float(f[3])),
                goal=(float(f[4]), float(f[5]), float(f[6])),
                history=(
                    tuple(int(a) for a in f[13].split(",")) if context and f[13] != "-" else ()
                ),
                # The heading of the origin is reduced to [0, 360), the range the engine reports.
                spawn=(float(f[9]), float(f[10]), float(f[11]) % 360.0) if context else None,
                start_idx=int(f[7]) if context else None,
                goal_idx=int(f[8]) if context else None,
                source=f[14] if context else "",
            )
        except ValueError as error:
            raise ValueError(f"{path}:{number}: non-numeric pair row: {' '.join(f)!r}") from error
        if pair.idx in seen:
            raise ValueError(f"{path}:{number}: pair_idx {pair.idx} appears twice")
        seen.add(pair.idx)
        pairs.append(pair)
    return pairs


def pairs_sha256(path: PathLike) -> str:
    """Fingerprint of a pairs file, or of a pair-set directory.

    For a file: sha256 over its data rows only (comments and blank lines skipped, fields joined by
    one space, one ``\\n`` per row), so editing a header comment does not change it while any
    change to a pair does. For a directory: sha256 over one line ``<file name> <file fingerprint>``
    per ``*.txt`` file, in sorted name order.
    """
    path = Path(path)
    digest = hashlib.sha256()
    if path.is_dir():
        files = sorted(path.glob("*.txt"))
        if not files:
            raise FileNotFoundError(f"no pairs file (*.txt) in {path}")
        for file in files:
            digest.update(f"{file.name} {pairs_sha256(file)}\n".encode())
    else:
        for _, fields in _data_rows(path):
            digest.update((" ".join(fields) + "\n").encode())
    return digest.hexdigest()


# --------------------------------------------------------------------------------- run directory


@dataclass
class Episode:
    """One evaluated pair.

    Attributes:
        map: map, maze or house name.
        pair_idx: ``pair_idx`` of the pair in that map's pairs file.
        start: start pose ``(x, y, heading)`` of the pairs file.
        goal: goal ``(x, y)`` of the pairs file.
        geodesic: shortest-path length from ``start`` to ``goal`` (NaN when there is no path).
        positions: ``(T + 1, 2)`` float32; ``positions[0]`` is the pose planning starts from,
            ``positions[k]`` the pose after the ``k``-th executed action.
        headings: ``(T + 1,)`` float32 degrees, aligned with ``positions`` (used by figures only).
        actions: ``(T,)`` int64 executed actions.
        start_error: distance between ``positions[0]`` and ``start``; computed when not given.
    """

    map: str
    pair_idx: int
    start: tuple[float, float, float]
    goal: tuple[float, float]
    geodesic: float
    positions: np.ndarray
    headings: np.ndarray
    actions: np.ndarray
    start_error: Optional[float] = None

    def __post_init__(self) -> None:
        self.map = str(self.map)
        self.pair_idx = int(self.pair_idx)
        self.start = tuple(float(v) for v in self.start)
        self.goal = tuple(float(v) for v in self.goal[:2])
        self.geodesic = float(self.geodesic)
        self.positions = np.asarray(self.positions, dtype=np.float32)
        self.headings = np.asarray(self.headings, dtype=np.float32)
        actions = np.asarray(self.actions)
        where = f"episode {self.key}"
        if len(self.start) != 3 or len(self.goal) != 2:
            raise ValueError(f"{where}: start must be (x, y, heading) and goal (x, y)")
        if self.positions.ndim != 2 or self.positions.shape[1] != 2 or len(self.positions) == 0:
            raise ValueError(f"{where}: positions must be (T + 1, 2), got {self.positions.shape}")
        if self.headings.shape != (len(self.positions),):
            raise ValueError(f"{where}: headings must be (T + 1,), got {self.headings.shape}")
        if actions.shape != (len(self.positions) - 1,):
            raise ValueError(
                f"{where}: {len(self.positions)} positions need {len(self.positions) - 1} "
                f"actions, got shape {actions.shape}"
            )
        if not (np.isfinite(self.positions).all() and np.isfinite(self.headings).all()):
            raise ValueError(f"{where}: non-finite position or heading")
        if actions.size and not np.issubdtype(actions.dtype, np.integer):
            raise ValueError(f"{where}: actions must be integers, got dtype {actions.dtype}")
        self.actions = actions.astype(np.int64)
        if self.start_error is None:
            first = self.positions[0].astype(np.float64)
            self.start_error = math.hypot(first[0] - self.start[0], first[1] - self.start[1])
        self.start_error = float(self.start_error)

    @property
    def key(self) -> Key:
        """``(map, pair_idx)``: what identifies an episode inside a run."""
        return (self.map, self.pair_idx)

    def to_json(self) -> str:
        """The episode as one JSON line (no trailing newline)."""
        return json.dumps(
            {
                "map": self.map,
                "pair_idx": self.pair_idx,
                "start": list(self.start),
                "goal": list(self.goal),
                "geodesic": None if math.isnan(self.geodesic) else self.geodesic,
                "positions": [[_f32(x), _f32(y)] for x, y in self.positions.tolist()],
                "headings": [_f32(h) for h in self.headings.tolist()],
                "actions": self.actions.tolist(),
                "start_error": self.start_error,
            },
            separators=(",", ":"),
        )

    @classmethod
    def from_json(cls, line: str) -> "Episode":
        """Parse a line written by :meth:`to_json`."""
        data = json.loads(line)
        return cls(
            map=data["map"],
            pair_idx=data["pair_idx"],
            start=tuple(data["start"]),
            goal=tuple(data["goal"]),
            geodesic=math.nan if data["geodesic"] is None else data["geodesic"],
            positions=np.asarray(data["positions"], dtype=np.float32).reshape(-1, 2),
            headings=np.asarray(data["headings"], dtype=np.float32),
            actions=np.asarray(data["actions"], dtype=np.int64),
            start_error=data["start_error"],
        )


def _f32(value: float) -> float:
    """A float32 value as the python float with nine significant digits that round-trips it."""
    return float(f"{value:.9g}")


def _read_episodes(path: Path) -> tuple[list[Episode], int]:
    """Episodes of an ``episodes.jsonl`` and the byte length of its valid part.

    A last line that cannot be parsed is the trace of an interrupted write: it is skipped with a
    warning and left out of the valid length. Any other bad line, and a repeated key, raise.
    """
    episodes: list[Episode] = []
    keys: set[Key] = set()
    valid_bytes = 0
    if not path.is_file():
        return episodes, valid_bytes
    lines = path.read_bytes().splitlines(keepends=True)
    for number, raw in enumerate(lines, start=1):
        if raw.strip():
            try:
                episode = Episode.from_json(raw.decode())
            except (ValueError, KeyError, TypeError) as error:
                if number == len(lines):
                    log.warning("%s: line %d is incomplete; it is ignored", path, number)
                    break
                raise ValueError(f"{path}:{number}: not a valid episode ({error})") from error
            if episode.key in keys:
                raise ValueError(f"{path}:{number}: episode {episode.key} appears twice")
            keys.add(episode.key)
            episodes.append(episode)
        valid_bytes += len(raw)
    return episodes, valid_bytes


def _check_meta(meta: Mapping[str, Any], where: str) -> dict[str, Any]:
    """Validate the content of a ``run.json`` and return it as plain JSON types."""
    meta = json.loads(json.dumps(dict(meta)))
    if meta.setdefault("schema", SCHEMA) != SCHEMA:
        raise ValueError(f"{where}: schema {meta['schema']!r} is not supported (expected {SCHEMA})")
    missing = [key for key in RUN_KEYS if key not in meta]
    if missing:
        raise ValueError(f"{where}: run description lacks {missing}; required keys: {RUN_KEYS}")
    if meta["seed_kind"] not in SEED_KINDS:
        raise ValueError(
            f"{where}: seed_kind must be one of {SEED_KINDS}, got {meta['seed_kind']!r}"
        )
    return meta


class RunWriter:
    """Appends episodes to a run directory. Build it with :func:`open_run`.

    Attributes:
        run_dir: the run directory.
        meta: content of ``run.json``.
        done: keys ``(map, pair_idx)`` already in the run; a resumed runner skips them.
    """

    def __init__(self, run_dir: Path, meta: dict[str, Any], done: set[Key]) -> None:
        self.run_dir = run_dir
        self.meta = meta
        self.done = done
        self._file = open(run_dir / EPISODES_FILE, "ab")

    def __contains__(self, key: Key) -> bool:
        return key in self.done

    def append(self, episode: Episode) -> None:
        """Write one episode; the whole line has been handed to the OS on return."""
        if episode.key in self.done:
            raise ValueError(f"episode {episode.key} is already in {self.run_dir}")
        self._file.write((episode.to_json() + "\n").encode())
        self._file.flush()  # a buffered flush writes every byte or raises (a raw write may not)
        self.done.add(episode.key)

    def close(self) -> None:
        self._file.close()

    def __enter__(self) -> "RunWriter":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def open_run(out_dir: PathLike, meta: Mapping[str, Any]) -> RunWriter:
    """Create a run directory, or reopen it to resume the run.

    Args:
        out_dir: the run directory.
        meta: content of ``run.json``: plain JSON types holding at least :data:`RUN_KEYS`.

    Returns:
        A :class:`RunWriter` whose ``done`` lists the episodes already present.

    Raises:
        ValueError: when the directory holds a ``run.json`` that differs from ``meta`` (another
            checkpoint, seed, pair set, ...): results of two runs are never mixed.
    """
    run_dir = Path(out_dir)
    meta = _check_meta(meta, str(run_dir))
    run_file = run_dir / RUN_FILE
    if run_file.is_file():
        existing = json.loads(run_file.read_text())
        if existing != meta:
            differing = sorted(
                key for key in set(existing) | set(meta) if existing.get(key) != meta.get(key)
            )
            raise ValueError(
                f"{run_dir} holds another run: its {RUN_FILE} differs on {differing}. "
                "Use a new output directory."
            )
    else:
        run_dir.mkdir(parents=True, exist_ok=True)
        run_file.write_text(json.dumps(meta, indent=2) + "\n")
    episodes_file = run_dir / EPISODES_FILE
    episodes, valid_bytes = _read_episodes(episodes_file)
    if episodes_file.is_file():
        content = episodes_file.read_bytes()
        if len(content) > valid_bytes:
            content = content[:valid_bytes]
            episodes_file.write_bytes(content)
        if content and not content.endswith(b"\n"):
            with open(episodes_file, "ab") as file:
                file.write(b"\n")
    return RunWriter(run_dir, meta, {episode.key for episode in episodes})


def read_run(run_dir: PathLike) -> tuple[dict[str, Any], list[Episode]]:
    """Read a run directory.

    Returns:
        ``(meta, episodes)``: the content of ``run.json`` and the episodes in file order.

    Raises:
        FileNotFoundError: when ``run.json`` is missing.
        ValueError: on an invalid episode line or a key that appears twice.
    """
    run_dir = Path(run_dir)
    run_file = run_dir / RUN_FILE
    if not run_file.is_file():
        raise FileNotFoundError(f"{run_dir} is not a run directory (no {RUN_FILE})")
    meta = _check_meta(json.loads(run_file.read_text()), str(run_file))
    episodes, _ = _read_episodes(run_dir / EPISODES_FILE)
    return meta, episodes


# -------------------------------------------------------------------------------- geodesic table


def mask_fingerprint(mask: WalkableMask) -> str:
    """Short hash of a mask's cells and transform: a geodesic is valid for that mask only."""
    digest = hashlib.sha1()
    digest.update(np.ascontiguousarray(mask.mask, dtype=bool).tobytes())
    shape = tuple(int(n) for n in mask.mask.shape)
    transform = (shape, float(mask.xmin), float(mask.ymin), float(mask.ppu), *shape)
    digest.update(repr(transform).encode())
    return digest.hexdigest()[:16]


def geodesic_key(pair_set: str, map_name: str, pair_idx: int) -> str:
    """Key of a pair in the geodesic table: ``<pair set>/<map>/<pair_idx>``."""
    return f"{pair_set}/{map_name}/{int(pair_idx)}"


def write_geodesic_table(path: PathLike, entries: Mapping[str, Mapping[str, Any]]) -> None:
    """Write a geodesic table.

    Args:
        path: the ``geodesics.json`` to write.
        entries: :func:`geodesic_key` -> ``{"start": [x, y], "goal": [x, y], "geodesic": length,
            "mask_sha1": fingerprint}``. Floats are written with ``repr`` (exact round trip); a
            NaN length (no path) is written ``null``.
    """
    lines = []
    for key, entry in entries.items():
        length = float(entry["geodesic"])
        record = {
            "start": [float(v) for v in entry["start"]],
            "goal": [float(v) for v in entry["goal"]],
            "geodesic": None if math.isnan(length) else length,
            "mask_sha1": str(entry["mask_sha1"]),
        }
        lines.append(f"  {json.dumps(key)}: {json.dumps(record)}")
    text = '{\n "schema": %d,\n "geodesics": {\n%s\n }\n}\n' % (SCHEMA, ",\n".join(lines))
    Path(path).write_text(text)


def read_geodesic_table(path: PathLike) -> dict[str, dict[str, Any]]:
    """Read a geodesic table written by :func:`write_geodesic_table` (``null`` lengths as NaN)."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"no geodesic table at {path}")
    data = json.loads(path.read_text())
    if data["schema"] != SCHEMA:
        raise ValueError(f"{path}: schema {data['schema']!r} is not supported (expected {SCHEMA})")
    entries = data["geodesics"]
    for entry in entries.values():
        if entry["geodesic"] is None:
            entry["geodesic"] = math.nan
    return entries


def geodesic_entries(benchmark_dir: PathLike, pair_set: str) -> dict[Key, dict[str, Any]]:
    """The entries of a pair set in a benchmark's ``geodesics.json``.

    Args:
        benchmark_dir: a benchmark folder (``benchmark/padoom``) holding ``geodesics.json``.
        pair_set: name of the pair set (``seen_hard``, ...).

    Returns:
        ``(map, pair_idx)`` -> ``{"start", "goal", "geodesic", "mask_sha1"}`` (a NaN length when
        the pair has no path).
    """
    table = read_geodesic_table(Path(benchmark_dir) / GEODESICS_FILE)
    entries: dict[Key, dict[str, Any]] = {}
    for key, entry in table.items():
        key_set, map_name, pair_idx = key.rsplit("/", 2)
        if key_set == pair_set:
            entries[(map_name, int(pair_idx))] = entry
    if not entries:
        raise KeyError(f"{benchmark_dir}/{GEODESICS_FILE} has no pair of the set {pair_set!r}")
    return entries


def load_geodesics(benchmark_dir: PathLike, pair_set: str) -> dict[Key, float]:
    """Shortest-path length of every pair of a pair set: ``(map, pair_idx)`` -> world units."""
    entries = geodesic_entries(benchmark_dir, pair_set)
    return {key: float(entry["geodesic"]) for key, entry in entries.items()}


def entry_matches(
    entry: Mapping[str, Any],
    start: Sequence[float],
    goal: Sequence[float],
    mask_sha1: Optional[str] = None,
) -> bool:
    """A geodesic table entry describes this pair: same start and goal (within 1e-3 units) and,
    when given, the same mask (:func:`mask_fingerprint`)."""
    same_pair = all(
        math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1])) <= 1e-3
        for a, b in ((entry["start"], start), (entry["goal"], goal))
    )
    return same_pair and (mask_sha1 is None or entry["mask_sha1"] == mask_sha1)

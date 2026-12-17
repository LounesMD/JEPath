"""The shipped PADoom pair sets, their certificates and the geodesic table."""

from __future__ import annotations

import csv
import hashlib
import math
import re
from pathlib import Path

import pytest

from jepath.envs.masks import load_mask
from jepath.metrics import geodesic
from jepath.planning.results import (
    geodesic_key,
    load_geodesics,
    mask_fingerprint,
    read_geodesic_table,
    read_pairs,
)

BENCH = Path(__file__).resolve().parents[1] / "benchmark" / "padoom"
PAIRS = BENCH / "pairs"

#: pair set -> (maps, rows, sha256[:16] of the concatenated data rows of its files in name order)
SETS = {
    "seen_normal": ([f"MAP{i:03d}" for i in range(1, 51)], 499, "72df4b36d3cf2d5a"),
    "seen_hard": ([f"MAP{i:03d}" for i in range(1, 51) if i != 21], 490, "aa1a34b13d1b5e5c"),
    "unseen_normal": ([f"MAP{i:03d}" for i in range(51, 101)], 500, "7c7227b22633e3b3"),
    "unseen_hard": ([f"MAP{i:03d}" for i in range(51, 101)], 500, "5a4e3651e564e829"),
}
#: An absolute file-system path, which a shipped header must not carry.
ABSOLUTE_PATH = re.compile(r"(?:^|[\s='\"(])(?:/|~/)[A-Za-z0-9_.-]+/")
#: A map named in a header (``mask=``, ``map=``): it must be the file's own map.
NAMED_MAP = re.compile(r"\b(?:mask|map)=([^\s;,]+)")


def data_lines(path: Path) -> list[str]:
    return [line for line in path.open() if line.strip() and not line.startswith("#")]


@pytest.mark.parametrize("pair_set", SETS)
def test_files_rows_and_row_hash(pair_set: str) -> None:
    maps, n_rows, prefix = SETS[pair_set]
    files = sorted((PAIRS / pair_set).glob("*.txt"))
    assert [f.stem for f in files] == maps
    lines = [line for path in files for line in data_lines(path)]
    assert len(lines) == n_rows
    assert hashlib.sha256("".join(lines).encode()).hexdigest()[:16] == prefix


@pytest.mark.parametrize("pair_set", SETS)
def test_row_contents(pair_set: str) -> None:
    for path in sorted((PAIRS / pair_set).glob("*.txt")):
        pairs = read_pairs(path)
        assert len(pairs) == (9 if (pair_set, path.stem) == ("seen_normal", "MAP037") else 10)
        for row_number, (pair, line) in enumerate(zip(pairs, data_lines(path))):
            assert len(line.split()) == 15
            assert pair.idx == row_number  # no file of the paper sets skips an id
            assert pair.goal_idx - pair.start_idx == 10
            assert len(pair.history) == pair.start_idx and line.split()[12] == "0"
            assert pair.spawn is not None and math.dist(pair.start[:2], pair.goal[:2]) >= 150


@pytest.mark.parametrize("pair_set", ["seen_hard", "unseen_hard"])
def test_certificates(pair_set: str) -> None:
    for path in sorted((PAIRS / pair_set).glob("*.txt")):
        ids = [pair.idx for pair in read_pairs(path)]
        for kind, prefix in (("random", "rand"), ("heuristic", "heur")):
            with open(path.with_name(f"{path.stem}.{kind}.tsv"), newline="") as file:
                rows = list(csv.DictReader(file, delimiter="\t"))
            assert [int(r["pair_idx"]) for r in rows] == ids
            for row in rows:
                assert float(row[f"{prefix}_min_dist"]) >= 50.0  # never reached at radius 50
                assert 0 <= int(row[f"{prefix}_min_dist_step"]) <= 60
    for pair_set_normal in ("seen_normal", "unseen_normal"):
        assert not list((PAIRS / pair_set_normal).glob("*.tsv"))


def test_checksums_and_scrubbed_text() -> None:
    listed = {}
    for line in (PAIRS / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ")
        listed[name] = digest
    shipped = {
        p.relative_to(PAIRS).as_posix(): p for p in PAIRS.rglob("*") if p.suffix in {".txt", ".tsv"}
    }
    assert set(listed) == set(shipped) and len(listed) == 199 + 2 * 99
    for name, path in shipped.items():
        assert hashlib.sha256(path.read_bytes()).hexdigest() == listed[name], name
        text = path.read_bytes().decode("ascii")
        assert not ABSOLUTE_PATH.search(text), name
        assert set(NAMED_MAP.findall(text)) <= {path.name.split(".")[0]}, name


def test_unseen_normal_and_unseen_hard_share_keys_not_goals() -> None:
    normal = read_pairs(PAIRS / "unseen_normal" / "MAP051.txt")[0]
    hard = read_pairs(PAIRS / "unseen_hard" / "MAP051.txt")[0]
    assert normal.idx == hard.idx == 0
    assert math.dist(normal.goal[:2], hard.goal[:2]) > 500


def test_geodesic_table_covers_every_pair() -> None:
    table = read_geodesic_table(BENCH / "geodesics.json")
    assert len(table) == 1989
    fingerprints: dict[str, str] = {}
    for pair_set in SETS:
        lengths = load_geodesics(BENCH, pair_set)
        for path in sorted((PAIRS / pair_set).glob("*.txt")):
            if path.stem not in fingerprints:
                mask = load_mask(BENCH / "masks" / f"{path.stem}.npz")
                fingerprints[path.stem] = mask_fingerprint(mask)
            for pair in read_pairs(path):
                entry = table[geodesic_key(pair_set, path.stem, pair.idx)]
                assert entry["start"] == list(pair.start[:2])
                assert entry["goal"] == list(pair.goal[:2])
                assert entry["mask_sha1"] == fingerprints[path.stem]
                assert lengths[(path.stem, pair.idx)] == entry["geodesic"]
                assert 167.0 < entry["geodesic"] < 715.0  # finite: every pair is connected


def test_geodesics_recompute_exactly() -> None:
    table = read_geodesic_table(BENCH / "geodesics.json")
    assert table["seen_normal/MAP001/0"]["geodesic"] == 197.872350045119
    assert table["seen_normal/MAP001/1"]["geodesic"] == 231.11311097227357
    for pair_set in SETS:  # one map per set (the full table: scripts/compute_geodesics.py --check)
        path = sorted((PAIRS / pair_set).glob("*.txt"))[-1]
        mask = load_mask(BENCH / "masks" / f"{path.stem}.npz")
        for pair in read_pairs(path):
            length = geodesic(mask, pair.start[:2], pair.goal[:2])
            assert length == table[geodesic_key(pair_set, path.stem, pair.idx)]["geodesic"]

"""The benchmark archives (``scripts/benchmark_files.py``): shipped state and pack / unpack."""

from __future__ import annotations

import hashlib
import importlib.util
import shutil
import tarfile
from pathlib import Path

import pytest

from jepath.benchmark import UNPACK_COMMAND, Benchmark, packed_folders

REPO = Path(__file__).resolve().parents[1]
BENCHMARK_DIR = REPO / "benchmark"


def _tool():
    spec = importlib.util.spec_from_file_location(
        "benchmark_files", REPO / "scripts" / "benchmark_files.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


tool = _tool()


def test_shipped_files_match_the_member_list() -> None:
    """Every listed file is on disk with its digest, and no file of an archived folder is unlisted.

    A failure here after editing a benchmark file means: run ``scripts/benchmark_files.py pack``.
    """
    assert tool.check(BENCHMARK_DIR) == 0
    for name in ("padoom", "dmlab", "procthor"):
        assert packed_folders(BENCHMARK_DIR / name) == []


def test_shipped_archives_hold_exactly_the_listed_files() -> None:
    members = tool.read_members(BENCHMARK_DIR)
    seen = {}
    for archive in sorted((BENCHMARK_DIR / tool.ARCHIVE_DIR).glob("*.tar.gz")):
        with tarfile.open(archive, "r:gz") as tar:
            for member in tar.getmembers():
                assert member.isfile() and tool.archive_name(member.name) == archive.name
                seen[member.name] = hashlib.sha256(tar.extractfile(member).read()).hexdigest()
    assert seen == members


def _toy(root: Path) -> Path:
    """A benchmark folder with one archived file per kind and one plain file."""
    bench = root / "benchmark"
    files = {
        "toy/benchmark.yaml": "name: toy\n",
        "toy/maps/A.cfg": "map A\n",
        "toy/masks/A.npz": "mask A\n",
        "toy/pairs/easy/A.txt": "pairs A\n",
        "toy/pairs/hard/A.txt": "hard pairs A\n",
        "toy/notes/kept.txt": "not archived\n",
    }
    for rel, text in files.items():
        path = bench / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return bench


def _archives(bench: Path) -> dict[str, bytes]:
    return {a.name: a.read_bytes() for a in sorted((bench / tool.ARCHIVE_DIR).glob("*"))}


def test_pack_then_unpack_restores_the_files(tmp_path: Path) -> None:
    bench = _toy(tmp_path)
    assert tool.pack(bench) == 0
    packed = _archives(bench)
    assert sorted(packed) == ["toy_maps.tar.gz", "toy_masks.tar.gz", "toy_pairs.tar.gz"]
    assert sorted(tool.read_members(bench)) == [
        "toy/maps/A.cfg",
        "toy/masks/A.npz",
        "toy/pairs/easy/A.txt",
        "toy/pairs/hard/A.txt",
    ]

    before = {rel: (bench / rel).read_bytes() for rel in tool.read_members(bench)}
    for folder in ("maps", "masks", "pairs"):
        shutil.rmtree(bench / "toy" / folder)
    assert packed_folders(bench / "toy") == ["maps", "masks", "pairs"]
    with pytest.raises(FileNotFoundError) as error:
        Benchmark.load(str(bench / "toy"))
    assert UNPACK_COMMAND in str(error.value)

    assert tool.unpack(bench) == 0
    assert {rel: (bench / rel).read_bytes() for rel in before} == before
    assert Benchmark.load(str(bench / "toy")).name == "toy"
    assert (bench / "toy" / "notes" / "kept.txt").read_text() == "not archived\n"

    assert tool.pack(bench) == 0
    assert _archives(bench) == packed  # byte-deterministic: nothing to commit


def test_unpack_keeps_a_local_edit_unless_forced(tmp_path: Path) -> None:
    bench = _toy(tmp_path)
    tool.pack(bench)
    edited = bench / "toy" / "pairs" / "easy" / "A.txt"
    edited.write_text("my edit\n")
    with pytest.raises(SystemExit):
        tool.unpack(bench)
    assert edited.read_text() == "my edit\n"
    assert tool.check(bench) == 1
    assert tool.unpack(bench, force=True) == 0
    assert edited.read_text() == "pairs A\n"


def test_check_reports_a_file_that_was_never_packed(tmp_path: Path) -> None:
    bench = _toy(tmp_path)
    tool.pack(bench)
    assert tool.check(bench) == 0
    (bench / "toy" / "pairs" / "easy" / "B.txt").write_text("pairs B\n")
    assert tool.check(bench) == 1
    tool.pack(bench)
    assert tool.check(bench) == 0
    assert "toy/pairs/easy/B.txt" in tool.read_members(bench)


def test_pack_drops_an_archive_whose_folder_is_gone(tmp_path: Path) -> None:
    bench = _toy(tmp_path)
    tool.pack(bench)
    shutil.rmtree(bench / "toy" / "masks")
    tool.pack(bench)
    assert sorted(_archives(bench)) == ["toy_maps.tar.gz", "toy_pairs.tar.gz"]
    assert tool.check(bench) == 0

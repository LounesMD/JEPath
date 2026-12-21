"""scripts/download.py and scripts/pack_datasets.py: the release listing, and a pack -> download
round trip of the PADoom sample through a local source folder (no network)."""

from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "tests" / "data" / "padoom_sample"
FOLDERS = ("perspective_train", "perspective_test", "bev_train", "bev_test")


def load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


download = load("download")
pack_datasets = load("pack_datasets")


def test_listing_has_every_checkpoint_of_the_readme():
    assets = download.read_assets()
    rows = [
        [cell.strip(" `") for cell in line.split("|")[1:-1]]
        for line in (ROOT / "checkpoints" / "README.md").read_text().splitlines()
        if line.startswith("| `")
    ]
    files = {row[0] for row in rows}
    assert files == {name for name in assets if name.endswith(".pt")}
    for name, asset in assets.items():
        assert len(asset.sha256) == 64 and asset.size > 0, name
        if not name.endswith(".pt"):  # a dataset shard: <dataset>-<view>_<split>-<k>.tar
            dataset, folder, _ = name[: -len(".tar")].split("-")
            assert dataset in download.DATASETS and folder in FOLDERS and asset.episodes > 0
            assert asset.size < 2 * 1024**3  # GitHub's limit per release file


def test_local_checkpoints_match_the_listing():
    present = [a for a in download.read_assets().values() if (ROOT / "checkpoints" / a.name).is_file()]
    if not present:
        pytest.skip("no checkpoint downloaded")
    smallest = min(present, key=lambda a: a.size)
    path = ROOT / "checkpoints" / smallest.name
    assert path.stat().st_size == smallest.size
    assert hashlib.sha256(path.read_bytes()).hexdigest() == smallest.sha256


def test_pack_then_download_round_trip(tmp_path, monkeypatch, capsys):
    shards = tmp_path / "shards"
    # small shards, so that a folder is cut in several
    pack_datasets.main(
        ["--dataset", "padoom", "--root", str(SAMPLE), "--out", str(shards), "--shard-bytes", "1500000"]
    )
    listing = (shards / "padoom.assets.tsv").read_text()
    assert len(listing.splitlines()) > len(FOLDERS)
    first = {p.name: p.read_bytes() for p in shards.glob("*.tar")}
    pack_datasets.main(
        ["--dataset", "padoom", "--root", str(SAMPLE), "--out", str(shards), "--shard-bytes", "1500000"]
    )
    assert first == {p.name: p.read_bytes() for p in shards.glob("*.tar")}  # deterministic

    assets = tmp_path / "release_assets.tsv"
    assets.write_text("# test listing\n" + listing)
    monkeypatch.setattr(download, "ASSETS", assets)
    out = tmp_path / "PADoom"
    args = ["--source", str(shards), "dataset", "padoom", "--root", str(out)]
    assert download.main(args) == 0
    for folder in FOLDERS:
        want = sorted(p.name for p in (SAMPLE / folder).iterdir())
        assert sorted(p.name for p in (out / folder).iterdir()) == want
        for name in want:
            assert (out / folder / name).read_bytes() == (SAMPLE / folder / name).read_bytes()
    assert not list((out / ".download").glob("*.tar"))  # shards deleted after extraction
    capsys.readouterr()
    assert download.main(args) == 0  # a second run skips every shard
    assert "extracted already" in capsys.readouterr().out


def test_extract_refuses_a_member_outside_its_folder(tmp_path):
    import io
    import tarfile

    shard = tmp_path / "padoom-bev_test-01.tar"
    with tarfile.open(shard, "w") as tar:
        info = tarfile.TarInfo("../evil.mp4")
        info.size = 1
        tar.addfile(info, io.BytesIO(b"x"))
    with pytest.raises(SystemExit, match="unexpected member"):
        download.extract(shard, tmp_path / "root", "bev_test", 1)
    assert not (tmp_path / "evil.mp4").exists()

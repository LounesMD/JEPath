"""Download the released checkpoints and datasets from the GitHub release of this repository.

    python scripts/download.py checkpoints                        # the 20 .pt files -> checkpoints/
    python scripts/download.py checkpoints jepath_pdoom           # one file
    python scripts/download.py dataset padoom --root /data/PADoom # 22.5 GB first person + 0.93 GB top-down
    python scripts/download.py dataset padoom --root /data/PADoom --views perspective --splits test
    python scripts/download.py list                               # every file, its size

Every release file is listed in ``scripts/release_assets.tsv`` with its size and SHA-256: a
download is verified before it is used, and resumes where it stopped when the command is run again.
A dataset arrives as tar shards of at most 1.9 GB (``<dataset>-<view>_<split>-<k>.tar``); each is
downloaded into ``<root>/.download/``, verified, extracted into ``<root>`` (its members are
``<view>_<split>/<stem>.mp4`` and ``.parquet``), then deleted (``--keep-archives`` keeps it). A
shard already extracted is skipped. Afterwards run, once per dataset folder:

    python scripts/compute_stats.py --root /data/PADoom --view perspective

``--source <folder or URL>`` reads the files from a mirror or a local folder instead of the
release. This script needs the Python standard library only.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import tarfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import NamedTuple, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
RELEASE_URL = "https://github.com/LounesMD/JEPath/releases/download/v1.0"
ASSETS = Path(__file__).resolve().parent / "release_assets.tsv"
DATASETS = ("padoom", "dmlab", "procthor")
VIEWS = ("perspective", "bev")
SPLITS = ("train", "test")
CHUNK = 1 << 20


class Asset(NamedTuple):
    name: str
    size: int
    sha256: str
    episodes: int  # 0 for a checkpoint


def read_assets(path: Optional[Path] = None) -> dict[str, Asset]:
    """``scripts/release_assets.tsv`` (or ``path``): every release file by name."""
    assets = {}
    for line in (path or ASSETS).read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            name, size, digest, episodes = line.split("\t")
            assets[name] = Asset(name, int(size), digest, int(episodes))
    return assets


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(asset: Asset, dest: Path, source: str, retries: int = 5) -> None:
    """Make ``dest`` the verified file ``asset``: copy it, or download it with resume."""
    if dest.is_file() and dest.stat().st_size == asset.size and sha256(dest) == asset.sha256:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_name(dest.name + ".part")
    local = Path(source) / asset.name
    if "://" not in source:
        if not local.is_file():
            raise SystemExit(f"{local}: not found")
        shutil.copyfile(local, partial)
    else:
        url = f"{source.rstrip('/')}/{asset.name}"
        for attempt in range(1, retries + 1):
            have = partial.stat().st_size if partial.is_file() else 0
            if have > asset.size:
                partial.unlink()
                have = 0
            if have == asset.size:
                break
            request = urllib.request.Request(url, headers={"User-Agent": "jepath-download"})
            if have:
                request.add_header("Range", f"bytes={have}-")
            try:
                with urllib.request.urlopen(request, timeout=60) as response:
                    if have and response.status != 206:  # the server ignored the range
                        have = 0
                    with open(partial, "ab" if have else "wb") as f:
                        done, last = have, 0.0
                        for chunk in iter(lambda: response.read(CHUNK), b""):
                            f.write(chunk)
                            done += len(chunk)
                            if time.monotonic() - last > 5:
                                last = time.monotonic()
                                print(f"  {asset.name}: {done / 1e6:,.0f} / {asset.size / 1e6:,.0f} MB",
                                      flush=True)
                break
            except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
                if attempt == retries:
                    raise SystemExit(f"{url}: {error}")
                print(f"  {asset.name}: {error}; retrying ({attempt}/{retries})", flush=True)
                time.sleep(5 * attempt)
    if partial.stat().st_size != asset.size or sha256(partial) != asset.sha256:
        partial.unlink()
        raise SystemExit(f"{asset.name}: size or SHA-256 differs from {ASSETS.name}; run again")
    partial.replace(dest)


def extract(shard: Path, root: Path, folder: str, expected: int) -> None:
    """Extract a dataset shard into ``root``; it may only hold ``<folder>/<stem>.{mp4,parquet}``."""
    count = 0
    with tarfile.open(shard, "r:") as tar:
        for member in tar:
            parts = member.name.split("/")
            ok = (
                member.isfile()
                and len(parts) == 2
                and parts[0] == folder
                and parts[1].endswith((".mp4", ".parquet"))
                and not parts[1].startswith(".")
            )
            if not ok:
                raise SystemExit(f"{shard.name}: unexpected member {member.name}")
            dest = root / folder / parts[1]
            dest.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(member) as src, open(dest, "wb") as out:
                shutil.copyfileobj(src, out, CHUNK)
            count += 1
    if count != 2 * expected:
        raise SystemExit(f"{shard.name}: {count} files, expected {2 * expected}")


def download_checkpoints(names: Sequence[str], out: Path, source: str) -> int:
    assets = {a.name: a for a in read_assets().values() if a.name.endswith(".pt")}
    wanted = [n if n.endswith(".pt") else f"{n}.pt" for n in names] or sorted(assets)
    unknown = [n for n in wanted if n not in assets]
    if unknown:
        raise SystemExit(f"unknown checkpoint(s) {unknown}; `list` shows them")
    for name in wanted:
        print(f"{name} ({assets[name].size / 1e6:.1f} MB)", flush=True)
        fetch(assets[name], out / name, source)
    print(f"{len(wanted)} checkpoint(s) verified in {out}")
    return 0


def download_dataset(
    dataset: str,
    root: Path,
    views: Sequence[str],
    splits: Sequence[str],
    source: str,
    keep: bool,
) -> int:
    folders = [f"{view}_{split}" for view in views for split in splits]
    shards = [
        a
        for a in read_assets().values()
        if a.episodes and a.name.split("-")[0] == dataset and a.name.split("-")[1] in folders
    ]
    if not shards:
        raise SystemExit(f"no shard of {dataset} {folders} in {ASSETS.name}")
    total = sum(a.size for a in shards)
    print(f"{dataset}: {len(shards)} shards, {total / 1e9:.2f} GB into {root}", flush=True)
    work = root / ".download"
    for asset in sorted(shards, key=lambda a: a.name):
        folder = asset.name.split("-")[1]
        marker = work / f"{asset.name}.extracted"
        if marker.is_file() and marker.read_text().strip() == asset.sha256:
            print(f"{asset.name}: extracted already", flush=True)
            continue
        print(f"{asset.name} ({asset.size / 1e9:.2f} GB, {asset.episodes} episodes)", flush=True)
        shard = work / asset.name
        fetch(asset, shard, source)
        extract(shard, root, folder, asset.episodes)
        marker.write_text(asset.sha256 + "\n")
        if not keep:
            shard.unlink()
    for folder in folders:
        expected = sum(a.episodes for a in shards if a.name.split("-")[1] == folder)
        found = len(list((root / folder).glob("*.parquet")))
        state = "ok" if found == expected else "MISSING EPISODES"
        print(f"{root / folder}: {found} / {expected} episodes {state}")
        if found != expected:
            return 1
    print(f"next: python scripts/compute_stats.py --root {root} --view perspective")
    return 0


def list_assets() -> int:
    for asset in sorted(read_assets().values(), key=lambda a: a.name):
        what = f"{asset.episodes} episodes" if asset.episodes else "checkpoint"
        print(f"{asset.name:42s} {asset.size / 1e9:7.2f} GB  {what}")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--source", default=RELEASE_URL, help="release URL, mirror or folder")
    commands = parser.add_subparsers(dest="command", required=True)
    ckpt = commands.add_parser("checkpoints", help="download checkpoints into checkpoints/")
    ckpt.add_argument("names", nargs="*", help="e.g. jepath_pdoom (default: all 20)")
    ckpt.add_argument("--out", type=Path, default=REPO_ROOT / "checkpoints")
    data = commands.add_parser("dataset", help="download and extract a dataset")
    data.add_argument("dataset", choices=DATASETS)
    data.add_argument("--root", type=Path, required=True, help="dataset folder to fill")
    data.add_argument("--views", nargs="+", choices=VIEWS, default=list(VIEWS))
    data.add_argument("--splits", nargs="+", choices=SPLITS, default=list(SPLITS))
    data.add_argument("--keep-archives", action="store_true", help="keep the shards")
    commands.add_parser("list", help="list the release files")
    args = parser.parse_args(argv)
    if args.command == "checkpoints":
        return download_checkpoints(args.names, args.out, args.source)
    if args.command == "dataset":
        return download_dataset(
            args.dataset, args.root, args.views, args.splits, args.source, args.keep_archives
        )
    return list_assets()


if __name__ == "__main__":
    sys.exit(main())

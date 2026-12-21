"""Pack a dataset folder into the tar shards of the GitHub release (maintainers only).

    python scripts/pack_datasets.py --dataset padoom --root /data/PADoom --out release_assets/

GitHub refuses release files over 2 GiB, so each ``<view>_<split>/`` folder of a dataset
(``perspective_train``, ``perspective_test``, ``bev_train``, ``bev_test``) is cut into shards
``<dataset>-<view>_<split>-<k>.tar`` of at most ``--shard-bytes`` bytes. A shard holds whole
episodes (``<stem>.mp4`` and ``<stem>.parquet``), stems in sorted order, members named
``<view>_<split>/<stem>.<ext>`` so that extracting a shard into the dataset folder puts every file
in place. The shards are plain tar (the videos are H.264 already) and byte-deterministic: sorted
members, no timestamp, no owner.

Only ``.mp4`` and ``.parquet`` files are packed (a cached index or a log beside them is not), and
every stem must have both. ``stats.json`` is not shipped: ``scripts/compute_stats.py`` writes it.

The script writes ``<out>/<dataset>.assets.tsv``: one row per shard (name, size, sha256, number of
episodes). Append those rows to ``scripts/release_assets.tsv`` and upload the shards to the release
that ``scripts/download.py`` reads from.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import tarfile
from pathlib import Path
from typing import Optional, Sequence

FOLDERS = ("perspective_train", "perspective_test", "bev_train", "bev_test")
SHARD_BYTES = 1_900_000_000  # under GitHub's 2 GiB limit per release file, tar headers included


class _HashingWriter:
    """A write-only file that hashes what it writes (tarfile needs ``write`` and ``tell``)."""

    def __init__(self, path: Path):
        self._file = open(path, "wb")
        self.digest = hashlib.sha256()
        self.size = 0

    def write(self, data: bytes) -> int:
        self._file.write(data)
        self.digest.update(data)
        self.size += len(data)
        return len(data)

    def tell(self) -> int:
        return self.size

    def close(self) -> None:
        self._file.close()


def episodes(folder: Path) -> list[str]:
    """Stems of a ``<view>_<split>/`` folder; each must have its ``.mp4`` and its ``.parquet``."""
    mp4 = {p.stem for p in folder.glob("*.mp4")}
    parquet = {p.stem for p in folder.glob("*.parquet")}
    if mp4 != parquet:
        odd = sorted(mp4 ^ parquet)[:5]
        raise SystemExit(f"{folder}: {len(mp4 ^ parquet)} stems lack a video or a table, e.g. {odd}")
    return sorted(mp4)


def plan_shards(folder: Path, stems: Sequence[str], shard_bytes: int) -> list[list[str]]:
    """Cut the sorted stems into consecutive groups of at most ``shard_bytes`` (with headers)."""
    shards: list[list[str]] = [[]]
    used = 1024  # end-of-archive blocks
    for stem in stems:
        size = 0
        for ext in (".mp4", ".parquet"):
            size += 1536 + -(-(folder / f"{stem}{ext}").stat().st_size // 512) * 512
        if size + 1024 > shard_bytes:
            raise SystemExit(f"{folder}/{stem}: one episode is larger than a shard")
        if used + size > shard_bytes and shards[-1]:
            shards.append([])
            used = 1024
        shards[-1].append(stem)
        used += size
    return shards


def write_shard(path: Path, root: Path, folder: str, stems: Sequence[str]) -> tuple[int, str]:
    out = _HashingWriter(path)
    try:
        with tarfile.open(fileobj=out, mode="w", format=tarfile.PAX_FORMAT) as tar:
            for stem in stems:
                for ext in (".mp4", ".parquet"):
                    src = root / folder / f"{stem}{ext}"
                    info = tarfile.TarInfo(f"{folder}/{stem}{ext}")
                    info.size, info.mtime, info.mode = src.stat().st_size, 0, 0o644
                    info.uid = info.gid = 0
                    info.uname = info.gname = ""
                    with open(src, "rb") as f:
                        tar.addfile(info, f)
    finally:
        out.close()
    return out.size, out.digest.hexdigest()


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dataset", required=True, help="asset prefix: padoom, dmlab, procthor")
    parser.add_argument("--root", type=Path, required=True, help="dataset folder")
    parser.add_argument("--out", type=Path, required=True, help="folder for the shards")
    parser.add_argument("--folders", nargs="+", default=list(FOLDERS), choices=FOLDERS)
    parser.add_argument("--shard-bytes", type=int, default=SHARD_BYTES)
    args = parser.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for folder in args.folders:
        stems = episodes(args.root / folder)
        if not stems:
            raise SystemExit(f"no episode in {args.root / folder}")
        shards = plan_shards(args.root / folder, stems, args.shard_bytes)
        for k, group in enumerate(shards, 1):
            name = f"{args.dataset}-{folder}-{k:02d}.tar"
            size, digest = write_shard(args.out / name, args.root, folder, group)
            rows.append(f"{name}\t{size}\t{digest}\t{len(group)}\n")
            print(f"{name}: {len(group)} episodes, {size / 1e9:.2f} GB", flush=True)
    (args.out / f"{args.dataset}.assets.tsv").write_text("".join(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Pack / unpack the benchmark files: maps, scenarios, walkable masks and evaluation pairs.

The repository holds these files (about 1,350 small ones) as one archive per benchmark and folder,
``benchmark/archives/<benchmark>_<folder>.tar.gz``, and ``benchmark/archives.sha256`` lists every
member with its SHA-256. The extracted files are ignored by git and the code reads them at their
usual paths (``benchmark/padoom/maps/MAP001.wad``), so a fresh clone runs ``unpack`` once.

    python scripts/benchmark_files.py unpack   # after cloning: extract every archive and verify
    python scripts/benchmark_files.py check    # files on disk against benchmark/archives.sha256
    python scripts/benchmark_files.py pack     # after adding or editing a file: rewrite the member
                                               # list and the archives, then commit both

Archived folders of a benchmark: ``maps/``, ``masks/``, ``pairs/``, ``scenarios/``. Everything else
(``benchmark.yaml``, ``README.md``, ``geodesics.json``, ``MANIFEST.sha256``, ...) is a plain file.
The archives are byte-deterministic (sorted members, no timestamp, no owner), so packing unchanged
files rewrites nothing. This script needs the Python standard library only.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import sys
import tarfile
from collections import defaultdict
from pathlib import Path
from typing import Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
ARCHIVED_FOLDERS = ("maps", "masks", "pairs", "scenarios")
ARCHIVE_DIR = "archives"
MEMBER_LIST = "archives.sha256"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def archive_name(rel: str) -> str:
    """Archive of a member ``<benchmark>/<folder>/...``: ``<benchmark>_<folder>.tar.gz``."""
    parts = rel.split("/")
    if len(parts) < 3 or parts[1] not in ARCHIVED_FOLDERS or ".." in parts:
        raise SystemExit(f"not a file of an archived benchmark folder: {rel}")
    return f"{parts[0]}_{parts[1]}.tar.gz"


def read_members(benchmark_dir: Path) -> dict[str, str]:
    """``{path relative to benchmark/: sha256}`` from ``benchmark/archives.sha256``."""
    members = {}
    for line in (benchmark_dir / MEMBER_LIST).read_text().splitlines():
        if line.strip():
            digest, rel = line.split("  ", 1)
            archive_name(rel)
            members[rel] = digest
    return members


def files_on_disk(benchmark_dir: Path) -> list[str]:
    """Files of the archived folders of every benchmark, relative to ``benchmark/``, sorted."""
    found = []
    for spec in sorted(benchmark_dir.glob("*/benchmark.yaml")):
        for folder in ARCHIVED_FOLDERS:
            for path in sorted((spec.parent / folder).rglob("*")):
                rel = path.relative_to(benchmark_dir)
                hidden = any(p.startswith(".") or p == "__pycache__" for p in rel.parts)
                if path.is_file() and not hidden:
                    found.append(rel.as_posix())
    return sorted(found)


def build_archive(benchmark_dir: Path, rels: Sequence[str]) -> bytes:
    buffer = io.BytesIO()
    with gzip.GzipFile(fileobj=buffer, mode="wb", mtime=0, compresslevel=9) as gz:
        with tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tar:
            for rel in rels:
                data = (benchmark_dir / rel).read_bytes()
                info = tarfile.TarInfo(rel)
                info.size, info.mtime, info.mode = len(data), 0, 0o644
                info.uid = info.gid = 0
                info.uname = info.gname = ""
                tar.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


def pack(benchmark_dir: Path) -> int:
    """Rewrite the member list and the archives from the files on disk."""
    rels = files_on_disk(benchmark_dir)
    if not rels:
        raise SystemExit(f"no benchmark files under {benchmark_dir} (run unpack first?)")
    members = {rel: sha256(benchmark_dir / rel) for rel in rels}
    listing = "".join(f"{members[rel]}  {rel}\n" for rel in rels)
    member_list = benchmark_dir / MEMBER_LIST
    if not member_list.is_file() or member_list.read_text() != listing:
        member_list.write_text(listing)

    groups = defaultdict(list)
    for rel in rels:
        groups[archive_name(rel)].append(rel)
    archive_dir = benchmark_dir / ARCHIVE_DIR
    archive_dir.mkdir(exist_ok=True)
    for stale in archive_dir.glob("*.tar.gz"):
        if stale.name not in groups:
            stale.unlink()
    for name, group in sorted(groups.items()):
        data = build_archive(benchmark_dir, group)
        out = archive_dir / name
        changed = not out.is_file() or out.read_bytes() != data
        if changed:
            out.write_bytes(data)
        state = "written" if changed else "unchanged"
        print(f"{ARCHIVE_DIR}/{name}: {len(group)} files, {len(data) / 1e6:.2f} MB ({state})")
    return 0


def check(benchmark_dir: Path, strict: bool = True) -> int:
    """Compare the files on disk with the member list; ``strict`` also reports unlisted files."""
    members = read_members(benchmark_dir)
    bad = [
        rel
        for rel, digest in members.items()
        if not (benchmark_dir / rel).is_file() or sha256(benchmark_dir / rel) != digest
    ]
    for rel in bad[:20]:
        print(f"missing or different: benchmark/{rel}")
    print(f"{len(members) - len(bad)}/{len(members)} files match benchmark/{MEMBER_LIST}")
    unlisted = [rel for rel in files_on_disk(benchmark_dir) if rel not in members] if strict else []
    for rel in unlisted[:20]:
        print(f"not in the archives: benchmark/{rel}")
    if unlisted:
        print(f"{len(unlisted)} files are not in the archives: run `pack` and commit the result")
    return 1 if bad or unlisted else 0


def unpack(benchmark_dir: Path, force: bool = False) -> int:
    """Extract every archive into ``benchmark/`` and verify the result."""
    members = read_members(benchmark_dir)
    archives = sorted((benchmark_dir / ARCHIVE_DIR).glob("*.tar.gz"))
    if not archives:
        raise SystemExit(f"no archive under {benchmark_dir / ARCHIVE_DIR}")
    for archive in archives:
        with tarfile.open(archive, "r:gz") as tar:
            for member in tar.getmembers():
                if not member.isfile() or member.name not in members:
                    raise SystemExit(f"{archive.name}: unexpected member {member.name}")
                if archive_name(member.name) != archive.name:
                    raise SystemExit(f"{archive.name}: {member.name} belongs to another archive")
                data = tar.extractfile(member).read()
                dest = benchmark_dir / member.name
                if dest.is_file() and dest.read_bytes() != data and not force:
                    raise SystemExit(
                        f"benchmark/{member.name} exists and differs from the archive (a local "
                        "edit?): `pack` keeps your file, `unpack --force` overwrites it"
                    )
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(data)
    return check(benchmark_dir, strict=False)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--benchmark-dir",
        type=Path,
        default=REPO_ROOT / "benchmark",
        help="the benchmark/ folder (default: the repository's)",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("pack", help="rewrite the member list and the archives")
    unpack_parser = commands.add_parser("unpack", help="extract every archive and verify")
    unpack_parser.add_argument("--force", action="store_true", help="overwrite differing files")
    commands.add_parser("check", help="compare the files on disk with the member list")
    args = parser.parse_args(argv)
    if args.command == "pack":
        return pack(args.benchmark_dir)
    if args.command == "unpack":
        return unpack(args.benchmark_dir, args.force)
    return check(args.benchmark_dir)


if __name__ == "__main__":
    sys.exit(main())

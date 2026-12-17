"""Compute the geodesic table of a benchmark: the shortest-path length of every evaluation pair.

SPL divides the shortest-path length ``l`` between the start and the goal of a pair by the length
of the path the agent executed. ``l`` is fixed by the map and the pair, so it is computed once and
stored in ``benchmark/<name>/geodesics.json``; the evaluation runners copy it into each episode
and ``scripts/score.py`` checks it.

    python scripts/compute_geodesics.py --benchmark benchmark/padoom           # (re)write the table
    python scripts/compute_geodesics.py --benchmark benchmark/padoom --check   # recompute, compare

The benchmark folder holds ``pairs/<pair set>/<map>.txt`` and ``masks/<map>.npz``. Each length is
the 8-connected shortest path on the raw walkable mask between the start and goal points of the
pairs file (``jepath.metrics.geodesic``). Run this again after changing a mask or a pairs file.
"""

from __future__ import annotations

import argparse
import logging
import math
import sys
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from jepath.envs.masks import WalkableMask, load_mask  # noqa: E402
from jepath.metrics import geodesic  # noqa: E402
from jepath.planning.results import (  # noqa: E402
    GEODESICS_FILE,
    geodesic_key,
    mask_fingerprint,
    read_geodesic_table,
    read_pairs,
    write_geodesic_table,
)

log = logging.getLogger("compute_geodesics")


def build_table(
    benchmark_dir: Path,
    load: Callable[[Path], WalkableMask] = load_mask,
) -> dict[str, dict[str, Any]]:
    """Geodesic of every pair of every pair set of a benchmark folder.

    Args:
        benchmark_dir: folder holding ``pairs/<pair set>/<map>.txt`` and ``masks/<map>.npz``.
        load: reads the mask file of a map.

    Returns:
        ``<pair set>/<map>/<pair_idx>`` -> ``{"start", "goal", "geodesic", "mask_sha1"}``, pair
        sets and maps in sorted order, pairs in file order.
    """
    pairs_root = benchmark_dir / "pairs"
    set_dirs = sorted(path for path in pairs_root.iterdir() if path.is_dir())
    if not set_dirs:
        raise FileNotFoundError(f"no pair set under {pairs_root}")
    masks: dict[str, tuple[WalkableMask, str]] = {}
    table: dict[str, dict[str, Any]] = {}
    for set_dir in set_dirs:
        count = 0
        for pairs_file in sorted(set_dir.glob("*.txt")):
            map_name = pairs_file.stem
            if map_name not in masks:
                mask = load(benchmark_dir / "masks" / f"{map_name}.npz")
                masks[map_name] = (mask, mask_fingerprint(mask))
            mask, fingerprint = masks[map_name]
            for pair in read_pairs(pairs_file):
                start, goal = pair.start[:2], pair.goal[:2]
                table[geodesic_key(set_dir.name, map_name, pair.idx)] = {
                    "start": list(start),
                    "goal": list(goal),
                    "geodesic": geodesic(mask, start, goal),
                    "mask_sha1": fingerprint,
                }
                count += 1
        log.info("%s: %d pairs", set_dir.name, count)
    return table


def differences(new: dict[str, dict[str, Any]], old: dict[str, dict[str, Any]]) -> list[str]:
    """Human-readable differences between a recomputed table and a stored one."""
    problems = [f"{key}: not in the stored table" for key in new if key not in old]
    problems += [f"{key}: stored but no such pair" for key in old if key not in new]
    for key in new.keys() & old.keys():
        a, b = new[key], old[key]
        same_length = a["geodesic"] == b["geodesic"] or (
            math.isnan(a["geodesic"]) and math.isnan(b["geodesic"])
        )
        for field in ("start", "goal", "mask_sha1"):
            if a[field] != b[field]:
                problems.append(f"{key}: {field} {b[field]} (stored) != {a[field]} (recomputed)")
        if not same_length:
            problems.append(
                f"{key}: geodesic {b['geodesic']!r} (stored) != {a['geodesic']!r} (recomputed)"
            )
    return sorted(problems)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--benchmark",
        type=Path,
        default=REPO_ROOT / "benchmark" / "padoom",
        help="benchmark folder (default: benchmark/padoom)",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="recompute and compare with the stored table instead of writing it",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    table = build_table(args.benchmark)
    unreachable = sum(math.isnan(entry["geodesic"]) for entry in table.values())
    path = args.benchmark / GEODESICS_FILE
    if args.check:
        problems = differences(table, read_geodesic_table(path))
        for problem in problems:
            print(problem)
        print(f"{len(table)} pairs recomputed, {len(problems)} difference(s) with {path}")
        return 1 if problems else 0
    write_geodesic_table(path, table)
    print(f"{len(table)} pairs ({unreachable} without a path) -> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

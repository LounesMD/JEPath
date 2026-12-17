"""Compute the statistics of a dataset: ``<root>/stats.json``.

    python scripts/compute_stats.py --root /data/PADoom --view perspective
    python scripts/compute_stats.py --root /data/PADoom --view perspective --write-index

``--root`` is the folder that holds ``<view>_train/``, ``<view>_test/`` (episodes as
``<stem>.mp4`` + ``<stem>.parquet``). The statistics come from the training split and describe
poses, so they do not depend on the view: the pose box, the scale of the per-step ego-motion and
the pose z-score (see ``jepath/data/stats.py`` for the schema). Training reads them; every
statistic a method uses is then stored in its checkpoint.

Reading every parquet of a large split takes minutes. The episode index built on the way is kept
in the user cache (``$JEPATH_CACHE``, default ``~/.cache/jepath``); ``--write-index`` also writes
it as ``index.npz`` inside each split folder, where every later run finds it.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from jepath.data.dataloader import INDEX_FILE, EpisodeIndex  # noqa: E402
from jepath.data.stats import compute_stats, save_stats  # noqa: E402


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--root", required=True, type=Path, help="dataset folder")
    parser.add_argument("--view", default="perspective", help="perspective or bev")
    parser.add_argument(
        "--action-dim", type=int, default=19, help="size of the action table (19: navigation)"
    )
    parser.add_argument("--out", type=Path, default=None, help="default: <root>/stats.json")
    parser.add_argument("--workers", type=int, default=32, help="threads reading parquets")
    parser.add_argument(
        "--write-index", action="store_true", help="write index.npz into each split folder"
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    train_dir = args.root / f"{args.view}_train"
    stats = compute_stats(train_dir, action_dim=args.action_dim, workers=args.workers)
    out = save_stats(stats, args.out or args.root / "stats.json")
    if args.write_index:
        for split in ("train", "test"):
            directory = args.root / f"{args.view}_{split}"
            if directory.is_dir():
                index = EpisodeIndex.load(directory, workers=args.workers)
                print(f"index: {index.save(directory / INDEX_FILE)}")

    motion = stats["ego_motion"]
    print(f"{stats['num_episodes']} training episodes, {stats['num_frames']} frames -> {out}")
    print(f"pose box: min {stats['pose_minmax']['min']}, max {stats['pose_minmax']['max']}")
    print(f"ego-motion std (dx, dy, dyaw): {motion['std']}, sigma {motion['sigma']}")
    print(f"pose z-score mean {stats['pose_zscore']['mean']}, std {stats['pose_zscore']['std']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

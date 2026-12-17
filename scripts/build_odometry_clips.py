"""Rebuild the odometry clip list of the paper from the PADoom test split.

    python scripts/build_odometry_clips.py --root /data/PADoom --out test_1k_K4_H10.csv

The list (``benchmark/padoom/odometry/test_1k_K4_H10.csv``, one ``episode,start_frame`` row per
clip) holds the 1,000 windows of 14 frames that the odometry table is measured on: 20 test
episodes of each of the 50 maps, one window each. The paper's run drew the windows inside its
data loader; this script replays that draw:

1. Episodes: the test episodes with at least 14 frames, maps in sorted order; one
   ``random.Random(84925)`` samples 20 of the sorted episodes of each map. The list is sorted.
2. Window starts: the loader took the first int64 of a ``torch.Generator`` seeded 84925 as base
   seed, and its two worker processes took the batches of 32 clips in turn (batch ``b`` ->
   worker ``b % 2``). Worker ``w``, seeded ``base + w``, drew one start per clip in order with
   ``torch.randint(0, max(1, n - 14), (1,))``, ``n`` being the episode's frame count. A start is
   therefore in ``[0, n - 15]``, or 0 when ``n = 14``.

The draw depends on the batch size, the worker count and torch's data-loader seeding, so the
evaluation reads the shipped list and never redraws it. The PADoom sample of ``tests/data`` is too
small for it: its list (``tests/data/padoom_sample/odometry_clips.csv``) holds its 3 test episodes
of at least 14 frames, their window starts drawn as in step 2.
"""

from __future__ import annotations

import argparse
import csv
import logging
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Optional, Sequence

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from jepath.data.dataloader import EpisodeIndex  # noqa: E402

SEED = 84925
EPISODES_PER_MAP = 20
CLIP_LEN = 14  # 4 context frames + 10 predicted frames
BATCH_SIZE = 32
WORKERS = 2


def draw_episodes(
    stems: Sequence[str], lengths: Sequence[int], per_map: int, seed: int
) -> list[str]:
    """``per_map`` episodes of at least :data:`CLIP_LEN` frames per map (stem ``MAPnnn_...``)."""
    by_map = defaultdict(list)
    for stem, n in zip(stems, lengths):
        if n >= CLIP_LEN:
            by_map[stem.split("_")[0]].append(stem)
    short = {name: len(found) for name, found in sorted(by_map.items()) if len(found) < per_map}
    if short:
        raise SystemExit(
            f"the paper's list takes {per_map} test episodes of at least {CLIP_LEN} frames per "
            f"map; these maps have fewer: {short}"
        )
    rng = random.Random(seed)
    picks = []
    for name in sorted(by_map):
        picks += sorted(rng.sample(sorted(by_map[name]), per_map))
    return sorted(picks)


def draw_starts(lengths: Sequence[int], seed: int, batch_size: int, workers: int) -> list[int]:
    """First frame of the window of each episode, as the paper's data loader drew it."""
    loader_generator = torch.Generator().manual_seed(seed)
    base = int(torch.empty((), dtype=torch.int64).random_(generator=loader_generator))
    generators = [torch.Generator().manual_seed(base + w) for w in range(workers)]
    starts = []
    for i, n in enumerate(lengths):
        generator = generators[(i // batch_size) % workers]
        starts.append(int(torch.randint(0, max(1, int(n) - CLIP_LEN), (1,), generator=generator)))
    return starts


def build_clips(index: EpisodeIndex) -> list[tuple[str, int]]:
    """The paper's ``(episode, start_frame)`` list for the episodes of a test split."""
    episodes = draw_episodes(index.stems, index.lengths.tolist(), EPISODES_PER_MAP, SEED)
    lengths = [int(index.lengths[index.episode_id(stem)]) for stem in episodes]
    return list(zip(episodes, draw_starts(lengths, SEED, BATCH_SIZE, WORKERS)))


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--root", required=True, type=Path, help="dataset folder")
    parser.add_argument("--out", required=True, type=Path, help="csv file to write")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    clips = build_clips(EpisodeIndex.load(args.root / "perspective_test"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["episode", "start_frame"])
        writer.writerows(clips)
    logging.info("%d clips written to %s", len(clips), args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())

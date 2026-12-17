"""Collect the training episodes of one map, in the dataset layout.

    python scripts/collect_dataset.py --scenario benchmark/padoom/maps/MAP001.cfg --root PADoom
    python scripts/collect_dataset.py --scenario benchmark/dmlab/scenarios/dmu9x9_01.yaml
        --root DMLab --seed 100      (DMLab and ProcTHOR: seed 100 + position of the map)

The expert explores the map (``jepath/data/collect.py``, recipe ``TRAINING``). Episodes shorter
than 12 actions are dropped; the first ``--train`` kept episodes go to the training split, the
next ``--test`` to the test split, and the run stops there. Every episode is written as

    <root>/perspective_<split>/<map>_episode_<n>.mp4   first-person frames (PDoom)
    <root>/bev_<split>/<map>_episode_<n>.mp4           top-down view (ADoom)
    <root>/<view>_<split>/<map>_episode_<n>.parquet    one row per action (the same table)
    <root>/routes/<map>_episode_<n>.txt                route record: poses and actions

where ``n`` counts every accepted episode of the run, dropped ones included. Frame ``t`` is the
view after action ``t``; parquet row ``t`` holds that action and the state read before it. The
top-down frames are drawn from the walkable mask (``benchmark/<name>/masks/<map>.npz``) with
``scripts/render_adoom.py``'s rule. Run ``scripts/compute_stats.py`` once every map is collected.

Collection is sequential and cannot resume: an episode depends on every earlier one of its run.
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

import pandas as pd  # noqa: E402

from jepath.data.collect import (  # noqa: E402
    TRAINING,
    collect,
    engine_settings,
    link_or_copy,
    topdown_poses,
    write_table,
    write_video,
)
from jepath.data.routes import read_route, write_route  # noqa: E402
from jepath.envs import engine_of, make_env  # noqa: E402
from jepath.envs.masks import load_mask  # noqa: E402
from jepath.envs.topdown import TopDownRenderer  # noqa: E402

log = logging.getLogger("collect_dataset")

#: Shortest kept episode, in actions (= frames).
MIN_FRAMES = 12
VIEWS = ("perspective", "bev")


def default_mask(scenario: Path) -> Path:
    """``benchmark/<name>/{maps,scenarios}/<map>.<ext>`` -> ``benchmark/<name>/masks/<map>.npz``."""
    return scenario.resolve().parent.parent / "masks" / f"{scenario.stem}.npz"


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--scenario", required=True, type=Path, help="map .cfg or scenario .yaml")
    parser.add_argument("--root", required=True, type=Path, help="dataset folder")
    parser.add_argument("--mask", type=Path, help="walkable mask (default: beside the map)")
    parser.add_argument("--seed", type=int, default=42, help="seed of the run")
    parser.add_argument("--train", type=int, default=585, help="training episodes")
    parser.add_argument("--test", type=int, default=73, help="test episodes")
    parser.add_argument("--views", nargs="+", choices=VIEWS, default=list(VIEWS))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")

    name = args.scenario.stem
    splits = ["train"] * args.train + ["test"] * args.test
    for view in args.views:
        for split in ("train", "test"):
            folder = args.root / f"{view}_{split}"
            if any(folder.glob(f"{name}_episode_*")):
                raise SystemExit(f"{folder} already holds episodes of {name}")
    mask = load_mask(args.mask or default_mask(args.scenario))
    renderer = TopDownRenderer(mask) if "bev" in args.views else None
    kwargs = {"seed": args.seed, "view_bob": 0.0} if engine_of(args.scenario) == "vizdoom" else {}

    kept = 0
    with make_env(args.scenario, **kwargs) as env:
        fps = engine_settings(env).fps
        for episode in collect(env, mask, TRAINING, args.seed):
            if len(episode.route.actions) < MIN_FRAMES:
                continue
            split = splits[kept]
            stem = f"{name}_episode_{episode.index:05d}"
            route = write_route(
                args.root / "routes" / f"{stem}.txt",
                episode.route,
                header=f"route {stem} (seed {args.seed}), goal {episode.goal}",
            )
            views = {"perspective": episode.frames}
            if renderer is not None:
                table = pd.DataFrame(episode.rows)[["position_x", "position_y", "angle"]]
                poses = topdown_poses(table.to_numpy(), read_route(route).poses[-1])
                views["bev"] = [renderer.render(x, y, yaw) for x, y, yaw in poses]
            table_path = None
            for view in args.views:
                folder = args.root / f"{view}_{split}"
                folder.mkdir(parents=True, exist_ok=True)
                write_video(folder / f"{stem}.mp4", views[view], fps)
                if table_path is None:
                    table_path = write_table(
                        folder / f"{stem}.parquet", episode.rows, episode.route.actions
                    )
                else:
                    link_or_copy(table_path, folder / f"{stem}.parquet")
            kept += 1
            log.info("%s -> %s (%d / %d)", stem, split, kept, len(splits))
            if kept == len(splits):
                break
    return 0


if __name__ == "__main__":
    sys.exit(main())

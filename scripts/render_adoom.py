"""Draw the top-down (ADoom) view of a first-person dataset.

    python scripts/render_adoom.py --root /data/PADoom --masks benchmark/padoom/masks

For every episode ``<root>/perspective_<split>/<stem>.{mp4,parquet}`` this writes
``<root>/bev_<split>/<stem>.mp4`` and links the same table beside it. Frame ``t`` shows the
walkable mask of the episode's map (``<masks>/<map>.npz``, ``<map>`` = the stem before
``_episode_``) with a red dot at the pose after action ``t``: parquet row ``t + 1`` for every
frame but the last, and the last pose of the route record ``<root>/routes/<stem>.txt`` for the
last one (the table holds the state before each action, so that pose is only in the route).
These are the paper's ADoom frames; the videos are encoded like the first-person ones.

Episodes whose top-down video exists already are skipped, so an interrupted run can be resumed.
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

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from jepath.data.collect import link_or_copy, topdown_poses, write_video  # noqa: E402
from jepath.data.routes import read_route  # noqa: E402
from jepath.envs.masks import load_mask  # noqa: E402
from jepath.envs.topdown import TopDownRenderer  # noqa: E402

log = logging.getLogger("render_adoom")


def video_fps(path: Path) -> float:
    """Frame rate stored in an mp4 (the top-down video keeps its first-person twin's)."""
    import imageio

    with imageio.get_reader(path) as reader:
        return float(reader.get_meta_data()["fps"])


def render_episode(
    table: Path, route: Path, renderer: TopDownRenderer, out: Path, fps: float
) -> None:
    """Write the top-down video of one episode.

    Args:
        table: the episode's parquet (one row per action).
        route: its route record (``T + 1`` poses for ``T`` actions).
        renderer: the top-down renderer of its map.
        out: the ``.mp4`` to write.
        fps: frame rate of the video.
    """
    poses = pd.read_parquet(table, columns=["position_x", "position_y", "angle"]).to_numpy()
    recorded = read_route(route).poses
    matches = np.allclose(recorded[-2, :2], poses[-1, :2], rtol=0.0, atol=1e-3)
    if len(recorded) != len(poses) + 1 or not matches:
        raise ValueError(f"{route} is not the route of {table}")
    frames = [renderer.render(x, y, yaw) for x, y, yaw in topdown_poses(poses, recorded[-1])]
    write_video(out, frames, fps)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--root", required=True, type=Path, help="dataset folder")
    parser.add_argument("--masks", required=True, type=Path, help="folder of <map>.npz masks")
    parser.add_argument("--routes", type=Path, help="route records (default: <root>/routes)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    routes = args.routes or args.root / "routes"

    renderers: dict[str, TopDownRenderer] = {}
    for source in sorted(args.root.glob("perspective_*")):
        target = args.root / source.name.replace("perspective_", "bev_", 1)
        target.mkdir(exist_ok=True)
        tables = sorted(source.glob("*.parquet"))
        for i, table in enumerate(tables):
            out = target / f"{table.stem}.mp4"
            if out.exists():
                continue
            name = table.stem.split("_episode_")[0]
            if name not in renderers:
                renderers[name] = TopDownRenderer(load_mask(args.masks / f"{name}.npz"))
            partial = out.with_name(f"{table.stem}.partial.mp4")
            render_episode(
                table, routes / f"{table.stem}.txt", renderers[name], partial,
                video_fps(source / f"{table.stem}.mp4"),
            )
            if not (target / table.name).exists():
                link_or_copy(table, target / table.name)
            partial.replace(out)
            if i % 500 == 0:
                log.info("%s: %d / %d", target.name, i + 1, len(tables))
    return 0


if __name__ == "__main__":
    sys.exit(main())

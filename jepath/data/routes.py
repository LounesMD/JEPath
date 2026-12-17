"""Route records: the poses and actions of one expert episode, as a small text file.

The data collector writes one route record per episode (``<stem>.txt``). They are what the
evaluation pairs are cut from (``scripts/build_eval_pairs.py``) and what the top-down (ADoom)
view of an episode's last frame is drawn from (``scripts/render_adoom.py``: the dataset table
holds the pose BEFORE each action, so the pose after the last action is only in the route).

Format (``#`` lines other than the actions are free comments)::

    # route episode_007 on MAP001 (seed 42), goal (+512.000, -96.000)
    spawn  (  -232.000,   -188.000)   heading=+163.038
    cp 1   (  -232.000,   -188.000)   heading=+191.163
    ...
    # action  1: 2
    ...

``spawn`` is the pose the episode was restored to (row 0), ``cp N`` the pose after action ``N``;
poses keep three decimals. Action ``N`` (1-based) leads from pose ``N - 1`` to pose ``N``. The
route records of the paper's pair sets were written by the original collector, whose headers are
longer; the pose and action lines are the same.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Union

import numpy as np

#: Decimals of every pose in a route record. A start pose is restored from these values, so
#: replaying the actions from it reproduces the recorded poses.
POSE_DECIMALS = 3

_POSE_RE = re.compile(
    r"^(?:spawn|cp\s*\d+)\s*\(\s*(?P<x>[+-]?\d+\.\d+),\s*(?P<y>[+-]?\d+\.\d+)\)"
    r"\s*heading=(?P<yaw>[+-]?\d+\.\d+)"
)
_ACTION_RE = re.compile(r"^#\s*action\s+(?P<n>\d+)\s*:\s*(?P<a>\d+)\s*$")


@dataclass
class Route:
    """One recorded episode.

    Attributes:
        poses: ``(T + 1, 3)`` float64 ``(x, y, heading)``; world units and degrees in [0, 360).
            ``poses[0]`` is the start pose, ``poses[t]`` the pose after action ``t - 1``.
        actions: ``(T,)`` int64 indices into the navigation action table.
        name: file stem of the record (``episode_007``).
    """

    poses: np.ndarray
    actions: np.ndarray
    name: str = ""

    def __post_init__(self) -> None:
        self.poses = np.asarray(self.poses, dtype=np.float64).reshape(-1, 3)
        self.actions = np.asarray(self.actions, dtype=np.int64).reshape(-1)
        if len(self.poses) != len(self.actions) + 1:
            raise ValueError(
                f"route {self.name!r}: {len(self.poses)} poses for {len(self.actions)} actions "
                "(a route holds one pose more than actions)"
            )


def pose_line(label: str, x: float, y: float, yaw: float) -> str:
    """One pose line of a route record (three decimals, fixed width)."""
    width = POSE_DECIMALS + 6
    return (
        f"{label:<7}( {x:+{width}.{POSE_DECIMALS}f},  {y:+{width}.{POSE_DECIMALS}f})   "
        f"heading={yaw:+.{POSE_DECIMALS}f}"
    )


def write_route(path: Union[str, Path], route: Route, header: str = "") -> Path:
    """Write a route record.

    Args:
        path: output ``.txt`` file.
        route: the episode.
        header: free comment lines put first (each is prefixed with ``#`` if needed).
    """
    path = Path(path)
    lines = [
        line if line.startswith("#") else f"# {line}" for line in header.splitlines() if line
    ]
    lines.append(pose_line("spawn", *route.poses[0]))
    lines += [pose_line(f"cp{i:2d}", *pose) for i, pose in enumerate(route.poses[1:], start=1)]
    lines.append("")
    lines += [f"# action {i:2d}: {int(a)}" for i, a in enumerate(route.actions, start=1)]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    return path


def read_route(path: Union[str, Path]) -> Route:
    """Read a route record (also the original collector's longer files)."""
    path = Path(path)
    poses, actions = [], {}
    for line in path.read_text().splitlines():
        if (match := _POSE_RE.match(line)) is not None:
            poses.append([float(match["x"]), float(match["y"]), float(match["yaw"])])
        elif (match := _ACTION_RE.match(line)) is not None:
            actions[int(match["n"])] = int(match["a"])
    if sorted(actions) != list(range(1, len(actions) + 1)):
        raise ValueError(f"{path}: action lines are not numbered 1..{len(actions)}")
    return Route(
        poses=np.array(poses, dtype=np.float64).reshape(-1, 3),
        actions=np.array([actions[n] for n in sorted(actions)], dtype=np.int64),
        name=path.stem,
    )


def route_files(directory: Union[str, Path]) -> list[Path]:
    """The route records of a folder (``*.txt``), sorted by file name.

    The pair builder scans routes in this order and keeps at most one pair per route, so the
    order is part of the definition of a pair set.
    """
    return sorted(Path(directory).glob("*.txt"))
